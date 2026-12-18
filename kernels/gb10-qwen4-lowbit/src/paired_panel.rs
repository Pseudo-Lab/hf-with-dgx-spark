//! Two channels per half warp for a full 32-position attention panel.
//! The BF16 input fragment is read once per pair. The signed-byte weights,
//! per-128 scales, 16-column stride and ordered reduction match int8_panel.

use super::int8_panel::{decode, wide};
use super::ld;
use super::rows::{each, each2, each4, finish, finish8, mac2, scale16};
use core::arch::{asm, nvptx::*};

// Use the BF16 operands directly. Both products have an independent
// FP32 accumulator. No .ftz, BF16 accumulation or conversion of the sum.
// a and b share one packed word, w is the low or high half of a weight
// word. The two PTX instructions may share inputs so both outputs use
// early clobber constraints.
#[inline(always)]
pub(super) unsafe fn mixed2(ab: u32, w: u16, s: f32, t: f32) -> (f32, f32) {
    let c: f32;
    let d: f32;
    asm!(
        "fma.rn.f32.bf16 {c},{a},{w},{s};",
        "fma.rn.f32.bf16 {d},{b},{w},{t};",
        a=in(reg16)ab as u16, b=in(reg16)(ab >> 16) as u16, w=in(reg16)w,
        s=in(reg32)s, t=in(reg32)t, c=out(reg32)c, d=out(reg32)d,
        options(nomem,nostack,pure)
    );
    (c, d)
}

// SAFETY: launch m / (4 * warps) CTAs with warps * 32 threads for the
// complete matrix. A warp uses four adjacent rows belonging to one 16-row
// weight tile. Both input stripes contain 16 BF16s per vector and are
// 32-byte aligned. There are no shared writes or cross-position reductions.
#[inline(always)]
unsafe fn paired<const K: u32, const MIXED: bool>(
    x: *const u32,
    weights: *const u32,
    scales: *const u16,
    y: *mut u16,
    row: u32,
    m: u32,
) {
    let lane = _thread_idx_x() & 15;
    let slot = row % 16;
    let mut sums = [[[0f32; 2]; 16]; 2];
    for tile in 0..K / 128 {
        let group = row / 16 * (K / 128) + tile;
        let mut scale = [0f32; 2];
        each2!(2, c, {
            scale[c] = scale16(ld(scales, group * 16 + slot + 2 * c as u32));
        });
        each2!(2, h, {
            let mut packed = [[0u32; 2]; 2];
            each2!(2, c, {
                let id = (group * 2 + h as u32) * 256 + (slot + 2 * c as u32) * 16 + lane;
                let word = ld(weights, id);
                packed[c] = [decode(word, 0, scale[c]), decode(word, 16, scale[c])];
            });
            each4!(4, i, {
                let mut w = [0f32; 2];
                each2!(2, c, {
                    let v = packed[c][i / 2];
                    w[c] = f32::from_bits(if i & 1 == 0 { v << 16 } else { v & 0xffff0000 });
                });
                let pos = tile * 128 + (h * 4 + i) as u32 * 16 + lane;
                each2!(2, g, {
                    let z = wide(x, (g as u32 * K + pos) * 8);
                    each!(8, j, {
                        let t = g * 8 + j;
                        let a = f32::from_bits(z[j] << 16);
                        let b = f32::from_bits(z[j] & 0xffff0000);
                        each2!(2, c, {
                            let (u, v) = if MIXED {
                                mixed2(
                                    z[j],
                                    (w[c].to_bits() >> 16) as u16,
                                    sums[c][t][0],
                                    sums[c][t][1],
                                )
                            } else {
                                mac2(a, b, w[c], sums[c][t][0], sums[c][t][1])
                            };
                            sums[c][t] = [u, v];
                        });
                    });
                });
            });
        });
    }
    if MIXED {
        each2!(2, c, {
            each4!(4, g, {
                let j = g * 4;
                let mut values = [0.0f32; 8];
                each4!(4, i, {
                    values[2 * i] = sums[c][j + i][0];
                    values[2 * i + 1] = sums[c][j + i][1];
                });
                let value = finish8(values, lane);
                let pos = (8 * g as u32 + lane / 2) * m + row + 2 * c as u32;
                // Every pair writes one value. Suppress only the store,
                // never any of the shuffles shared by the whole warp.
                asm!(
                    "{{ .reg .pred write; setp.eq.u32 write,{odd},0;",
                    "@write st.global.b16 [{p}],{value}; }}",
                    odd=in(reg32)(lane&1),p=in(reg64)y.add(pos as usize),
                    value=in(reg16)value,options(nostack)
                );
            });
        });
        return;
    }
    each2!(2, c, {
        each2!(2, g, {
            each!(8, j, {
                let t = g * 8 + j;
                each2!(2, b, {
                    let value = finish(sums[c][t][b]);
                    // All lanes participate in each subsequent reduction. Only
                    // the leader of each half warp writes. Predicating the
                    // store avoids cloning shuffles into separate code paths.
                    let pos = (t * 2 + b) as u32 * m + row + 2 * c as u32;
                    asm!(
                        "{{ .reg .pred write; setp.eq.u32 write,{lane},0;",
                        "@write st.global.b16 [{p}],{value}; }}",
                        lane=in(reg32)lane,p=in(reg64)y.add(pos as usize),
                        value=in(reg16)value,options(nostack)
                    );
                });
            });
        });
    });
}

macro_rules! entry {
    ($name:ident,$k:literal,$mixed:literal,$n:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            w: *const u32,
            s: *const u16,
            z: *const u32,
            zs: *const u16,
            dst: *mut u16,
        ) {
            // The two half warps start on adjacent rows. The second
            // channel of each half warp is two rows farther along.
            let id = _block_idx_x() * _block_dim_x() + _thread_idx_x();
            let warp = id / 32;
            // With 128 positions, enumerate 128 warps of each 32-position
            // panel before moving to the next 512 output channels. Bits 7:8
            // select the panel. Removing them recovers the original warp.
            // Each matrix has a multiple of 512 channels, including Z.
            let (u, panel) = if $n == 128 {
                ((warp & 127) | ((warp >> 9) << 7), (warp >> 7) & 3)
            } else {
                (warp, 0u32)
            };
            let x = x.add((panel * 32 * $k / 2) as usize);
            let r = u * 4 + (id >> 4 & 1);
            let (weights, scales, output, i, m) = if $k == 2048 && r >= 8192 {
                (z, zs, dst.add(8192 * $n), r - 8192, 4096)
            } else {
                (w, s, dst, r, if $k == 2048 { 8192 } else { 2048 })
            };
            paired::<$k, $mixed>(
                x,
                weights,
                scales,
                output.add((panel * 32 * m) as usize),
                i,
                m,
            )
        }
    };
}
entry!(panel_i8_paired_2048_32, 2048, false, 32);
entry!(panel_i8_paired_4096_32, 4096, false, 32);
entry!(panel_i8_mixed_2048_32, 2048, true, 32);
entry!(panel_i8_mixed_4096_32, 4096, true, 32);

entry!(panel_i8_mixed_2048_128, 2048, true, 128);
entry!(panel_i8_mixed_4096_128, 4096, true, 128);
