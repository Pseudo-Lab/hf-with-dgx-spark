//! Two or four channels per half warp for 16 or 32 positions.
//! Each set shares one BF16 input fragment. The signed-byte weights,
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

// SAFETY: each warp consumes 2*C adjacent rows in a single 16-row
// weight tile. Each of G input stripes has K aligned vectors of 16 BF16s.
// The two-channel path uses G=2. Four channels use G=1 or G=2 and
// mixed FMA. All lanes in a half warp follow the same reduction tree.
#[inline(always)]
unsafe fn paired<const K: u32, const MIXED: bool, const C: usize, const G: usize>(
    x: *const u32,
    weights: *const u32,
    scales: *const u16,
    y: *mut u16,
    row: u32,
    m: u32,
) {
    let lane = _thread_idx_x() & 15;
    let slot = row % 16;
    let mut sums = [[[0f32; 2]; 16]; C];
    for tile in 0..K / 128 {
        let group = row / 16 * (K / 128) + tile;
        let mut scale = [0f32; C];
        each4!(C, c, {
            scale[c] = scale16(ld(scales, group * 16 + slot + 2 * c as u32));
        });
        each2!(2, h, {
            let mut packed = [[0u32; 2]; C];
            each4!(C, c, {
                let id = (group * 2 + h as u32) * 256 + (slot + 2 * c as u32) * 16 + lane;
                let word = ld(weights, id);
                packed[c] = [decode(word, 0, scale[c]), decode(word, 16, scale[c])];
            });
            each4!(4, i, {
                let mut w = [0f32; C];
                each4!(C, c, {
                    let v = packed[c][i / 2];
                    w[c] = f32::from_bits(if i & 1 == 0 { v << 16 } else { v & 0xffff0000 });
                });
                let pos = tile * 128 + (h * 4 + i) as u32 * 16 + lane;
                each2!(G, g, {
                    let off = (g as u32 * K + pos) * 8;
                    let z = if G == 1 {
                        let [a, b, c, d] = super::vector(x, off);
                        let [e, f, h, i] = super::vector(x, off + 4);
                        [a, b, c, d, e, f, h, i]
                    } else {
                        wide(x, off)
                    };
                    each!(8, j, {
                        let t = g * 8 + j;
                        let a = f32::from_bits(z[j] << 16);
                        let b = f32::from_bits(z[j] & 0xffff0000);
                        each4!(C, c, {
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
        each4!(C, c, {
            each4!(2 * G, g, {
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
    each4!(C, c, {
        each2!(G, g, {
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
    ($name:ident,$k:literal,$mixed:literal,$n:literal,$c:literal,$g:literal,$shift:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            w: *const u32,
            s: *const u16,
            z: *const u32,
            zs: *const u16,
            dst: *mut u16,
        ) {
            // The two half warps start on adjacent rows, then stride by two.
            let id = _block_idx_x() * _block_dim_x() + _thread_idx_x();
            let warp = id / 32;
            // Insert the position-panel bits at SHIFT. This walks one
            // run of output channels across every panel before moving on.
            const MASK: u32 = (1 << $shift) - 1;
            const PANELS: u32 = $n / (16 * $g);
            const _: () = assert!(2048 % ((MASK + 1) * 2 * $c) == 0);
            let u = (warp & MASK) | ((warp / PANELS) & !MASK);
            let panel = (warp >> $shift) & (PANELS - 1);
            let start = panel * 16 * $g;
            let x = x.add((start * $k / 2) as usize);
            let r = u * (2 * $c) + (id >> 4 & 1);
            let (weights, scales, output, i, m) = if $k == 2048 && r >= 8192 {
                (z, zs, dst.add(8192 * $n), r - 8192, 4096)
            } else {
                (w, s, dst, r, if $k == 2048 { 8192 } else { 2048 })
            };
            paired::<$k, $mixed, $c, $g>(x, weights, scales, output.add((start * m) as usize), i, m)
        }
    };
}
entry!(panel_i8_paired_2048_32, 2048, false, 32, 2, 2, 7);
entry!(panel_i8_paired_4096_32, 4096, false, 32, 2, 2, 7);
entry!(panel_i8_mixed_2048_32, 2048, true, 32, 2, 2, 7);
entry!(panel_i8_mixed_4096_32, 4096, true, 32, 2, 2, 7);

entry!(panel_i8_mixed_2048_128, 2048, true, 128, 2, 2, 7);
entry!(panel_i8_mixed_4096_128, 4096, true, 128, 2, 2, 7);

entry!(panel_i8_quad_2048_128, 2048, true, 128, 4, 2, 7);
entry!(panel_i8_query_2048_128, 2048, true, 128, 4, 1, 7);
entry!(panel_i8_quad_4096_128, 4096, true, 128, 4, 1, 5);
