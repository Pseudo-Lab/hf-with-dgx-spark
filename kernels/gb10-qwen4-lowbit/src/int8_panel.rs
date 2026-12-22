//! Reuse the ordinary signed-byte lane layout for two adjacent request
//! stripes. No second weight tensor, atomic work queue or shared reduction.
//!
//! SAFETY: one warp computes two complete output channels. The grid covers
//! exactly 8,192 Q, 12,288 QKV + Z, or 2,048 O channels. Packed inputs are
//! BF16, padded to 8 or 16 rows per vector with 16/32-byte alignment. The
//! 16 lanes for each row visit the K dimension in precisely the same order
//! as a single request. Every output pair is independent.

use super::rows::{each, each2, each4, finish, mac2, scale16};
use super::{ld, vector};
use core::arch::{asm, nvptx::*};

#[inline(always)]
pub(super) unsafe fn wide(x: *const u32, offset: u32) -> [u32; 8] {
    let (a, b, c, d, e, f, g, h): (u32, u32, u32, u32, u32, u32, u32, u32);
    asm!("ld.global.v8.b32 {{{a},{b},{c},{d},{e},{f},{g},{h}}}, [{p}];",
      a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
      e=out(reg32)e,f=out(reg32)f,g=out(reg32)g,h=out(reg32)h,
      p=in(reg64)x.add(offset as usize),options(nostack,readonly));
    [a, b, c, d, e, f, g, h]
}

#[inline(always)]
pub(super) unsafe fn decode(word: u32, shift: u32, s: f32) -> u32 {
    let a = (word >> shift) as i8 as f32;
    let b = (word >> (shift + 8)) as i8 as f32;
    let (u, v) = mac2(a, b, s, 0., 0.);
    let w: u32;
    asm!("cvt.rn.bf16x2.f32 {o}, {v}, {u};",o=out(reg32)w,u=in(reg32)u,v=in(reg32)v,options(nomem,nostack,pure));
    w
}

#[inline(always)]
unsafe fn add(x: u32, w: f32, acc: [f32; 2]) -> [f32; 2] {
    let (a, b) = mac2(
        f32::from_bits(x << 16),
        f32::from_bits(x & 0xffff0000),
        w,
        acc[0],
        acc[1],
    );
    [a, b]
}

#[inline(always)]
unsafe fn panel<const K: u32, const D: usize>(
    x: *const u32,
    weights: *const u32,
    scales: *const u16,
    y: *mut u16,
    row: u32,
    m: u32,
) {
    let lane = _thread_idx_x() & 15;
    let mut sums = [[0f32; 2]; 16];
    for tile in 0..K / 256 {
        let group = row / 16 * (K / 128) + tile * 2;
        let stride = row % 16 * 16 + lane;
        let mut data = [0u32; 4];
        each4!(4, h, {
            data[h] = ld(weights, (group * 2 + h as u32) * 256 + stride);
        });
        let sc = group * 16 + row % 16;
        let factors = [scale16(ld(scales, sc)), scale16(ld(scales, sc + 16))];
        each4!(4, h, {
            let s = factors[h / 2];
            let w = [decode(data[h], 0, s), decode(data[h], 16, s)];
            each4!(4, i, {
                let pos = tile * 256 + (4 * h + i) as u32 * 16 + lane;
                let v = f32::from_bits(if i & 1 == 0 {
                    w[i / 2] << 16
                } else {
                    w[i / 2] & 0xffff0000
                });
                if K == 4096 {
                    each2!(D.div_ceil(16), g, {
                        let z = wide(x, (g as u32 * K + pos) * 8);
                        each!(8, j, {
                            let t = g * 8 + j;
                            if t < D / 2 {
                                sums[t] = add(z[j], v, sums[t]);
                            }
                        });
                    });
                } else {
                    each4!(D.div_ceil(8), g, {
                        let z = vector(x, (g as u32 * K + pos) * 4);
                        each4!(4, j, {
                            let t = g * 4 + j;
                            if t < D / 2 {
                                sums[t] = add(z[j], v, sums[t]);
                            }
                        });
                    });
                }
            });
        });
    }
    each2!(D.div_ceil(16), g, {
        each!(8, j, {
            let t = g * 8 + j;
            if t < D / 2 {
                each2!(2, b, {
                    let value = finish(sums[t][b]);
                    if lane == 0 {
                        *y.add(((t * 2 + b) as u32 * m + row) as usize) = value;
                    }
                });
            }
        });
    });
}

macro_rules! entry {
    ($name:ident,$k:literal,$d:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            w: *const u32,
            s: *const u16,
            z: *const u32,
            zs: *const u16,
            dst: *mut u16,
        ) {
            let r = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) / 16;
            let (weights, scales, output, i, m) = if $k == 2048 && r >= 8192 {
                (z, zs, dst.add(8192 * $d), r - 8192, 4096)
            } else {
                (w, s, dst, r, if $k == 2048 { 8192 } else { 2048 })
            };
            panel::<$k, $d>(x, weights, scales, output, i, m)
        }
    };
}
entry!(panel_i8_2048_20, 2048, 20);
entry!(panel_i8_2048_24, 2048, 24);
entry!(panel_i8_2048_26, 2048, 26);
entry!(panel_i8_2048_28, 2048, 28);
entry!(panel_i8_2048_32, 2048, 32);
entry!(panel_i8_4096_20, 4096, 20);
entry!(panel_i8_4096_24, 4096, 24);
entry!(panel_i8_4096_26, 4096, 26);
entry!(panel_i8_4096_28, 4096, 28);
entry!(panel_i8_4096_32, 4096, 32);
