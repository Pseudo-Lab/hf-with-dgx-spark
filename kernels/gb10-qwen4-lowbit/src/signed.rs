//! Verify several positions against the same groupwise INT8 projection.
//! One half warp owns one output channel and visits k mod 16 in order.
//! The Z matrix follows QKV in the same grid. A vector read provides
//! 16 coefficients. Early BF16 rounding matches Symmetric.reference.
//!
//! SAFETY: A grid of M*16 threads, M=12288 for K=2048 and
//! M=2048 for K=4096. Groups use 128 contiguous coefficients and FP16
//! scales. The signed codes have their high bit inverted before packing.
//! Each pair of rows shares K/256 groups of [2,16,4,4] bytes. Scales
//! are in row order, paired in 32-bit words. Vector loads are 16-byte aligned.
//! Input holds one BF16 row or D rows packed in 2- or 8-element groups,
//! aligned to 2, 4 or 16 bytes respectively. Output owns D*M disjoint
//! BF16 values. Each warp reaches every reduction with all lanes active.

use super::rows::{each, each2, each4, finish, mac2, scale16};
use super::{ld, vector};
use core::arch::{asm, nvptx::*};

#[inline(always)]
fn lo(w: u32) -> f32 {
    f32::from_bits(w << 16)
}
#[inline(always)]
fn hi(w: u32) -> f32 {
    f32::from_bits(w & 0xffff0000)
}

#[inline(always)]
fn code(word: u32, shift: u32) -> f32 {
    // After inverting bit 7 the stored byte is q+128. In [256,512)
    // the low 8 integer bits start at bit 15, yielding q+384.
    f32::from_bits(0x43800000 | (((word >> shift) & 255) << 15))
}

#[inline(always)]
pub(super) unsafe fn weight(bits: u32, shift: u32, scale: f32) -> u32 {
    let a = code(bits, shift);
    let b = code(bits, shift + 8);
    // 384 times a finite, positive binary16 scale is exact in FP32.
    // Both products are independent. Round each to BF16 *before* use.
    let bias = -384.0 * scale;
    let (u, v) = mac2(a, b, scale, bias, bias);
    let w: u32;
    asm!("cvt.rn.bf16x2.f32 {d}, {b}, {a};",d=out(reg32)w,a=in(reg32)u,b=in(reg32)v,options(nomem,nostack,pure));
    w
}

#[inline(always)]
unsafe fn project<const K: u32, const D: usize, const VECTOR: bool>(
    x: *const u32,
    weights: *const u32,
    scale: *const u32,
    y: *mut u16,
    row: u32,
    m: u32,
) {
    let lane = _thread_idx_x() % 16;
    let mut sum = [[0f32; 2]; D];
    for tile in 0..K / 256 {
        let base = row / 2 * (K / 256) + tile;
        let data = vector(weights, (base * 32 + (row & 1) * 16 + lane) * 4);
        let scales = ld(scale, row * (K / 256) + tile);
        each4!(4, h, {
            let s = scale16((scales >> ((h / 2) * 16)) as u16);
            let w = [weight(data[h], 0, s), weight(data[h], 16, s)];
            each4!(4, a, {
                let pos = tile * 256 + (4 * h + a) as u32 * 16 + lane;
                let value = if a & 1 == 0 {
                    lo(w[a >> 1])
                } else {
                    hi(w[a >> 1])
                };
                if D == 1 {
                    let input = lo(ld(x.cast::<u16>(), pos) as u32);
                    asm!("fma.rn.f32 {r},{x},{w},{r};",r=inout(reg32)sum[0][0],x=in(reg32)input,w=in(reg32)value,options(nomem,nostack,pure));
                } else if VECTOR {
                    each2!(D.div_ceil(8), group, {
                        let bundle = vector(x, (group as u32 * K + pos) * 4);
                        each4!(4, j, {
                            let t = group * 4 + j;
                            if t < D / 2 {
                                let z = bundle[j];
                                let (u, v) = mac2(lo(z), hi(z), value, sum[t][0], sum[t][1]);
                                sum[t] = [u, v];
                            }
                        });
                    });
                } else {
                    each!(D / 2, t, {
                        let z = ld(x, t as u32 * K + pos);
                        let (u, v) = mac2(lo(z), hi(z), value, sum[t][0], sum[t][1]);
                        sum[t] = [u, v];
                    });
                }
            });
        });
    }
    each!(if D == 1 { 1 } else { D / 2 }, t, {
        each2!(if D == 1 { 1 } else { 2 }, j, {
            let result = finish(sum[t][j]);
            if lane == 0 {
                *y.add(((t * 2 + j) as u32 * m + row) as usize) = result;
            }
        });
    });
}
macro_rules! entry {
    ($name:ident,$k:literal,$d:literal,$vector:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            w: *const u32,
            s: *const u32,
            z: *const u32,
            zs: *const u32,
            dst: *mut u16,
        ) {
            let r = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) / 16;
            let (data, scale, out, i, m) = if $k == 2048 && r >= 8192 {
                (z, zs, dst.add(8192 * $d), r - 8192, 4096)
            } else {
                (w, s, dst, r, if $k == 2048 { 8192 } else { 2048 })
            };
            project::<$k, $d, $vector>(x, data, scale, out, i, m);
        }
    };
}
entry!(sq_2048_1, 2048, 1, false);
entry!(sq_2048_2, 2048, 2, false);
entry!(sq_2048_4, 2048, 4, false);
entry!(sq_2048_6, 2048, 6, true);
entry!(sq_2048_8, 2048, 8, true);
entry!(sq_2048_14, 2048, 14, true);
entry!(sq_2048_16, 2048, 16, true);
entry!(sq_4096_4, 4096, 4, false);
entry!(sq_4096_6, 4096, 6, true);
entry!(sq_4096_8, 4096, 8, true);
entry!(sq_4096_10, 4096, 10, true);
entry!(sq_4096_12, 4096, 12, true);
entry!(sq_4096_14, 4096, 14, true);
entry!(sq_4096_16, 4096, 16, true);
