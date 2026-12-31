//! One exact INT8 attention projection for one to eight verification rows.
//! Each half warp reduces one channel in the same order as signed::project.
//! Keep BF16 activations and round dequantized weights to BF16 before FMA.
//!
//! SAFETY: 16 threads per output channel. For K=2048, launch 8192
//! channels for Q, or 8192 + 4096 for QKV and Z. For K=4096 launch
//! 2048 channels for the output. Both weights use signed::pack with
//! aligned 16-byte vectors and paired groups of positive FP16 scales.
//! D<=3: contiguous D x K BF16. D=4..6: pairs padded to even length.
//! D=7,8: K x 8 BF16, padded and 16-byte aligned. All D output rows
//! are disjoint and live. Z starts at 8192*D, not a rounded width.
use super::rows::{each, each2, each4, finish, scale16};
use super::{byteproj, dual::read4, ld, paired_panel::mixed2, signed, vector};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn single(a: u16, w: u16, v: f32) -> f32 {
    let result: f32;
    asm!("fma.rn.f32.bf16 {d},{a},{w},{c};",d=out(reg32)result,a=in(reg16)a,w=in(reg16)w,c=in(reg32)v,options(pure,nomem,nostack));
    result
}

#[inline(always)]
unsafe fn project<const K: u32, const D: usize>(
    x: *const u16,
    weights: *const u32,
    scale: *const u32,
    z: *const u32,
    zs: *const u32,
    dst: *mut u16,
) {
    let thread = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = thread % 16;
    let r = thread / 16;
    let (w, s, out, row, pitch) = if K == 2048 && r >= 8192 {
        (z, zs, dst.add(8192 * D), r - 8192, 4096u32)
    } else {
        (weights, scale, dst, r, if K == 2048 { 8192 } else { 2048 })
    };
    let mut sum = [0.0f32; D];
    for tile in 0..K / 256 {
        let p = ((row / 2 * (K / 256) + tile) * 32 + (row & 1) * 16 + lane) * 4;
        let words = read4(w, p);
        let scales = ld(s, row * (K / 256) + tile);
        each4!(4, h, {
            let sc = scale16((scales >> (16 * (h / 2))) as u16);
            each2!(2, u, {
                let data = words[h];
                let pair = if (K == 4096 && (D == 2 || D == 3)) || (K == 2048 && D == 1) {
                    signed::weight(data, 16 * u as u32, sc)
                } else if u == 0 {
                    byteproj::two::<0, 1>(data, sc)
                } else {
                    byteproj::two::<2, 3>(data, sc)
                };
                each2!(2, v, {
                    let pos = tile * 256 + (4 * h + 2 * u + v) as u32 * 16 + lane;
                    let w = (pair >> (v * 16)) as u16;
                    if D <= 3 {
                        each!(D, j, {
                            let a = ld(x, j as u32 * K + pos);
                            sum[j] = single(a, w, sum[j]);
                        });
                    } else {
                        let mut src = [0u32; 4];
                        if D >= 7 {
                            src = vector(x.cast(), pos * 4);
                        } else {
                            each4!(D.div_ceil(2), j, {
                                src[j] = ld(x.cast::<u32>(), j as u32 * K + pos);
                            });
                        }
                        each4!(D.div_ceil(2), j, {
                            let z = src[j];
                            if j * 2 + 1 < D {
                                let (a, b) = mixed2(z, w, sum[2 * j], sum[2 * j + 1]);
                                sum[2 * j] = a;
                                sum[2 * j + 1] = b;
                            } else {
                                sum[2 * j] = single(z as u16, w, sum[2 * j]);
                            }
                        });
                    }
                });
            });
        });
    }
    each!(D, j, {
        let v = finish(sum[j]);
        if lane == 0 {
            *out.add((j as u32 * pitch + row) as usize) = v;
        }
    });
}

macro_rules! entry {
    ($name:ident,$k:literal,$d:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u16,
            w: *const u32,
            s: *const u32,
            z: *const u32,
            zs: *const u32,
            dst: *mut u16,
        ) {
            project::<$k, $d>(x, w, s, z, zs, dst)
        }
    };
}
entry!(nq_2048_1, 2048, 1);
entry!(nq_2048_2, 2048, 2);
entry!(nq_2048_3, 2048, 3);
entry!(nq_2048_4, 2048, 4);
entry!(nq_2048_5, 2048, 5);
entry!(nq_2048_6, 2048, 6);
entry!(nq_2048_7, 2048, 7);
entry!(nq_2048_8, 2048, 8);
entry!(nq_4096_1, 4096, 1);
entry!(nq_4096_2, 4096, 2);
entry!(nq_4096_3, 4096, 3);
entry!(nq_4096_4, 4096, 4);
entry!(nq_4096_5, 4096, 5);
entry!(nq_4096_6, 4096, 6);
entry!(nq_4096_7, 4096, 7);
entry!(nq_4096_8, 4096, 8);
