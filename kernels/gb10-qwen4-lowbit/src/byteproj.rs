//! Select bytes in FP32 without repacking signed projections for decode.
//! Each of the 16 lanes visits k = lane + 16 * i in increasing order.
//! Select one code byte at a time to form 32768 + (q + 128).
//! For finite positive FP16 scale s, 32896*s = (257*s)*128 is exact
//! in FP32. A fused multiply-add with -32896*s yields q*s exactly.
//! Round to BF16 *before* using the result for all active rows.
//!
//! SAFETY: The caller supplies full, aligned K=2048 QKV and Z matrices,
//! or K=4096 projections, either in lane order or the vectorized signed
//! layout. The input is D x K or padded in groups of PACK as indicated.
//! Launch exactly 16 threads per output channel with complete warps.

use super::rows::{each, each4, finish, mac2, scale16};
use super::{ld, pack, vector};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn code<const N: u32>(word: u32) -> f32 {
    // Bytes of 0x4700bb00. Select byte N from the word and use bytes
    // 0, 0, 3 of the immediate for the other positions.
    let v: f32;
    asm!("prmt.b32 {v},{a},0x47000000,{s};",
        v=out(reg32)v,a=in(reg32)word,s=const 0x7404 | (N << 4),
        options(nomem,nostack,pure));
    v
}

#[inline(always)]
pub(super) unsafe fn two<const N: u32, const T: u32>(bits: u32, scale: f32) -> u32 {
    let b = -32896.0 * scale;
    let (u, v) = mac2(code::<N>(bits), code::<T>(bits), scale, b, b);
    pack(u, v)
}

#[inline(always)]
fn lo(w: u32) -> f32 {
    f32::from_bits(w << 16)
}
#[inline(always)]
fn hi(w: u32) -> f32 {
    f32::from_bits(w & 0xffff0000)
}

#[inline(always)]
unsafe fn project<const K: u32, const D: usize, const RAW: bool, const PACK: usize>(
    x: *const u32,
    w: *const u32,
    scale: *const u32,
    dst: *mut u16,
    row: u32,
    m: u32,
) {
    let lane = _thread_idx_x() % 16;
    let mut sum = [[0f32; 2]; 4];
    for tile in 0..K / 256 {
        let (data, scales) = if RAW {
            let off = row / 16 * (K / 128) + tile * 2;
            let tag = off * 16 + row % 16;
            // Each 128-column group has two 64-column strips.
            // The next strip begins 16 rows times 16 words later.
            let a = (tag * 2 - row % 16) * 16 + lane;
            let f = scale.cast::<u16>();
            (
                [
                    ld(w, a) ^ 0x80808080,
                    ld(w, a + 256) ^ 0x80808080,
                    ld(w, a + 512) ^ 0x80808080,
                    ld(w, a + 768) ^ 0x80808080,
                ],
                (ld(f, tag) as u32) | ((ld(f, tag + 16) as u32) << 16),
            )
        } else {
            // Only the development scan measures the prepacked variant.
            let base = row / 2 * (K / 256) + tile;
            (
                vector(w, (base * 32 + (row & 1) * 16 + lane) * 4),
                ld(scale, row * (K / 256) + tile),
            )
        };
        each4!(4, h, {
            let s = scale16((scales >> ((h / 2) * 16)) as u16);
            let weights = [two::<0, 1>(data[h], s), two::<2, 3>(data[h], s)];
            each4!(4, a, {
                let pos = tile * 256 + (4 * h + a) as u32 * 16 + lane;
                let v = if a & 1 == 0 {
                    lo(weights[a >> 1])
                } else {
                    hi(weights[a >> 1])
                };
                let group = if PACK == 8 {
                    vector(x, pos * 4)
                } else {
                    [0; 4]
                };
                each4!(D.div_ceil(2), t, {
                    if t * 2 + 1 == D {
                        let f = lo(ld(x.cast::<u16>(), (t * 2) as u32 * K + pos) as u32);
                        asm!("fma.rn.f32 {r},{x},{w},{r};",r=inout(reg32)sum[t][0],x=in(reg32)f,w=in(reg32)v,options(nomem,nostack,pure));
                    } else {
                        let (q, r) = if PACK == 1 {
                            let f = x.cast::<u16>();
                            let z = (t * 2) as u32 * K + pos;
                            (lo(ld(f, z) as u32), lo(ld(f, z + K) as u32))
                        } else {
                            let z = if PACK == 8 {
                                group[t]
                            } else {
                                ld(x, t as u32 * K + pos)
                            };
                            (lo(z), hi(z))
                        };
                        let (u, b) = mac2(q, r, v, sum[t][0], sum[t][1]);
                        sum[t] = [u, b];
                    }
                });
            });
        });
    }
    each!(D, j, {
        let z = finish(sum[j / 2][j & 1]);
        if lane == 0 {
            *dst.add((j as u32 * m + row) as usize) = z;
        }
    });
}

macro_rules! entry {
    ($name:ident,$k:literal,$d:literal,$raw:literal,$size:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            w: *const u32,
            s: *const u32,
            z: *const u32,
            zs: *const u32,
            dst: *mut u16,
        ) {
            let row = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) / 16;
            let (data, scale, out, i, m) = if $k == 2048 && row >= 8192 {
                (z, zs, dst.add(8192 * $d), row - 8192, 4096)
            } else {
                (w, s, dst, row, if $k == 2048 { 8192 } else { 2048 })
            };
            project::<$k, $d, $raw, $size>(x, data, scale, out, i, m);
        }
    };
}
entry!(byte_2048_1, 2048, 1, true, 1);
entry!(byte_2048_2, 2048, 2, true, 1);
entry!(byte_2048_3, 2048, 3, true, 1);
entry!(byte_2048_4, 2048, 4, true, 2);
entry!(byte_2048_5, 2048, 6, true, 2);
entry!(byte_2048_6, 2048, 6, true, 2);
entry!(byte_2048_7, 2048, 8, true, 8);
entry!(byte_2048_8, 2048, 8, true, 2);
entry!(byte_4096_1, 4096, 1, true, 1);
entry!(byte_4096_2, 4096, 2, true, 2);
entry!(byte_4096_3, 4096, 4, true, 8);
entry!(byte_4096_4, 4096, 4, true, 8);
entry!(byte_4096_5, 4096, 6, true, 8);
entry!(byte_4096_6, 4096, 6, true, 2);
entry!(byte_4096_7, 4096, 8, true, 8);
entry!(byte_4096_8, 4096, 8, true, 8);
