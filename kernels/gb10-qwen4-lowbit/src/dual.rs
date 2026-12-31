//! Pair two adjacent output channels without splitting a reduction.
//!
//! Each lane visits k = lane + 16*i in increasing order. The weight
//! conversion rounds to BF16 before MAC, just as in the one-row oracle.
//! One f32x2 instruction updates two channels with the same input. No
//! accumulation ever crosses channels or verification positions.
//!
//! SAFETY: The launcher checks contiguous FP32 X[D,K], a pair of
//! INT8 rows per 16 lanes in the signed layout, and aligned FP16 scales
//! [M/2,K/256,2,2]. K=2048 has Q alone (M=8192), or QKV and Z
//! (M=8192+4096, Z in its own allocation). K=4096 has M=2048.
//! Launch exactly M/4 full warps. Output is D*M aligned BF16 values,
//! stored as two consecutive matrices for QKV and Z.

use super::rows::{each, each2, each4, finish, mac2, scale16};
use super::{byteproj, ld, signed};
use core::arch::{asm, nvptx::*};

#[inline(always)]
pub(super) unsafe fn read4(w: *const u32, pos: u32) -> [u32; 4] {
    // Stream each weight once, leaving L1 for activations.
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!("ld.global.L1::no_allocate.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",
        a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
        p=in(reg64)w.add(pos as usize),options(nostack,readonly));
    [a, b, c, d]
}

#[inline(always)]
unsafe fn decode<const K: u32>(word: u32, part: usize, scale: f32) -> u32 {
    if K == 4096 {
        signed::weight(word, (16 * part) as u32, scale)
    } else if part == 0 {
        byteproj::two::<0, 1>(word, scale)
    } else {
        byteproj::two::<2, 3>(word, scale)
    }
}

#[inline(always)]
unsafe fn project<const K: u32, const D: usize>(
    x: *const f32,
    w: *const u32,
    s: *const u64,
    z: *const u32,
    zs: *const u64,
    y: *mut u32,
) {
    let t = _thread_idx_x() + _block_idx_x() * _block_dim_x();
    let lane = t % 16;
    let r = t / 16;
    let (data, sc, out, row, pitch) = if K == 2048 && r >= 4096 {
        (z, zs, y.add(4096 * D), r - 4096, 2048)
    } else {
        (w, s, y, r, if K == 2048 { 4096 } else { 1024 })
    };
    let mut sum = [[0f32; 2]; D];
    for tile in 0..K / 256 {
        let p = row * (K / 256) + tile;
        let left = read4(data, (p * 32 + lane) * 4);
        let right = read4(data, (p * 32 + 16 + lane) * 4);
        let scales = ld(sc, p);
        each4!(4, h, {
            let s0 = scale16((scales >> (h / 2 * 16)) as u16);
            let s1 = scale16((scales >> (32 + h / 2 * 16)) as u16);
            each2!(2, u, {
                let a = decode::<K>(left[h], u, s0);
                let b = decode::<K>(right[h], u, s1);
                each2!(2, v, {
                    let pos = tile * 256 + (4 * h + u * 2 + v) as u32 * 16 + lane;
                    let expand = |word: u32| {
                        f32::from_bits(if v == 0 {
                            word << 16
                        } else {
                            word & 0xffff0000
                        })
                    };
                    let (lo, hi) = (expand(a), expand(b));
                    each!(D, j, {
                        let f = ld(x, j as u32 * K + pos);
                        let (q, k) = mac2(lo, hi, f, sum[j][0], sum[j][1]);
                        sum[j] = [q, k];
                    });
                });
            });
        });
    }
    each!(D, j, {
        let a = finish(sum[j][0]);
        let b = finish(sum[j][1]);
        if lane == 0 {
            *out.add((j as u32 * pitch + row) as usize) = a as u32 | ((b as u32) << 16);
        }
    });
}

macro_rules! entry {
    ($name:ident,$k:literal,$d:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const f32,
            w: *const u32,
            s: *const u64,
            z: *const u32,
            zs: *const u64,
            y: *mut u32,
        ) {
            project::<$k, $d>(x, w, s, z, zs, y);
        }
    };
}

entry!(dual_2048_2, 2048, 2);
entry!(dual_2048_3, 2048, 3);
entry!(dual_2048_4, 2048, 4);
entry!(dual_2048_5, 2048, 5);
entry!(dual_2048_6, 2048, 6);
entry!(dual_2048_7, 2048, 7);
entry!(dual_2048_8, 2048, 8);
entry!(dual_4096_3, 4096, 3);
entry!(dual_4096_5, 4096, 5);
entry!(dual_4096_6, 4096, 6);
