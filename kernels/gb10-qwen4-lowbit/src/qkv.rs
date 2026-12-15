//! Lossless Qwen4 linear attention QKV. A warp loads 2 x 1024 weights
//! in the expert exponent format, reordered into two half-warp dot
//! products. Columns within each lane still advance by exactly 16.
//!
//! SAFETY: qkv.py supplies an 8192 x 2048 matrix in the permuted layout
//! and launches exactly 16 threads/output channel. D = 1 reads BF16,
//! otherwise x holds 2048 columns per group of 2 (scalar) or 8
//! (vector) BF16 positions. The last group is zero padded and each
//! eight-position group starts at a 16-byte boundary. The destination holds
//! D x 8192 BF16 values and never aliases any input.
use super::{
    exponent::Data,
    ld,
    rows::{each, each2, each4, finish, mac2},
    vector,
};
use core::arch::nvptx::*;

#[inline(always)]
unsafe fn dense<const D: usize, const WIDE: bool, const VEC: bool>(
    x: *const u32,
    data: Data,
    dst: *mut u16,
) {
    const K: u32 = 2048;
    let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let rows = 8192;
    let row = tid / 16;
    let lane = tid % 32;
    let col = tid % 16;
    let mut acc = [0.0f32; D];
    for i in 0..K / 1024 {
        let g = tid / 32 * (K / 1024) + i;
        data.tile(g, lane, WIDE, true, |j, w| {
            each4!(4, t, {
                let a = f32::from_bits(w[t] << 16);
                let b = f32::from_bits(w[t] & 0xffff0000);
                let q = i * 1024 + j * 128 + t as u32 * 32 + col;
                if D == 1 {
                    let r0 = f32::from_bits((ld(x as *const u16, q) as u32) << 16);
                    let r1 = f32::from_bits((ld(x as *const u16, q + 16) as u32) << 16);
                    acc[0] += r0 * a;
                    acc[0] += r1 * b;
                } else {
                    each2!(D.div_ceil(8), stripe, {
                        let pos = stripe as u32 * K * 4 + q * 4;
                        let first_four = if VEC { vector(x, pos) } else { [0; 4] };
                        let next_four = if VEC { vector(x, pos + 64) } else { [0; 4] };
                        each4!(4, pair, {
                            let r = stripe * 4 + pair;
                            if 2 * r < D {
                                let p = q + r as u32 * K;
                                let first = if VEC { first_four[pair] } else { ld(x, p) };
                                let second = if VEC { next_four[pair] } else { ld(x, p + 16) };
                                let (s, v) = mac2(
                                    f32::from_bits(first << 16),
                                    f32::from_bits(first & 0xffff0000),
                                    a,
                                    acc[2 * r],
                                    acc[2 * r + 1],
                                );
                                (acc[2 * r], acc[2 * r + 1]) = mac2(
                                    f32::from_bits(second << 16),
                                    f32::from_bits(second & 0xffff0000),
                                    b,
                                    s,
                                    v,
                                );
                            }
                        });
                    });
                }
            });
        });
    }
    // The first specialization has no partner. The others emit up to
    // eight independent pairs without storing the accumulators in memory.
    if D == 1 {
        let v = finish(acc[0]);
        if col == 0 {
            *dst.add(row as usize) = v;
        }
    } else {
        each!(D / 2, i, {
            let first = finish(acc[2 * i]);
            let second = finish(acc[2 * i + 1]);
            if col == 0 {
                let start = 2 * i as u32 * rows + row;
                *dst.add(start as usize) = first;
                *dst.add((start + rows) as usize) = second;
            }
        });
    }
}
macro_rules! entry {
    ($n:ident,$d:literal,$w:literal,$v:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $n(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            dst: *mut u16,
        ) {
            dense::<$d, $w, $v>(x, Data { low, high, side }, dst);
        }
    };
}
entry!(qkv_d1, 1, false, false);
entry!(qkv_d2, 2, true, false);
entry!(qkv_d4, 4, true, false);
entry!(qkv_d6, 6, true, false);
entry!(qkv_d8, 8, true, false);
entry!(qkv_d10, 10, false, true);
entry!(qkv_d12, 12, true, true);
entry!(qkv_d14, 14, true, true);
entry!(qkv_d16, 16, true, true);
