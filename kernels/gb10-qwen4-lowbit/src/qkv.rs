//! Lossless Qwen4 attention projections. A warp consumes two neighboring
//! rows in 1024-column segments. Columns within each lane advance by 16.
//!
//! SAFETY: qkv.py supplies the permuted BF16 tiles and 16 threads per
//! output row. Each kernel uses 2048 or 4096 input channels. D=1 reads
//! BF16 directly, otherwise the activation packs 2 or 8 positions per
//! group, zero padded and aligned to 16 bytes for vector loads. Outputs
//! are independent BF16 matrices with D rows that never alias an input.
//! PLANES uses 4 low words and 2 exponent words per aligned vector
//! load. The third exponent plane and the escape word stay scalar.
//! Both inputs to a joint launch must use the same physical layout.
use super::{
    exponent::Data,
    ld,
    rows::{each, each4, finish, mac2},
    vector,
};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn from_lane(word: u32, lane: u32) -> f32 {
    let bits: u32;
    asm!("shfl.sync.idx.b32 {r}, {x}, {s}, 31, 0xffffffff;",
         r=out(reg32) bits, x=in(reg32) word, s=in(reg32) lane, options(nostack));
    f32::from_bits(bits << 16)
}

// Compile-time indices let the 32-row panel keep every partial sum
// in registers through the same 16-lane reductions as the 16-row case.
macro_rules! each2_chunks {
    ($count:expr,$i:ident,$body:block) => {{
        each!($count.min(8), $i, $body);
        if $count > 8 {
            each!($count - 8, j, {
                let $i = j + 8;
                $body
            });
        }
    }};
}

#[inline(always)]
unsafe fn dense<
    const D: usize,
    const WIDE: bool,
    const VEC: bool,
    const K: u32,
    const PLANES: bool,
>(
    x: *const u32,
    data: Data,
    dst: *mut u16,
    row: u32,
    rows: u32,
    lane: u32,
) {
    let col = lane % 16;
    let mut acc = [0.0f32; D];
    for i in 0..K / 1024 {
        let g = row / 2 * (K / 1024) + i;
        data.read::<false, PLANES, false>(g, lane, WIDE, true, |j, w| {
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
                    each4!(D.div_ceil(8), stripe, {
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
    // sixteen independent pairs, in two chunks of up to eight pairs.
    if D == 1 {
        let v = finish(acc[0]);
        if col == 0 {
            *dst.add(row as usize) = v;
        }
    } else {
        each2_chunks!(D / 2, i, {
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
    ($n:ident,$d:literal,$w:literal,$v:literal,$k:literal,$m:literal) => {
        entry!($n, $d, $w, $v, $k, $m, false);
    };
    ($n:ident,$d:literal,$w:literal,$v:literal,$k:literal,$m:literal,$planes:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $n(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            dst: *mut u16,
        ) {
            let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
            dense::<$d, $w, $v, $k, $planes>(
                x,
                Data { low, high, side },
                dst,
                tid / 16,
                $m,
                tid % 32,
            );
        }
    };
}
entry!(qkv_d1, 1, false, false, 2048, 8192);
entry!(qkv_d2, 2, true, false, 2048, 8192);
entry!(qkv_d4, 4, true, false, 2048, 8192);
entry!(qkv_d6, 6, true, false, 2048, 8192);
entry!(qkv_d8, 8, true, false, 2048, 8192);
entry!(qkv_d10, 10, false, true, 2048, 8192);
entry!(qkv_d12, 12, true, true, 2048, 8192);
entry!(qkv_d14, 14, true, true, 2048, 8192);
entry!(qkv_d16, 16, true, true, 2048, 8192);

// The output projections of both attention types have the same shape.
// One position. 128 blocks of 8 full warps, two output rows per warp.
// Keep the independent-load entry for the matched control.
#[inline(always)]
unsafe fn shared<const PLANES: bool>(
    x: *const u16,
    low: *const u32,
    high: *const u32,
    side: *const u32,
    dst: *mut u16,
) {
    let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = tid % 32;
    let col = tid % 16;
    let row = tid / 16;
    let data = Data { low, high, side };
    let mut acc = 0.0f32;
    // Keep this as a straight D=1 entry. Both half-warps read the
    // same vector. All lanes reach each shfl after an optional exponent
    // escape. No BF16 pairing or additional alignment is required.
    for i in 0..4 {
        let g = row / 2 * 4 + i;
        data.read::<false, PLANES, false>(g, lane, false, false, |j, w| {
            macro_rules! step {
                ($t:literal) => {{
                    let a = f32::from_bits(w[$t] << 16);
                    let b = f32::from_bits(w[$t] & 0xffff0000);
                    let base = i * 1024 + j * 128 + $t * 32;
                    let p = ld(x, base + lane) as u32;
                    let first = from_lane(p, col);
                    let second = from_lane(p, col + 16);
                    acc += first * a;
                    acc += second * b;
                }};
            }
            step!(0);
            step!(1);
            step!(2);
            step!(3);
        });
    }
    let y = finish(acc);
    if col == 0 {
        *dst.add(row as usize) = y;
    }
}

macro_rules! shared_output {
    ($name:ident,$planes:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u16,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            dst: *mut u16,
        ) {
            shared::<$planes>(x, low, high, side, dst)
        }
    };
}
shared_output!(attn_out_shared, false);
shared_output!(vattn_out_shared, true);
entry!(attn_out_d1, 1, false, false, 4096, 2048);
entry!(attn_out_d2, 2, false, false, 4096, 2048);
entry!(attn_out_d4, 4, false, false, 4096, 2048);
entry!(attn_out_d6, 6, false, true, 4096, 2048);
entry!(attn_out_d8, 8, false, true, 4096, 2048);
entry!(attn_out_d10, 10, false, true, 4096, 2048);
entry!(attn_out_d12, 12, true, true, 4096, 2048);
entry!(attn_out_d14, 14, true, true, 4096, 2048);
entry!(attn_out_d16, 16, true, true, 4096, 2048);

// Launch with 4096 (Z), 8192 (sparse query) or 12288 (QKV and Z)
// channels. In the last case the split is at a full warp boundary.
// A single packed activation supplies both projections. Write separate
// contiguous [D, 8192] and [D, 4096] matrices to avoid a strided copy.
macro_rules! joint {
    ($n:ident,$d:literal,$w:literal,$v:literal) => {
        joint!($n, $d, $w, $v, false);
    };
    ($n:ident,$d:literal,$w:literal,$v:literal,$planes:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $n(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            low_z: *const u32,
            high_z: *const u32,
            side_z: *const u32,
            dst: *mut u16,
        ) {
            let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
            let rows = _grid_dim_x() * _block_dim_x() / 16;
            let index = tid / 16;
            let (data, output, row, count) = if index >= 8192 {
                (
                    Data {
                        low: low_z,
                        high: high_z,
                        side: side_z,
                    },
                    dst.add(8192 * $d),
                    index - 8192,
                    4096,
                )
            } else {
                (Data { low, high, side }, dst, index, rows.min(8192))
            };
            dense::<$d, $w, $v, 2048, $planes>(x, data, output, row, count, tid % 32);
        }
    };
}
joint!(attn_in_d1, 1, true, false);
joint!(attn_in_d2, 2, true, false);
joint!(attn_in_d4, 4, false, false);
joint!(attn_in_d6, 6, true, true);
joint!(attn_in_d8, 8, false, true);
joint!(attn_in_d10, 10, false, true);
joint!(attn_in_d12, 12, false, true);
joint!(attn_in_d14, 14, true, true);
joint!(attn_in_d16, 16, true, true);
// Two independent 16-position panels. Read the exponent halves in a loop.
joint!(attn_in_d32, 32, false, true);

// The vector entries share one kernel for QKV-only, Z-only, sparse
// queries and fused QKV+Z. Use a loop over the two halves at D=2..8.
joint!(vattn_in_d1, 1, true, false, true);
joint!(vattn_in_d2, 2, false, false, true);
joint!(vattn_in_d4, 4, false, false, true);
joint!(vattn_in_d6, 6, false, true, true);
joint!(vattn_in_d8, 8, false, true, true);
joint!(vattn_in_d10, 10, false, true, true);
joint!(vattn_in_d12, 12, false, true, true);
joint!(vattn_in_d14, 14, true, true, true);
joint!(vattn_in_d16, 16, true, true, true);
entry!(vattn_out_d1, 1, false, false, 4096, 2048, true);
entry!(vattn_out_d2, 2, false, false, 4096, 2048, true);
entry!(vattn_out_d4, 4, false, false, 4096, 2048, true);
entry!(vattn_out_d6, 6, false, true, 4096, 2048, true);
entry!(vattn_out_d8, 8, false, true, 4096, 2048, true);
entry!(vattn_out_d10, 10, false, true, 4096, 2048, true);
entry!(vattn_out_d12, 12, true, true, 4096, 2048, true);
entry!(vattn_out_d14, 14, true, true, 4096, 2048, true);
entry!(vattn_out_d16, 16, true, true, 4096, 2048, true);
