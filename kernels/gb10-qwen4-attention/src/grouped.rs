//! Single-query groups at fixed capacity. Each grid plane owns one KV
//! head and eight query heads. Independent 64-bit device positions change
//! on every replay. Skip future keys and values, including poisoned tails.
//!
//! SAFETY: the private batch reserves one position in 0..2048 for each
//! slot before replay. Launch whole warps along X, slots along Y and
//! two heads along Z. Read contiguous aligned BF16 V with 256 channels.
//! Four blocks of 64 threads own the 128 pairs of output channels.
//! Store 16*2048 probability entries per slot, packing the live 128-key
//! tiles together. Keep the final tile's padding. Each head also has
//! one reciprocal and 16 FP32 scales. Only live scales participate.
use super::{permute, vec2};
use crate::attend::{mma8, pair};
use crate::tiles::fma;
use core::arch::nvptx::*;
const CAP: u32 = 2048;

// Only the last 128-key tile multiplies by the final reciprocal.
// The two source products round before the last fused multiply-add.
#[inline(always)]
unsafe fn fold(old: f32, v: f32, scale: f32, a: f32, first: bool, last: bool) -> f32 {
    if last {
        if first {
            v * a
        } else {
            fma(v, a, old * (a * scale))
        }
    } else if first {
        v
    } else {
        fma(old, scale, v)
    }
}
#[inline(always)]
unsafe fn grab(p: *const u32, ok: bool) -> [u32; 2] {
    if ok {
        vec2(p)
    } else {
        [0; 2]
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn group_value(
    prob: *const u32,
    v: *const u32,
    alpha: *const f32,
    scale: *const f32,
    y: *mut u32,
    pos: *const i64,
) {
    let j = _block_idx_y();
    let g = _block_idx_z();
    let x = *pos.add(j as usize);
    if x < 0 || x >= CAP as i64 {
        return;
    }
    let n = x as u32 + 1;
    let m = (n + 127) / 128;
    let t = _thread_idx_x();
    let (u, r) = (t % 32 / 4, t % 4);
    let warp = (_block_idx_x() * _block_dim_x() + t) / 32;
    let h = g * 8 + u;
    let row = g * 8 + r * 2;
    let d = (warp * 8 + u) * 2;
    let a0 = *alpha.add((j * 16 + row) as usize);
    let a1 = *alpha.add((j * 16 + row + 1) as usize);
    let mut acc = [[0.0f32; 4]; 2];
    let mut i = 0u32;
    while i < m {
        let mut cur = [[0.0f32; 4]; 2];
        // Each lane reads four adjacent BF16 values from two rows.
        // Transpose pairs into two K=8 instructions in channel order.
        e16!(a, {
            let key = i * 128 + a as u32 * 8 + r * 2;
            let src = v.add((((j * 2 + g) * CAP + key) * 128 + d) as usize);
            let lo = grab(src, key < n);
            let hi = grab(src.add(128), key + 1 < n);
            let w = *prob.add((j * 16 * CAP / 2 + h * m * 64 + key / 2) as usize);
            e2!(p, {
                let aa = permute::<0x5410>(lo[p], hi[p]);
                let bb = permute::<0x7632>(lo[p], hi[p]);
                cur[p] = mma8(aa, bb, w, cur[p]);
            });
        });
        let b0 = *scale.add((j * 16 * CAP / 128 + row * m + i) as usize);
        let b1 = *scale.add((j * 16 * CAP / 128 + (row + 1) * m + i) as usize);
        e2!(b, {
            e4!(p, {
                let sc = if p % 2 == 0 { b0 } else { b1 };
                let a = if p % 2 == 0 { a0 } else { a1 };
                acc[b][p] = fold(acc[b][p], cur[b][p], sc, a, i == 0, i + 1 == m);
            });
        });
        i += 1;
    }
    e2!(b, {
        let dst = y.add(((j * 16 + row) * 128 + d + b as u32) as usize);
        *dst = pair(acc[b][0], acc[b][2]);
        *dst.add(128) = pair(acc[b][1], acc[b][3]);
    });
}
