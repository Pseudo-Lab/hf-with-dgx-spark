//! Seven residual corrections for the 128-row DFlux proposal pool.
//!
//! SAFETY: issue exactly one warp. Each row has 128 BF16 scores and
//! distinct i64 vocabulary IDs in [0,248320). The 16x16 BF16 table for
//! a row contains the 16 conditional adjustments for each of the 16
//! possible predecessors. Row zero repeats the known anchor 16 times.
//! Each output owns its storage. No token ID is used as an address.

use super::ld;
use core::arch::{asm, nvptx::*};

#[inline(always)]
fn bf(v: u16) -> f32 {
    f32::from_bits(u32::from(v) << 16)
}

#[inline(always)]
fn priority(x: f32) -> u32 {
    // Match argmax over *token IDs*, including ties at signed zero.
    let raw = x.to_bits();
    let mag = raw & 0x7fff_ffff;
    if mag == 0 {
        0x8000_0000
    } else if mag > 0x7f80_0000 {
        u32::MAX
    } else if raw >> 31 == 1 {
        !raw
    } else {
        raw ^ 0x8000_0000
    }
}

#[inline(always)]
unsafe fn all_max(x: u32) -> u32 {
    let result: u32;
    asm!("redux.sync.max.u32 {r}, {x}, 0xffffffff;",
        r=out(reg32)result,x=in(reg32)x,options(nomem,nostack));
    result
}

#[inline(always)]
unsafe fn all_min(x: u32) -> u32 {
    let result: u32;
    asm!("redux.sync.min.u32 {r}, {x}, 0xffffffff;",
        r=out(reg32)result,x=in(reg32)x,options(nomem,nostack));
    result
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn residual_path7(
    base: *const u16,
    ids: *const i64,
    adjustment: *const u16,
    scores: *mut f32,
    tokens: *mut i64,
) {
    let lane = _thread_idx_x();
    let mut prior = 0u32;
    for row in 0..7u32 {
        let mut key = 0;
        let mut tie = u32::MAX;
        for stripe in 0..4u32 {
            let rank = 32 * stripe + lane;
            let i = 128 * row + rank;
            let mut x = bf(ld(base, i));
            if rank < 16 {
                // A winner outside the previous top 16 has no correction.
                // Clamp the load even for a predicated inactive lane.
                let off = 256 * row + (prior & 15) * 16 + (lane & 15);
                let d = if prior < 16 {
                    bf(ld(adjustment, off))
                } else {
                    0.0
                };
                asm!("add.rn.f32 {r},{r},{d};",r=inout(reg32)x,d=in(reg32)d,
                     options(nomem,nostack,pure));
            }
            *scores.add(i as usize) = x;
            let next = priority(x);
            let order = (ld(ids, i) as u32) << 7 | rank;
            if (next > key) | ((next == key) & (order < tie)) {
                key = next;
                tie = order;
            }
        }
        let best = all_max(key);
        let selected = all_min(if key == best { tie } else { u32::MAX });
        if lane == 0 {
            *tokens.add(row as usize) = (selected >> 7) as i64;
        }
        prior = selected & 127;
    }
}

// SAFETY: launch 9 blocks of 256 threads. The position and cursor are
// separate i64 scalars. Tokens, noise, context and query have 8 elements
// each; the byte mask covers 2048 committed and 8 temporary slots. An
// unused row may write only to a temporary slot that the attention block
// overwrites before reading. The target never consumes this draft state.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn dflux_window8(
    position: *const i64,
    cursor: *mut i64,
    tokens: *const i64,
    noise: *mut i64,
    history: *mut i64,
    query: *mut i64,
    mask: *mut u8,
) {
    let i = _block_idx_x() * 256 + _thread_idx_x();
    let end = (*position).clamp(1, 2048) as u32;
    if i < 2056 {
        *mask.add(i as usize) = ((i < end) | (i >= 2048)) as u8;
    }
    if i < 32 {
        // Only lane 0 of block 0 reads and writes the cursor. All lanes
        // of that warp participate in the broadcast, even inactive rows.
        let mut live = 0u32;
        if i == 0 {
            let last = (*cursor).clamp(0, 2048) as u32;
            live = end.saturating_sub(last).clamp(1, 8);
            *cursor = end as i64;
        }
        let n: u32;
        asm!("shfl.sync.idx.b32 {n}, {v}, 0, 31, 0xffffffff;",
             n=out(reg32)n, v=in(reg32)live,options(nomem,nostack));
        if i < 8 {
            let index = i as usize;
            let slot = if i < n {
                end.wrapping_sub(n) + i
            } else {
                2048 + i
            };
            *history.add(index) = slot as i64;
            *query.add(index) = (end + i) as i64;
            *noise.add(index) = if i == 0 { ld(tokens, n - 1) } else { 248319 };
        }
    }
}
