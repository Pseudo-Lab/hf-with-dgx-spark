//! One warp for each routed token/expert pair. Pack at most eight slots
//! into each tensor-core job. The next writer for a popular expert is its
//! ninth occurrence. Jobs for every other slot are inactive.
use super::ld;
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn ballot(b: bool) -> u32 {
    let votes: u32;
    asm!("{{ .reg .pred p; setp.ne.u32 p, {x}, 0; vote.sync.ballot.b32 {v}, p, 0xffffffff; }}",
        x=in(reg32)b as u32,v=out(reg32)votes,options(nomem,nostack));
    votes
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn gather_jobs(labels: *const u64, out: *mut i32) {
    let slot = _block_idx_x();
    let n = _grid_dim_x();
    let lane = _thread_idx_x();
    let e = ld(labels, slot);
    let mut before = 0;
    let mut total = 0;
    let mut ranks = [0u32; 4];
    let mut selected = [false; 4];
    for stripe in 0..4 {
        let pos = stripe as u32 * 32 + lane;
        let yes = pos < n && ld(labels, pos) == e;
        let votes = ballot(yes);
        let smaller = slot.saturating_sub(stripe as u32 * 32).min(32);
        let mask = if smaller == 32 {
            u32::MAX
        } else {
            (1u32 << smaller) - 1
        };
        before += (votes & mask).count_ones();
        ranks[stripe] = total + (votes & ((1u32 << lane) - 1)).count_ones();
        selected[stripe] = yes;
        total += votes.count_ones();
    }
    let base = (slot * 9) as usize;
    let leader = before % 8 == 0;
    if lane == 0 {
        *out.add(base) = if leader { e as i32 } else { -1 };
    }
    if lane < 8 && (!leader || before + lane >= total) {
        *out.add(base + 1 + lane as usize) = -1;
    }
    if leader {
        for stripe in 0..4 {
            let r = ranks[stripe];
            if selected[stripe] && r >= before && r < before + 8 {
                *out.add(base + 1 + (r - before) as usize) = (stripe as u32 * 32 + lane) as i32;
            }
        }
    }
}

/// Combine up to 64 requests without changing their route order. Use one
/// full warp for each pair (request, top-8 slot). Earlier stripes only
/// contribute to the occurrence count. A leader then scans until its
/// eight slots are full. This avoids a per-thread array of 16 ranks and
/// leaves the 2..16 request kernel, including its launch bounds, untouched.
///
/// # Safety
/// Launch exactly one 32-lane warp per input slot, 136..512 blocks.
/// Read one contiguous u64 per block and write nine disjoint i32 words
/// per block. Input and output storage may not alias.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gather_many(labels: *const u64, out: *mut i32) {
    let slot = _block_idx_x();
    let n = _grid_dim_x();
    let lane = _thread_idx_x();
    let expert = ld(labels, slot);
    let dest = out.add((slot * 9) as usize);
    let mut before = 0;
    let mut pos = lane;
    let start = slot & !31;
    while pos < start {
        before += ballot(ld(labels, pos) == expert).count_ones();
        pos += 32;
    }
    // The loop count and decision to stop are shared by all lanes.
    // Mask the last partial stripe even when a slot is active.
    let mut votes = ballot(pos < n && ld(labels, pos) == expert);
    let lower = (1u32 << (slot % 32)) - 1;
    before += (votes & lower).count_ones();
    votes &= !lower;
    let leader = before % 8 == 0;
    if lane == 0 {
        *dest = if leader { expert as i32 } else { -1 };
    }
    let mut used = 0;
    if leader {
        loop {
            let bit = 1u32 << lane;
            let rank = used + (votes & (bit - 1)).count_ones();
            if rank < 8 && votes & bit != 0 {
                *dest.add((1 + rank) as usize) = pos as i32;
            }
            used += votes.count_ones();
            pos += 32;
            if used >= 8 || pos / 32 * 32 >= n {
                break;
            }
            votes = ballot(pos < n && ld(labels, pos) == expert);
        }
    }
    if lane < 8 && lane >= used {
        *dest.add((1 + lane) as usize) = -1;
    }
}
