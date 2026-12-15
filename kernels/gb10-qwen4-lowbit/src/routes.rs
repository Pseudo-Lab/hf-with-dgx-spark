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
