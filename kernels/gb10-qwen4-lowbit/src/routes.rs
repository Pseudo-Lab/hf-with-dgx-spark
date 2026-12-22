//! One warp for each routed token/expert pair. Group eight
//! or 32 slots per job. An expert's first occurrence in each such group
//! writes the job. Jobs for other occurrences are inactive.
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
    gather(labels, out)
}

// SAFETY: Exactly 8*n blocks with 32 threads. In addition to the same
// route table as gather_jobs, each request has 1024 BF16 pairs in separate
// contiguous input and output buffers. A warp transposes eight 4x4 tiles.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gather_vectors(
    labels: *const u64,
    out: *mut i32,
    x: *const u32,
    packed: *mut u32,
) {
    transpose(x, packed);
    gather(labels, out)
}

#[inline(always)]
unsafe fn transpose(x: *const u32, packed: *mut u32) {
    let start = _block_idx_x() * 128;
    let t = _thread_idx_x();
    let permuted = (t & 16) | ((t & 3) << 2) | ((t >> 2) & 3);
    for stripe in 0..4 {
        let off = start + stripe * 32;
        *packed.add((off + permuted) as usize) = ld(x, off + t);
    }
}

#[inline(always)]
unsafe fn gather(labels: *const u64, out: *mut i32) {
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

/// Combine up to 128 requests without changing their route order. Use one
/// full warp for each pair (request, top-8 slot). Earlier stripes only
/// contribute to the occurrence count. A leader then scans until its
/// eight slots are full. This avoids a per-thread array of 32 ranks and
/// leaves the 2..16 request kernel, including its launch bounds, untouched.
///
/// # Safety
/// Launch exactly one 32-lane warp per input slot, 136..1024 blocks.
/// Read one contiguous u64 per block and write nine disjoint i32 words
/// per block. Input and output storage may not alias.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gather_many(labels: *const u64, out: *mut i32) {
    schedule::<false, 8>(labels, out, u64::MAX);
}

/// Keep only requests whose bit is set. This is a separate entry point
/// so unmasked batches keep their existing loop and memory accesses.
/// The mask is identical for all warps in a layer and all 40 layers.
///
/// # Safety
/// As in gather_many, limited to 136..512 blocks. The additional eight bytes hold a
/// single immutable mask. Bit 63 represents the last request of width 64.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gather_live(
    labels: *const u64,
    out: *mut i32,
    active: *const u64,
) {
    schedule::<true, 8>(labels, out, ld(active, 0));
}

/// Schedule up to 32 positions per expert job, one warp per label.
///
/// # Safety
/// Same input as gather_many, extended to 2048 to 8192 labels for the
/// unmasked linked verifier. Allocate exactly 33 writable i32 words per
/// label and keep them disjoint from the label tensor.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gather_tiles(labels: *const u64, out: *mut i32) {
    schedule::<false, 32>(labels, out, u64::MAX);
}

/// # Safety
/// As in gather_tiles, limited to 136..512 labels. The read-only u64
/// mask is valid for the entire launch, with one bit per request.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gather_tiles_live(
    labels: *const u64,
    out: *mut i32,
    active: *const u64,
) {
    schedule::<true, 32>(labels, out, ld(active, 0));
}

/// # Safety
/// As for gather_tiles plus two disjoint 1024-word buffers per request,
/// as for gather_vectors. Each of the 8*n warps transposes one stripe.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gather_tile_vectors(
    labels: *const u64,
    out: *mut i32,
    x: *const u32,
    packed: *mut u32,
) {
    transpose(x, packed);
    schedule::<false, 32>(labels, out, u64::MAX);
}

/// # Safety
/// As for gather_tile_vectors with at most 64 requests and a valid
/// 64-bit mask. Always transpose row zero for reads by unused lanes.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn gather_tile_vectors_live(
    labels: *const u64,
    out: *mut i32,
    x: *const u32,
    packed: *mut u32,
    active: *const u64,
) {
    transpose(x, packed);
    schedule::<true, 32>(labels, out, ld(active, 0));
}

#[inline(always)]
fn enabled<const MASK: bool>(mask: u64, slot: u32) -> bool {
    // The unmasked specialization can have 1024 requests. It must never
    // shift a u64 by 64 or more. Only the masked entry reads this argument.
    if MASK {
        (mask >> (slot / 8)) & 1 != 0
    } else {
        true
    }
}

#[inline(always)]
unsafe fn schedule<const MASK: bool, const WIDTH: u32>(
    labels: *const u64,
    out: *mut i32,
    mask: u64,
) {
    let slot = _block_idx_x();
    let n = _grid_dim_x();
    let lane = _thread_idx_x();
    let dest = out.add((slot * (WIDTH + 1)) as usize);
    // A whole warp owns one expert slot. This return is warp-uniform.
    if !enabled::<MASK>(mask, slot) {
        if lane < WIDTH + 1 {
            *dest.add(lane as usize) = -1;
        }
        if WIDTH == 32 && lane == 0 {
            *dest.add(32) = -1;
        }
        return;
    }
    let expert = ld(labels, slot);
    let mut before = 0;
    let mut pos = lane;
    let start = slot & !31;
    while pos < start {
        before += ballot(enabled::<MASK>(mask, pos) && ld(labels, pos) == expert).count_ones();
        pos += 32;
    }
    // The loop count and decision to stop are shared by all lanes.
    // Mask the last partial stripe even when a slot is active.
    let mut votes = ballot(pos < n && enabled::<MASK>(mask, pos) && ld(labels, pos) == expert);
    let lower = (1u32 << (slot % 32)) - 1;
    before += (votes & lower).count_ones();
    votes &= !lower;
    let leader = before % WIDTH == 0;
    if lane == 0 {
        *dest = if leader { expert as i32 } else { -1 };
    }
    let mut used = 0;
    if leader {
        loop {
            let bit = 1u32 << lane;
            let rank = used + (votes & (bit - 1)).count_ones();
            if rank < WIDTH && votes & bit != 0 {
                *dest.add((1 + rank) as usize) = pos as i32;
            }
            used += votes.count_ones();
            pos += 32;
            if used >= WIDTH || pos / 32 * 32 >= n {
                break;
            }
            votes = ballot(pos < n && enabled::<MASK>(mask, pos) && ld(labels, pos) == expert);
        }
    }
    if lane < WIDTH && lane >= used {
        *dest.add((1 + lane) as usize) = -1;
    }
}

/// Retain only the 32-slot jobs whose labels survived grouping, without
/// synchronizing the host. Keep the original order and every slot intact.
///
/// # Safety
/// One block of 1,024 threads. `src` is the output of gather_tiles[_live]
/// for n in 264..=1024, `dst` has room for (256 + (n-256)/32) * 33
/// int32s and does not overlap the source. All threads enter both barriers.
/// For e distinct experts and v live routes the first job of each expert
/// costs one route, and each additional job needs another 32. Hence
/// jobs <= e + floor((v-e)/32) <= 256 + floor((n-256)/32) <= 280.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn compact_tiles(src: *const i32, dst: *mut i32, n: u64) {
    if !(264..=1024).contains(&n) || _block_dim_x() != 1024 || _block_idx_x() != 0 {
        return;
    }
    compact::<1>(src, dst, n as u32);
}

/// Densely pack the longer unmasked expert schedules with one launch.
/// No global counters and no atomic ordering. One warp now owns either
/// two, four or eight consecutive input stripes. Preserve the source row order.
///
/// # Safety
/// As for compact_tiles, but n is 2048, 4096 or 8192. The same counting bound
/// requires 312, 376 or 504 output rows respectively, each 33 words long.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn compact_wide(src: *const i32, dst: *mut i32, n: u64) {
    if _block_dim_x() != 1024 || _block_idx_x() != 0 {
        return;
    }
    match n {
        2048 => compact::<2>(src, dst, 2048),
        4096 => compact::<4>(src, dst, 4096),
        8192 => compact::<8>(src, dst, 8192),
        _ => (),
    }
}

#[inline(always)]
unsafe fn compact<const STRIPES: usize>(src: *const i32, dst: *mut i32, n: u32) {
    let tid = _thread_idx_x();
    let lane = tid & 31;
    let warp = tid >> 5;
    let limit = 256 + (n - 256) / 32;
    let base: u32;
    // 32 warp populations, then up to 280, 312, 376 or 504 source indices.
    asm!("{{.shared .align 16 .b8 job_rank[{bytes}];mov.u32 {p},job_rank;}}",bytes=const(32+248+32*STRIPES)*4,p=out(reg32)base,options(nostack));
    let map = base + 128;
    let first = warp * 32 * STRIPES as u32 + lane;
    let mut masks = [0u32; STRIPES];
    let mut active = 0;
    for (s, bits) in masks.iter_mut().enumerate() {
        let i = first + 32 * s as u32;
        *bits = ballot(i < n && ld(src, i * 33) >= 0);
        active += bits.count_ones();
    }
    if lane == 0 {
        asm!("st.shared.b32 [{p}],{x};",p=in(reg32)base+4*warp,x=in(reg32)active,options(nostack));
    }
    if tid < limit {
        asm!("st.shared.b32 [{p}],{x};",p=in(reg32)map+4*tid,x=in(reg32)u32::MAX,options(nostack));
    }
    asm!("bar.sync 0;", options(nostack));
    // All warps scan the same 32 counts. Broadcast the prefix of the
    // preceding warp, then count the live lanes earlier in this warp.
    let mut count: u32;
    asm!("ld.shared.b32 {x},[{p}];",x=out(reg32)count,p=in(reg32)base+4*lane,options(nostack));
    for offset in [1u32, 2, 4, 8, 16] {
        let earlier: u32;
        asm!("shfl.sync.up.b32 {v},{x},{o},0,0xffffffff;",v=out(reg32)earlier,x=in(reg32)count,o=in(reg32)offset,options(nostack));
        if lane >= offset {
            count += earlier;
        }
    }
    let previous: u32;
    asm!("shfl.sync.idx.b32 {v},{x},{w},31,0xffffffff;",v=out(reg32)previous,x=in(reg32)count,w=in(reg32)warp.saturating_sub(1),options(nostack));
    let mut offset = if warp == 0 { 0 } else { previous };
    for (s, bits) in masks.into_iter().enumerate() {
        let bit = 1u32 << lane;
        let index = offset + (bits & (bit - 1)).count_ones();
        if (bits & bit) != 0 && index < limit {
            let row = first + 32 * s as u32;
            asm!("st.shared.b32 [{p}],{v};",p=in(reg32)map+4*index,v=in(reg32)row,options(nostack));
        }
        offset += bits.count_ones();
    }
    asm!("bar.sync 0;", options(nostack));
    // Adjacent lanes copy adjacent words, including the -1 padding.
    let mut word = tid;
    while word < limit * 33 {
        let row: u32;
        asm!("ld.shared.b32 {x},[{p}];",x=out(reg32)row,p=in(reg32)map+4*(word/33),options(nostack));
        let value = if row < n {
            ld(src, row * 33 + word % 33)
        } else {
            -1
        };
        *dst.add(word as usize) = value;
        word += 1024;
    }
}
