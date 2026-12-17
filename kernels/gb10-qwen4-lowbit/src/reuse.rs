//! Request-local reuse of individual routed expert rows.
//!
//! SAFETY: private calls after the scheduler verified the full Qwen4
//! route plan. Up to 32768 rows, 8 experts per row. order is a permutation
//! of the slot numbers, offsets the 256 inclusive ends, jobs contain an
//! expert and the original tile number. Each launch uses one warp per
//! token or job. No external job ordinals or cache buffers are accepted.
//! Output and input buffers are disjoint. Comparisons read all 2048 BF16
//! words and the eight dispatch descriptors. No probabilistic digest.
use super::{ld, vector};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn any(bit: bool) -> bool {
    let v: u32;
    asm!("{{.reg .pred p; setp.ne.u32 p,{x},0; vote.sync.ballot.b32 {v},p,0xffffffff;}}",
         x=in(reg32)bit as u32,v=out(reg32)v,options(nomem,nostack));
    v != 0
}
#[inline(always)]
unsafe fn increment(ptr: *mut u32) -> u32 {
    let current: u32;
    asm!("atom.global.add.u32 {out},[{ptr}],1;",out=out(reg32)current,ptr=in(reg64)ptr,options(nostack));
    current
}

// Describe both projections. The only dependencies of the addition tree
// on the token position are in experts::combine / kernels._combine.
// Each full group of eight has one tree for even output tiles and one
// for odd ones. Keep the kernel families distinct as well.
#[inline(always)]
fn mode(count: u32, pos: u32) -> u32 {
    let i = (pos >> 3) & 3;
    let first = if i == 3 { 0 } else { i };
    match count {
        1 => 1,
        2..=16 => 2,
        17..=19 => 4 + i,      // first / second
        20..=21 => 8 + i % 2,  // (a+b)+c / second
        22..=32 => 12 + first, // (a+b)+c / first
        33..=64 => 16 + i % 2, // second / sequential
        65..=80 => 20 + first, // first / sequential
        _ => 24,               // sequential / sequential
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn expert_stamps(
    ids: *const u64,
    gates: *const u16,
    order: *const u64,
    offsets: *const u32,
    stamps: *mut u64,
) {
    let lane = _thread_idx_x();
    if lane >= 8 {
        return;
    }
    let sorted = _block_idx_x() * 8 + lane;
    let slot = ld(order, sorted) as u32;
    let label = ld(ids, slot) as u32;
    let end = ld(offsets, label);
    let start = if label == 0 {
        0
    } else {
        ld(offsets, label - 1)
    };
    let count = end - start;
    let op = mode(count, sorted - start);
    *stamps.add(slot as usize) = (ld(gates, slot) as u64) << 32 | ((op << 8) | label) as u64;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn expert_equal(
    x: *const u32,
    stamps: *const u64,
    old_x: *const u32,
    old_stamps: *const u64,
    hits: *mut u8,
    counts: *mut u32,
    previous_rows: u64,
) {
    let row = _block_idx_x();
    let lane = _thread_idx_x();
    let mut hit = false;
    if (row as u64) < previous_rows {
        let slot = row * 8 + lane;
        let mut diff = if lane < 8 {
            (ld(stamps, slot) != ld(old_stamps, slot)) as u32
        } else {
            0
        };
        for i in 0..8 {
            let p = row * 1024 + i * 128 + lane * 4;
            let a = vector(x, p);
            let b = vector(old_x, p);
            for j in 0..4 {
                diff |= a[j] ^ b[j];
            }
        }
        hit = !any(diff != 0);
    }
    if lane == 0 {
        *hits.add(row as usize) = hit as u8;
        if hit {
            increment(counts.add(6));
        }
    }
}

// Preserve all sorted positions. A single miss keeps the whole original
// tile, including any hits in it. Every retained job has a separate
// output region, so its position in the new job list is immaterial.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn expert_filter(
    offsets: *const u32,
    order: *const u64,
    hits: *const u8,
    jobs: *const u32,
    kept: *mut u32,
    counts: *mut u32,
    kind: u64,
) {
    let lane = _thread_idx_x();
    let job = ld(jobs, _block_idx_x());
    let expert = job & 255;
    let width = if kind < 2 {
        16
    } else if kind < 4 {
        32
    } else {
        64
    };
    let start = if expert == 0 {
        0
    } else {
        ld(offsets, expert - 1)
    };
    let end = ld(offsets, expert);
    let tile = ((job >> 8) & 255) | ((job >> 13) & 256);
    let base = start + width * tile;
    let mut live = false;
    for p in [lane, lane + 32] {
        if p < width && base + p < end {
            let row = ld(order, base + p) as u32 / 8;
            live |= ld(hits, row) == 0;
        }
    }
    if any(live) && lane == 0 {
        let dest = increment(counts.add(kind as usize));
        *kept.add(dest as usize) = job;
    }
}
