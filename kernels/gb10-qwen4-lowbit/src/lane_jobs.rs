//! Build private groups of eight for adaptive-table prompt projection.
//!
//! One 256-thread CTA, one expert per thread. The keys and permutation
//! come from the same sort of S=8*B original int64 router entries.
//! The buffer has min(S, B+224) rows of nine i32s. For D distinct
//! experts in [0,256), at most D + floor((S-D)/8) groups can be live.
//! D <= min(256,S), including when every token repeats the same expert.
//!
//! Three barriers publish starts, warp sums, then offsets and empty
//! rows before the scatter. Each original route occurs once. The projection uses its own E <= 256 as a second bound.

use super::ld;
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn put(base: u32, slot: u32, value: u32) {
    asm!("st.shared.u32 [{p}],{x};",
        p=in(reg32)base+4*slot,x=in(reg32)value,options(nostack));
}

#[inline(always)]
unsafe fn get(base: u32, slot: u32) -> u32 {
    let x: u32;
    asm!("ld.shared.u32 {x},[{p}];",
        p=in(reg32)base+4*slot,x=out(reg32)x,options(nostack));
    x
}

#[inline(always)]
unsafe fn lower(keys: *const i64, n: u32, id: u32) -> u32 {
    let (mut a, mut b) = (0, n);
    while a < b {
        let mid = (a + b) / 2;
        if ld(keys, mid) < id as i64 {
            a = mid + 1;
        } else {
            b = mid;
        }
    }
    a
}

/// # Safety
/// Launch once with 256 threads. keys[0..n] is sorted and order[0..n]
/// is its permutation. n=8..16384 in multiples of 8. All buffers are
/// disjoint and aligned. No host-supplied route map is consumed.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn lane_jobs(
    keys: *const i64,
    order: *const i64,
    jobs: *mut i32,
    size: u64,
) {
    let n = size as u32;
    let id = _thread_idx_x();
    let lane = id & 31;
    let warp = id >> 5;
    let start: u32;
    asm!("{{ .shared .align 4 .b8 lanes[2084]; mov.u32 {base},lanes; }}",
          base=out(reg32)start,options(nostack));
    let sums = start + 257 * 4;
    let offsets = sums + 8 * 4;
    let first = lower(keys, n, id);
    put(start, id, first);
    if id == 255 {
        put(start, 256, lower(keys, n, 256));
    }
    asm!("bar.sync 0;", options(nostack));
    let count = (get(start, id + 1) - first + 7) >> 3;
    let mut sum = count;
    macro_rules! plus {
        ($step:literal) => {{
            let earlier:u32;
            asm!("shfl.sync.up.b32 {a},{x},{step},0,0xffffffff;",
               a=out(reg32)earlier,x=in(reg32)sum,step=const $step,options(nomem,nostack));
            if lane >= $step { sum += earlier; }
        }};
    }
    plus!(1);
    plus!(2);
    plus!(4);
    plus!(8);
    plus!(16);
    if lane == 31 {
        put(sums, warp, sum);
    }
    asm!("bar.sync 0;", options(nostack));
    let mut offset = sum - count;
    for w in 0..warp {
        offset += get(sums, w);
    }
    put(offsets, id, offset);
    let rows = n.min(n / 8 + 224);
    let mut j = id;
    while j < rows * 9 {
        *jobs.add(j as usize) = -1;
        j += 256;
    }
    asm!("bar.sync 0;", options(nostack));
    j = id;
    while j < n {
        let label = ld(keys, j);
        if (0..256).contains(&label) {
            let e = label as u32;
            let r = j - get(start, e);
            let group = get(offsets, e) + r / 8;
            if r & 7 == 0 {
                *jobs.add((group * 9) as usize) = e as i32;
            }
            *jobs.add((group * 9 + 1 + r % 8) as usize) = ld(order, j) as i32;
        }
        j += 256;
    }
}
