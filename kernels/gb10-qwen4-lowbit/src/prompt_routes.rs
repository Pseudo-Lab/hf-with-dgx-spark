//! Group the eight routes of each fresh prompt token in one block.
//! Preserve the grouped prefill GEMV, short, medium and long arithmetic.
//! Within each expert use increasing original slot order, and invert
//! the permutation during the same scatter. No atomics or host counts.
use super::{get, peers, preceding, put, vote};
use core::arch::{asm, nvptx::*};

const STRIDE: u32 = 768;

#[inline(always)]
unsafe fn largest(n: u32) -> u32 {
    let v;
    asm!("redux.sync.max.u32 {v},{x},0xffffffff;",v=out(reg32)v,x=in(reg32)n,options(nostack,nomem));
    v
}

#[inline(always)]
unsafe fn counts(n: u32) -> [u32; 7] {
    [
        n,
        (n == 1) as u32,
        (2..=16).contains(&n) as u32,
        if (17..=80).contains(&n) {
            n.div_ceil(32)
        } else {
            0
        },
        (17..=32).contains(&n) as u32,
        if n > 80 { n.div_ceil(64) } else { 0 },
        if n > 32 { n.div_ceil(64) } else { 0 },
    ]
}

#[inline(always)]
unsafe fn plan<const WARPS: u32, const S: usize>(
    labels: *const u64,
    order: *mut u64,
    inverse: *mut u32,
    offsets: *mut u32,
    jobs: *mut u32,
    sizes: *mut u32,
    length: u64,
) {
    const {
        assert!(WARPS >= 8 && WARPS <= 32 && S <= 16 && WARPS * 32 * S as u32 <= 16384);
    }
    if length == 0 || length > (WARPS * 32 * S as u32) as u64 {
        return;
    }
    let n = length as u32;
    let t = _thread_idx_x();
    let lane = t % 32;
    let warp = t / 32;
    let threads = 32 * WARPS;
    let first = warp * 32 * S as u32 + lane;
    let lower = (1u32 << lane) - 1;
    let pitch = 4 * (WARPS + 1);
    let sm: u32;
    asm!("{{.shared .align 128 .b8 histogram[41472]; mov.u32 {p},histogram;}}",p=out(reg32)sm,options(nostack));
    let sums = sm + 256 * pitch;
    let errors = sums + 7 * 32;
    let peaks = errors + 4 * WARPS;
    let partial = sm + 34304;
    // Initialize the padding for device-only dispatch. No job has bit 31 set.
    let mut i = t;
    while i < 6 * STRIDE {
        *jobs.add(i as usize) = u32::MAX;
        i += threads;
    }
    for chunk in 0..8 {
        put(
            sm + (t % 256) * pitch + (t / 256 + chunk * (WARPS / 8)) * 4,
            0,
        );
    }
    asm!("bar.sync 0;", options(nostack));
    let mut malformed = false;
    let mut packed = [0u32; S];
    // A warp handles S contiguous slices of 32. Every valid slot has a
    // unique stable rank within the warp. Rank 511 fits in nine bits.
    for j in 0..S {
        let slot = first + j as u32 * 32;
        let expert = if slot < n {
            let raw = *labels.add(slot as usize);
            malformed |= raw >= 256;
            (raw & 255) as u32
        } else {
            256
        };
        let votes = peers(expert);
        let p = sm + (expert & 255) * pitch + 4 * warp;
        let start = get(p);
        let rank = start + (votes & lower).count_ones();
        packed[j] = (expert << 9) | rank;
        asm!("bar.warp.sync 0xffffffff;", options(nostack));
        if expert < 256 && votes & lower == 0 {
            put(p, start + votes.count_ones());
        }
        asm!("bar.warp.sync 0xffffffff;", options(nostack));
    }
    let bad = vote(malformed);
    if lane == 0 {
        put(errors + warp * 4, bad);
    }
    asm!("bar.sync 0;", options(nostack));

    // One thread per expert writes an exclusive warp prefix. The seven
    // scans count routed slots and the six prefill job lists independently.

    if t < 256 {
        let row = sm + t * pitch;
        let mut count = 0;
        for w in 0..WARPS {
            let p = row + 4 * w;
            let v = get(p);
            put(p, count);
            count += v;
        }
        let top = largest(count);
        if lane == 0 {
            put(peaks + 4 * warp, top);
        }
        let lengths = counts(count);
        for f in 0..7 {
            let local = preceding(lengths[f], lane);
            put(
                partial + 1024 * f as u32 + 4 * t,
                (local << 16) | lengths[f],
            );
            if lane == 31 {
                put(sums + 32 * f as u32 + warp * 4, local + lengths[f]);
            }
        }
    }
    asm!("bar.sync 0;", options(nostack));
    if t < 32 {
        let top = largest(if lane < 8 { get(peaks + 4 * lane) } else { 0 });
        let failed = vote(lane < WARPS && get(errors + 4 * lane) != 0);
        if lane == 0 {
            // Even a rejected label has a safe, fully defined place in the
            // temporary permutation. The caller rejects before cache commit.
            *sizes.add(6) = if failed == 0 && top <= n / 8 {
                n
            } else {
                u32::MAX
            };
            *sizes.add(7) = top;
        }
    }
    if t < 256 {
        for f in 0..7 {
            let before = preceding(
                if lane < 8 {
                    get(sums + 32 * f as u32 + lane * 4)
                } else {
                    0
                },
                lane,
            );
            let prefix: u32;
            asm!("shfl.sync.idx.b32 {p},{a},{w},31,0xffffffff;",p=out(reg32)prefix,a=in(reg32)before,w=in(reg32)warp,options(nostack,nomem));
            let info = get(partial + 1024 * f as u32 + 4 * t);
            let start = prefix + (info >> 16);
            let size = info & 65535;
            if f == 0 {
                put(sm + t * pitch + 4 * WARPS, start);
                *offsets.add(t as usize) = start + size;
            } else {
                // At most 256 single/short jobs, 3*256 medium jobs,
                // and 16384/32 long jobs. Long tile IDs fit in 8 bits.
                for j in 0..size {
                    let ix = (f as u32 - 1) * STRIDE + start + j;
                    *jobs.add(ix as usize) = t + (j << 8);
                }
                if t == 255 {
                    *sizes.add(f - 1) = start + size;
                }
            }
        }
    }
    asm!("bar.sync 0;", options(nostack));
    for j in 0..S {
        let slot = first + 32 * j as u32;
        if slot < n {
            let v = packed[j];
            let row = sm + (v >> 9) * pitch;
            let rank = get(row + 4 * WARPS) + get(row + 4 * warp) + (v & 511);
            *order.add(rank as usize) = slot as u64;
            *inverse.add(slot as usize) = rank;
        }
    }
}

macro_rules! entry {
    ($name:ident,$warps:literal,$s:literal) => {
        /// # Safety
        /// One block with 32*WARPS threads and length 8..32*WARPS*S
        /// divisible by eight. Aligned nonoverlapping buffers on one device:
        /// length INT64 inputs and order entries, length INT32 inverse,
        /// 256 INT32 offsets, 6x768 INT32 jobs, eight INT32 sizes.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            labels: *const u64,
            order: *mut u64,
            inverse: *mut u32,
            offsets: *mut u32,
            jobs: *mut u32,
            sizes: *mut u32,
            length: u64,
        ) {
            plan::<$warps, $s>(labels, order, inverse, offsets, jobs, sizes, length)
        }
    };
}

entry!(prompt_routes_128, 8, 4);
entry!(prompt_routes_512, 16, 8);
entry!(prompt_routes_1024, 16, 16);
entry!(prompt_routes_2048, 32, 16);
