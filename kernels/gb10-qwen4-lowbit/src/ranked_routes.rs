//! Fuse the repeated scan and compaction of 32- and 64-slot verifier jobs.
//! Each warp owns a consecutive 1/32 of the routes. Within each expert,
//! order is always by original slot. Between experts, choose first slot
//! or expert ID with 32 slots. Wider jobs always use expert order.
//! All jobs write back to their original route slots.
use super::ld;
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn put(p: u32, v: u32) {
    asm!("st.shared.b32 [{p}],{v};",p=in(reg32)p,v=in(reg32)v,options(nostack));
}

#[inline(always)]
unsafe fn get(p: u32) -> u32 {
    let out;
    asm!("ld.shared.b32 {v},[{p}];",p=in(reg32)p,v=out(reg32)out,options(nostack));
    out
}

#[inline(always)]
unsafe fn preceding(mut n: u32, lane: u32) -> u32 {
    let start = n;
    for shift in 0..5 {
        let d = 1u32 << shift;
        let prev: u32;
        asm!("shfl.sync.up.b32 {p},{n},{d},0,0xffffffff;",p=out(reg32)prev,n=in(reg32)n,d=in(reg32)d,options(nostack,nomem));
        if lane >= d {
            n += prev;
        }
    }
    n - start
}

#[inline(always)]
unsafe fn peers(id: u32) -> u32 {
    let m;
    asm!("match.any.sync.b32 {m},{id},0xffffffff;",m=out(reg32)m,id=in(reg32)id,options(nostack,nomem));
    m
}

#[inline(always)]
unsafe fn vote(leader: bool) -> u32 {
    let m;
    asm!("{{.reg .pred yes;setp.ne.u32 yes,{v},0;vote.sync.ballot.b32 {m},yes,0xffffffff;}}",m=out(reg32)m,v=in(reg32)leader as u32,options(nostack,nomem));
    m
}

#[inline(always)]
unsafe fn build<const S: usize, const BY_EXPERT: bool, const WIDTH: u32>(
    labels: *const u64,
    out: *mut i32,
) {
    const {
        assert!(WIDTH == 32 || (BY_EXPERT && WIDTH == 64));
    }
    let t = _thread_idx_x();
    let l = t % 32;
    let w = t / 32;
    let n = 1024 * S as u32;
    let limit = 256 + (n - 256) / WIDTH;
    let bits = if WIDTH == 64 { 6 } else { 5 };
    // If there are d <= 256 nonempty experts and n slots, the first
    // job of each expert needs one slot and extra jobs each need WIDTH.
    // Thus jobs <= d + floor((n-d)/WIDTH) <= limit <= 504.
    let lower = (1u32 << l) - 1;
    let first = w * 32 * S as u32 + l;
    let sm: u32;
    // 256 expert rows of 32 counts and one job offset, padded to
    // avoid a shared-memory bank conflict when adjacent labels differ.
    // 32 scan totals, then one stable destination per possible job.
    asm!("{{.shared .align 128 .b8 bins[35968];mov.u32 {p},bins;}}",p=out(reg32)sm,options(nostack));
    let scan = sm + 256 * 132;
    let order = scan + 128;
    let mut i = t;
    while i < limit * (WIDTH + 1) {
        *out.add(i as usize) = -1;
        i += 1024;
    }
    for a in 0..8 {
        put(sm + 132 * (t / 32 + 32 * a) + 4 * l, 0);
    }
    asm!("bar.sync 0;", options(nostack));
    // Consecutive slices of 32*S slots per warp. The lane with
    // smallest index in a peer group advances the warp's private bin.
    // Each rank fits in 8 bits, including a warp of 256 identical IDs.
    // The sentinel ID 256 is never emitted or counted.
    let mut slots = [0u32; S];
    for j in 0..S {
        let raw = ld(labels, first + j as u32 * 32);
        let e = raw.min(256) as u32;
        let votes = peers(e);
        let p = sm + 132 * (e & 255) + 4 * w;
        let base = get(p);
        let index = base + (votes & lower).count_ones();
        asm!("bfi.b32 {s},{e},{r},8,9;",s=out(reg32)slots[j],e=in(reg32)e,r=in(reg32)index,options(nostack));
        asm!("bar.warp.sync 0xffffffff;", options(nostack));
        if e < 256 && votes & lower == 0 {
            put(p, base + votes.count_ones());
        }
        asm!("bar.warp.sync 0xffffffff;", options(nostack));
    }
    asm!("bar.sync 0;", options(nostack));
    // One warp scans all 32 counts for each expert. The last column
    // receives the number of jobs before the expert-major prefix scan.
    for a in 0..8 {
        let row = sm + 132 * (w + 32 * a);
        let p = row + 4 * l;
        let v = get(p);
        let before = preceding(v, l);
        put(p, before);
        if l == 31 {
            put(row + 128, (before + v).div_ceil(WIDTH));
        }
    }
    asm!("bar.sync 0;", options(nostack));
    if t < 256 {
        let p = sm + 132 * t + 128;
        let v = get(p);
        let before = preceding(v, l);
        put(p, before);
        if l == 31 {
            put(scan + 4 * w, before + v);
        }
    }
    asm!("bar.sync 0;", options(nostack));
    // Prefix job counts by expert to make a temporary job index
    // independent of execution order. This is not the output order.
    let prior = preceding(if l < 8 { get(scan + 4 * l) } else { 0 }, l);
    let mut keys = [0u32; S];
    let mut leaders = 0;
    for j in 0..S {
        let id = slots[j] >> 8;
        let p = sm + 132 * (id & 255);
        let off: u32;
        asm!("shfl.sync.idx.b32 {p},{b},{l},31,0xffffffff;",p=out(reg32)off,b=in(reg32)prior,l=in(reg32)(id&255)/32,options(nostack,nomem));
        let rank = slots[j] % 256 + get(p + 4 * w);
        // [group:9][expert:9][in-job:5 or 6], with no rank truncation before division.
        let group = off + get(p + 128) + rank / WIDTH;
        let low = (id << bits) | (rank % WIDTH);
        if WIDTH == 64 {
            asm!("bfi.b32 {key},{g},{b},15,9;",key=out(reg32)keys[j],g=in(reg32)group,b=in(reg32)low,options(nostack));
        } else {
            asm!("bfi.b32 {key},{g},{b},14,9;",key=out(reg32)keys[j],g=in(reg32)group,b=in(reg32)low,options(nostack));
        }
        if !BY_EXPERT {
            leaders += vote(id < 256 && rank % 32 == 0).count_ones();
        }
    }
    // Exclusive scan of original slot leaders. Remap each temporary
    // index to the exact destination from a stable 32-way compaction.
    // When equal experts share adjacent jobs the precomputed group
    // already is the final row, with no leader scan or remapping.
    if !BY_EXPERT {
        asm!("bar.sync 0;", options(nostack));
        if l == 0 {
            put(scan + 4 * w, leaders);
        }
        asm!("bar.sync 0;", options(nostack));
        let start = preceding(get(scan + 4 * l), l);
        let mut count: u32;
        asm!("shfl.sync.idx.b32 {p},{b},{w},31,0xffffffff;",p=out(reg32)count,b=in(reg32)start,w=in(reg32)w,options(nostack,nomem));
        for j in 0..S {
            // Low five bits are the in-job index. Bit 13 masks invalid IDs.
            let votes = vote(keys[j] & ((1 << 13) | 31) == 0);
            if votes & (1 << l) != 0 {
                put(
                    order + 4 * (keys[j] >> 14),
                    count + (votes & lower).count_ones(),
                );
            }
            count += votes.count_ones();
        }
        asm!("bar.sync 0;", options(nostack));
    }
    for j in 0..S {
        let key = keys[j];
        if key & (256 << bits) == 0 {
            let row = if BY_EXPERT {
                key >> (9 + bits)
            } else {
                get(order + 4 * (key >> 14))
            };
            let addr = out.add(((WIDTH + 1) * row) as usize);
            if key % WIDTH == 0 {
                *addr = ((key >> bits) & 255) as i32;
            }
            *addr.add((1 + key % WIDTH) as usize) = (first + 32 * j as u32) as i32;
        }
    }
}
macro_rules! entry {
    ($name:ident,$s:literal,$by:literal,$width:literal) => {
        /// # Safety
        /// 1024 threads. The first block reads n=1024*S labels and writes
        /// the compact (256+(n-256)/WIDTH,WIDTH+1) i32 table with WIDTH
        /// 32 for rank/expert and 64 for broad. The optional n/8 further
        /// blocks transpose n/8 activations with 1024 u32 words per row.
        /// Active inputs and outputs must be disjoint aligned allocations.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            labels: *const u64,
            out: *mut i32,
            x: *const u32,
            packed: *mut u32,
        ) {
            if _block_dim_x() != 1024 {
                return;
            }
            let block = _block_idx_x();
            if block == 0 {
                build::<$s, $by, $width>(labels, out);
            } else if block <= 128 * $s {
                let t = _thread_idx_x();
                let p = (block - 1) * 1024 + t;
                let q = (p & !15) | ((t & 3) << 2) | ((t & 12) >> 2);
                *packed.add(q as usize) = ld(x, p);
            }
        }
    };
}
entry!(rank_jobs_256, 2, false, 32);
entry!(rank_jobs_512, 4, false, 32);
entry!(rank_jobs_1024, 8, false, 32);
entry!(expert_jobs_256, 2, true, 32);
entry!(expert_jobs_512, 4, true, 32);
entry!(expert_jobs_1024, 8, true, 32);
entry!(broad_jobs_256, 2, true, 64);
entry!(broad_jobs_512, 4, true, 64);
entry!(broad_jobs_1024, 8, true, 64);

#[path = "prompt_routes.rs"]
mod prompt_routes;
