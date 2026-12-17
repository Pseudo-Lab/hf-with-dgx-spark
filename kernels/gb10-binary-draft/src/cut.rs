//! Exact index-only selection for one row of BF16 MTP proposal scores.
//!
//! The host supplies a multiple of 32 between 128 and 262,144. Return K
//! entries in the input order used by the pinned ATen topk(sorted=False):
//! all strictly larger keys first, then the earliest ties to reach K.
//! Two radix passes determine the cut without materializing a score copy.
use core::arch::{asm, nvptx::*};

const K: u32 = 128;
#[inline(always)]
unsafe fn prefix(v: u32, forward: bool) -> u32 {
    let mut acc = v;
    let lane = _thread_idx_x() % 32;
    for d in [1u32, 2, 4, 8, 16] {
        let val: u32;
        if forward {
            asm!("shfl.sync.up.b32 {v},{x},{d},0,0xffffffff;",v=out(reg32)val,x=in(reg32)acc,d=in(reg32)d,options(nostack));
            if lane >= d {
                acc += val;
            }
        } else {
            asm!("shfl.sync.down.b32 {v},{x},{d},31,0xffffffff;",v=out(reg32)val,x=in(reg32)acc,d=in(reg32)d,options(nostack));
            if lane + d <= 31 {
                acc += val;
            }
        }
    }
    acc
}
#[inline(always)]
unsafe fn four32(p: *const u32, i: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!("ld.global.v4.b32 {{{a},{b},{c},{d}}},[{p}];",
        a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,p=in(reg64)p.add(i as usize),options(nostack,readonly));
    [a, b, c, d]
}

#[inline(always)]
unsafe fn sum(x: u32) -> u32 {
    let y: u32;
    asm!("redux.sync.add.u32 {y},{x},0xffffffff;",y=out(reg32)y,x=in(reg32)x,options(nostack));
    y
}
#[inline(always)]
unsafe fn ballot(v: bool) -> u32 {
    let y: u32;
    asm!("{{.reg .pred p; setp.ne.u32 p,{x},0; vote.sync.ballot.b32 {y},p,0xffffffff;}}",y=out(reg32)y,x=in(reg32)v as u32,options(nostack));
    y
}
#[inline(always)]
unsafe fn barrier() {
    asm!("bar.sync 0;", options(nostack));
}
#[inline(always)]
fn code(x: u16) -> u32 {
    if x & 0x7fff > 0x7f80 {
        0xffff
    } else {
        (x as u32) ^ if x & 0x8000 != 0 { 0xffff } else { 0x8000 }
    }
}
#[inline(always)]
unsafe fn sload(p: u32, i: u32) -> u32 {
    let v: u32;
    asm!("ld.shared.u32 {v},[{p}];",v=out(reg32)v,p=in(reg32)p+4*i,options(nostack));
    v
}
#[inline(always)]
unsafe fn store(p: u32, i: u32, x: u32) {
    asm!("st.shared.u32 [{p}],{v};",v=in(reg32)x,p=in(reg32)p+4*i,options(nostack));
}
#[inline(always)]
unsafe fn add(p: u32, i: u32, v: u32) {
    asm!("red.shared.add.u32 [{p}],{v};",p=in(reg32)p+4*i,v=in(reg32)v,options(nostack));
}
#[inline(always)]
unsafe fn increment(p: *mut u32, i: u32, v: u32) {
    asm!("red.global.add.u32 [{p}],{v};",p=in(reg64)p.add(i as usize),v=in(reg32)v,options(nostack));
}

#[inline(always)]

unsafe fn histogram<const LOW: bool>(
    scores: *const u16,
    count: *mut u32,
    pivot: *const u32,
    rows: u32,
) {
    let lane = _thread_idx_x();
    let start = _block_idx_x() * 1024 + lane;
    let high = if LOW { *pivot } else { 0 };
    let ptr: u32;
    asm!("{{.shared .align 16 .b8 hist[1024];mov.u32 {p},hist;}}",p=out(reg32)ptr,options(nostack));
    store(ptr, lane, 0);
    barrier();
    for j in 0..4 {
        let i = start + 256 * j;
        if i < rows {
            let key = code(*scores.add(i as usize));
            if !LOW || key >> 8 == high {
                add(ptr, if LOW { key & 255 } else { key >> 8 }, 1);
            }
        }
    }
    barrier();
    let n = sload(ptr, lane);
    if n != 0 {
        increment(count, lane, n);
    }
}

// SAFETY: M BF16 inputs, four pivot words and a zeroed 256-word
// histogram. Launch ceil(M/1024) blocks of 256 threads. LOW follows
// the completed high-byte selection on the same stream.
macro_rules! hist_entry {
    ($name:ident, $low:expr) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            s: *const u16,
            count: *mut u32,
            pivot: *const u32,
            rows: u64,
        ) {
            histogram::<$low>(s, count, pivot, rows as u32)
        }
    };
}
hist_entry!(cut_high, false);
hist_entry!(cut_low, true);

#[inline(always)]
unsafe fn choose<const LOW: bool>(count: *mut u32, pivot: *mut u32) {
    let tid = _thread_idx_x();
    let ptr: u32;
    asm!("{{.shared .align 16 .b8 reduce[32];mov.u32 {p},reduce;}}",p=out(reg32)ptr,options(nostack));
    let c = *count.add(tid as usize);
    *count.add(tid as usize) = 0;
    let val = prefix(c, false);
    if tid % 32 == 0 {
        store(ptr, tid / 32, val);
    }
    barrier();
    let suffix = sum(if tid % 32 > tid / 32 && tid % 32 < 8 {
        sload(ptr, tid % 32)
    } else {
        0
    });
    let k = if LOW { *pivot.add(1) } else { K };
    let above = val + suffix - c;
    if above < k && above + c >= k {
        if LOW {
            *pivot.add(2) = (*pivot << 8) + tid;
            *pivot.add(3) = K - (k - above);
        } else {
            *pivot = tid;
            *pivot.add(1) = k - above;
        }
    }
}

// SAFETY: One block of 256 threads after the matching histogram. The
// selected high byte and remaining rank are followed by the full cut
// and number strictly above it. Clear the histogram for the next pass.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn pick_high(c: *mut u32, p: *mut u32) {
    choose::<false>(c, p)
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn pick_low(c: *mut u32, p: *mut u32) {
    choose::<true>(c, p)
}

// SAFETY: ceil(M/256) blocks of 256. Each writes 16 words, including
// empty ballots for the last padded warps. See histogram for pointers.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cut_masks(
    scores: *const u16,
    pivot: *const u32,
    words: *mut u32,
    rows: u64,
) {
    let tid = _thread_idx_x() + _block_idx_x() * 256;
    let valid = tid < rows as u32;
    let v = if valid {
        code(*scores.add(tid as usize))
    } else {
        0
    };
    let threshold = *pivot.add(2);
    let gt = ballot(valid && v > threshold);
    let eq = ballot(valid && v == threshold);
    if tid % 32 == 0 {
        *words.add((2 * (tid / 32)) as usize) = gt;
        *words.add((2 * (tid / 32) + 1) as usize) = eq;
    }
}

#[inline(always)]
unsafe fn output(bits: u32, mut pos: u32, base: u32, ids: *mut i64) {
    let mut m = bits;
    while m != 0 && pos < K {
        *ids.add(pos as usize) = (base + m.trailing_zeros()) as i64;
        m &= m - 1;
        pos += 1;
    }
}

// SAFETY: One block, ceil(M/256) threads rounded up to a full warp.
// Read only the 16 mask words per valid tile. There are <128 strict
// winners and at most 2^18 equal keys. A packed prefix sum in one u32
// can count both without either field overflowing. The two disjoint
// ranges together cover exactly 128 writable i64 output elements.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn cut_emit(
    words: *const u32,
    pivot: *const u32,
    ids: *mut i64,
    rows: u64,
) {
    let i = _thread_idx_x();
    let greater = *pivot.add(3);
    let ptr: u32;
    asm!("{{.shared .align 16 .b8 counts[128];mov.u32 {p},counts;}}",p=out(reg32)ptr,options(nostack));
    let mut total = 0;
    let mut groups = [[0u32; 4]; 4];
    macro_rules! capture {
        ($j:expr) => {{
            let f = four32(words, 4 * (i * 4 + $j));
            groups[$j as usize] = f;
            total += ((f[0].count_ones() + f[2].count_ones()) << 24)
                + f[1].count_ones()
                + f[3].count_ones();
        }};
    }
    if i * 256 < (rows as u32) {
        capture!(0u32);
        capture!(1u32);
        capture!(2u32);
        capture!(3u32);
    }
    let local = prefix(total, true);
    if i % 32 == 31 {
        store(ptr, i / 32, local);
    }
    barrier();
    let other = sum(if i % 32 < i / 32 {
        sload(ptr, i % 32)
    } else {
        0
    });
    let before = local + other - total;
    let mut a = before >> 24;
    let mut b = greater + (before & 0xffffff);
    if total == 0 || (total >> 24 == 0 && b >= K) {
        return;
    }
    macro_rules! issue {
        ($j:expr,$h:expr) => {{
            let f = groups[$j];
            let base = 256 * i + 64 * ($j as u32) + 16 * ($h as u32);
            output(f[$h], a, base, ids);
            output(f[$h + 1], b, base, ids);
            a += f[$h].count_ones();
            b += f[$h + 1].count_ones();
        }};
    }
    issue!(0, 0);
    issue!(0, 2);
    issue!(1, 0);
    issue!(1, 2);
    issue!(2, 0);
    issue!(2, 2);
    issue!(3, 0);
    output(groups[3][2], a, 256 * i + 224, ids);
    output(groups[3][3], b, 256 * i + 224, ids);
}
