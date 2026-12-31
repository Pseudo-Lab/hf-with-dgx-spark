//! Exhaust all 16 initial states for a 32-symbol, tail-biting expert code.
//!
//! SAFETY: One block of 256 threads per 32 adjacent elements in path
//! order. x is BF16. column and importance are equally long FP32 arrays.
//! Each FP32 scale covers four paths. The table has 16 << B FP32 entries.
//! Output is a fresh, eight-byte aligned 32-byte record per path.
//! This is an offline encoder. It adds no fields to the packed weights.
use super::{ld, pack};
use core::arch::{asm, nvptx::*};

#[inline(always)]
pub(super) unsafe fn shuffle(word: u32, lane: u32) -> u32 {
    let result: u32;
    asm!("shfl.sync.idx.b32 {r}, {x}, {i}, 31, 0xffffffff;",
         r=out(reg32) result, x=in(reg32) word, i=in(reg32) lane, options(nostack));
    result
}

#[inline(always)]
unsafe fn barrier() {
    asm!("bar.sync 0;", options(nostack));
}

#[inline(always)]
pub(super) unsafe fn put(addr: u32, index: u32, x: f32) {
    asm!("st.shared.f32 [{p}], {x};",p=in(reg32) addr+4*index,x=in(reg32) x,options(nostack));
}

#[inline(always)]
unsafe fn read(addr: u32, index: u32) -> f32 {
    let x: f32;
    asm!("ld.shared.f32 {x}, [{p}];",p=in(reg32) addr+4*index,x=out(reg32) x,options(nostack));
    x
}

#[inline(always)]
pub(super) unsafe fn mul(a: f32, b: f32) -> f32 {
    let c: f32;
    asm!("mul.rn.f32 {c}, {a}, {b};",c=out(reg32)c,a=in(reg32)a,b=in(reg32)b,options(nostack,nomem,pure));
    c
}

#[inline(always)]
pub(super) unsafe fn add(a: f32, b: f32) -> f32 {
    let c: f32;
    asm!("add.rn.f32 {c}, {a}, {b};",c=out(reg32)c,a=in(reg32)a,b=in(reg32)b,options(nostack,nomem,pure));
    c
}

// Each half warp is an independent Viterbi pass with a fixed seed.
// Pack eight choices per state into one word. Lower predecessors win ties.
#[inline(always)]
unsafe fn advance<const B: u32>(
    shared: u32,
    base: u32,
    state: u32,
    stripe: u32,
    mut cost: f32,
) -> (f32, u32) {
    let mut history = 0u32;
    for i in 0..8 {
        let mut best = f32::INFINITY;
        let mut digit = 0u32;
        for j in 0..(1u32 << B) {
            let pred = (state >> B) | (j << (4 - B));
            let prev = f32::from_bits(shuffle(cost.to_bits(), stripe | pred));
            let e = read(shared, ((base + i) << (4 + B)) + (j << 4) + state);
            let trial = add(prev, e);
            if trial < best {
                best = trial;
                digit = j;
            }
        }
        history = (history << B) | digit;
        cost = best;
    }
    (cost, history)
}

#[inline(always)]
pub(super) unsafe fn back<const B: u32, const WRITER_MASK: u32>(
    out: *mut u64,
    offset: u32,
    history: u32,
    stripe: u32,
    mut last: u32,
) -> u32 {
    let mut word = 0u64;
    for j in 0..8 {
        let choices = shuffle(history, stripe | last);
        word = (word << 8) | (last & ((1 << B) - 1)) as u64;
        let predecessor = (choices >> (j * B)) & ((1 << B) - 1);
        last = (last >> B) | (predecessor << (4 - B));
    }
    if _thread_idx_x() & WRITER_MASK == 0 {
        *out.add(offset as usize) = word;
    }
    last
}

#[inline(always)]
unsafe fn search<const B: u32>(
    x: *const u16,
    col: *const f32,
    prior: *const f32,
    scales: *const f32,
    levels: *const f32,
    out: *mut u64,
) {
    let path = _block_idx_x();
    let tid = _thread_idx_x();
    let shared: u32;
    // One cost per edge and position, read by all sixteen seeds.
    let count = 32 * (16 << B);
    asm!("{{.shared .align 16 .b8 errors[{size}];mov.u32 {p},errors;}}",
        size=const (32 * (16 << B) + 16) * 4, p=out(reg32)shared, options(nostack));
    let scale = ld(scales, path >> 2);
    let level = ld(levels, tid & ((16 << B) - 1));
    let code = mul(level, scale);
    for j in 0..(count >> 8) {
        let edge = tid + 256 * j;
        let pos = path * 32 + (edge >> (4 + B));
        let source = f32::from_bits((ld(x, pos) as u32) << 16);
        let value = mul(code, ld(col, pos));
        let rounded = f32::from_bits(pack(value, value) & 0xffff0000);
        let d = mul(add(source, -rounded), ld(prior, pos));
        put(shared, edge, mul(d, d));
    }
    barrier();

    let state = tid & 15;
    let seed = tid >> 4;
    let stripe = tid & 16;
    let start = if state == seed { 0.0 } else { f32::INFINITY };
    let (v1, h1) = advance::<B>(shared, 0, state, stripe, start);
    let (v2, h2) = advance::<B>(shared, 8, state, stripe, v1);
    let (v3, h3) = advance::<B>(shared, 16, state, stripe, v2);
    let (v4, h4) = advance::<B>(shared, 24, state, stripe, v3);
    if seed == state {
        put(shared, count + state, v4);
    }
    barrier();

    // The diagonal contains exactly the closed paths. Each warp finds
    // the same seed, using the lowest seed index for ties.
    let mut best = read(shared, count + state);
    let mut winner = state;
    for offset in [8, 4, 2, 1] {
        let lane = state ^ offset;
        let score = f32::from_bits(shuffle(best.to_bits(), lane));
        let index = shuffle(winner, lane);
        if score < best || (score == best && index < winner) {
            best = score;
            winner = index;
        }
    }
    if (tid >> 5) == (winner >> 1) {
        let half = (winner & 1) << 4;
        let last = back::<B, 31>(out, path * 4 + 3, h4, half, winner);
        let last = back::<B, 31>(out, path * 4 + 2, h3, half, last);
        let last = back::<B, 31>(out, path * 4 + 1, h2, half, last);
        back::<B, 31>(out, path * 4, h1, half, last);
    }
}

macro_rules! entry {
    ($name:ident, $bits:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u16,
            col: *const f32,
            prior: *const f32,
            scales: *const f32,
            levels: *const f32,
            out: *mut u64,
        ) {
            search::<$bits>(x, col, prior, scales, levels, out)
        }
    };
}

entry!(ring2, 2);
entry!(ring3, 3);
