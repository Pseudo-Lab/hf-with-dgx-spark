//! Exact cyclic encoder with two independent paths per warp.
//!
//! SAFETY: Launch 64 threads for each 128-element panel. The six pointers
//! have the same contract and output layout as ring2 and ring3. Every
//! thread executes every warp barrier, shuffle and vote. For ring_h16 the
//! additional correction pointer holds one finite FP32 value per symbol.
//! Each half warp
//! owns one path, its two scratch pages, and one 32-byte output record.
use super::ring::{add, back, mul, put, shuffle};
use super::{ld, pack};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn minf(a: f32, b: f32) -> f32 {
    let c: f32;
    asm!("min.f32 {z},{x},{y};",z=out(reg32)c,x=in(reg32)a,y=in(reg32)b,options(nostack,nomem,pure));
    c
}
#[inline(always)]
unsafe fn load4(base: u32, off: u32) -> [f32; 4] {
    let (a, b, c, d): (f32, f32, f32, f32);
    asm!("ld.shared.v4.f32 {{{a},{b},{c},{d}}}, [{p}];",a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,p=in(reg32)base+off*4,options(nostack));
    [a, b, c, d]
}
#[inline(always)]
unsafe fn ballot(b: bool) -> u32 {
    let votes: u32;
    asm!("{{ .reg .pred p; setp.ne.u32 p, {x}, 0; vote.sync.ballot.b32 {v}, p, 0xffffffff; }}",x=in(reg32)b as u32,v=out(reg32)votes,options(nomem,nostack));
    votes
}
#[inline(always)]
unsafe fn error<const RESIDUAL: bool>(
    level: f32,
    x: f32,
    col: f32,
    weight: f32,
    delta: f32,
) -> f32 {
    let y = mul(level, col);
    let rounded = f32::from_bits(pack(y, y) & 0xffff0000);
    // The H16 decoder first rounds the W3 base, adds its fixed
    // correction in FP32, then rounds the final weight again. Moving
    // the correction to x would give a different trellis objective.
    let actual = if RESIDUAL {
        let value = add(rounded, delta);
        f32::from_bits(pack(value, value) & 0xffff0000)
    } else {
        rounded
    };
    let d = mul(add(x, -actual), weight);
    mul(d, d)
}

#[derive(Copy, Clone)]
struct Data {
    x: *const u16,
    col: *const f32,
    prior: *const f32,
    scales: *const f32,
    levels: *const f32,
    correction: *const f32,
}
impl Data {
    #[inline(always)]
    unsafe fn values<const RESIDUAL: bool>(self, idx: u32) -> (f32, f32, f32, f32) {
        (
            f32::from_bits((ld(self.x, idx) as u32) << 16),
            ld(self.col, idx),
            ld(self.prior, idx),
            if RESIDUAL {
                ld(self.correction, idx)
            } else {
                0.0
            },
        )
    }
}
#[inline(always)]
// Here lanes are states of the winning path, in increasing predecessor
// order. Strict comparison preserves the first predecessor on ties.
unsafe fn advance<const B: u32, const D: usize, const RESIDUAL: bool>(
    inputs: Data,
    pos: u32,
    levels: [f32; D],
    state: u32,
    stripe: u32,
    mut cost: f32,
) -> (f32, u32) {
    let mut history = 0u32;
    for i in 0..8 {
        let (x, col, prior, delta) = inputs.values::<RESIDUAL>(pos + i);
        let mut best = f32::INFINITY;
        let mut digit = 0u32;
        for j in 0..D {
            let pred = (state >> B) | ((j as u32) << (4 - B));
            let prev = f32::from_bits(shuffle(cost.to_bits(), stripe | pred));
            let e = error::<RESIDUAL>(levels[j], x, col, prior, delta);
            let trial = add(prev, e);
            if trial < best {
                digit = j as u32;
            }
            best = minf(best, trial);
        }
        history = (history << B) | digit;
        cost = best;
    }
    (cost, history)
}

// All four destinations share the same predecessor for each edge group.
// The explicit expansion keeps all 16 distances in registers at SM 12.1.
#[inline(always)]
unsafe fn four<const B: u32, const D: usize, const R: usize>(
    page: u32,
    old: &[f32; 16],
    next: &mut [f32; 16],
) {
    let mut best = [f32::INFINITY; 4];
    macro_rules! edge {
        ($j:literal) => {{
            let e = load4(page, 16 * $j + R as u32);
            let cost = old[(R >> B) | ($j << (4 - B))];
            for k in 0..4 {
                best[k] = minf(best[k], add(cost, e[k]));
            }
        }};
    }
    edge!(0);
    edge!(1);
    edge!(2);
    edge!(3);
    if D == 8 {
        edge!(4);
        edge!(5);
        edge!(6);
        edge!(7);
    }
    for k in 0..4 {
        next[R + k] = best[k];
    }
}

#[inline(always)]
unsafe fn search<const B: u32, const D: usize, const RESIDUAL: bool>(inputs: Data, out: *mut u64) {
    let tid = _thread_idx_x();
    let state = tid & 15;
    let stripe = tid & 16;
    let sub = tid >> 4;
    let path = 4 * _block_idx_x() + sub;
    let scale = ld(inputs.scales, path >> 2);
    let mut levels = [0f32; D];
    for j in 0..D {
        levels[j] = mul(ld(inputs.levels, 16 * j as u32 + state), scale);
    }

    // Two pages per path. The four extra floats offset the next path
    // by eight banks and retain alignment for ld.shared.v4. A barrier
    // before reading each page also retires reads of the other page.
    let shared: u32;
    asm!("{{.shared .align 16 .b8 errors[{size}];mov.u32 {p},errors;}}",
        size=const (16*D+4)*4*4*2,p=out(reg32)shared,options(nostack));
    let stride = 4 * (16 * D as u32 + 4);
    let base = shared + 2 * stride * sub;
    // Pass 1. Each lane is a different seed. Only the diagonal matters
    // for a closed path, so do not yet record predecessor histories.
    let mut costs = [f32::INFINITY; 16];
    for k in 0..16 {
        if k == state as usize {
            costs[k] = 0.0;
        }
    }
    for i in 0..32 {
        let (x, col, prior, delta) = inputs.values::<RESIDUAL>(path * 32 + i);
        let buf = base + (i & 1) * stride;
        for j in 0..D {
            put(
                buf,
                j as u32 * 16 + state,
                error::<RESIDUAL>(levels[j], x, col, prior, delta),
            );
        }
        asm!("bar.warp.sync 0xffffffff;", options(nostack));
        let mut next = [f32::INFINITY; 16];
        four::<B, D, 0>(buf, &costs, &mut next);
        four::<B, D, 4>(buf, &costs, &mut next);
        four::<B, D, 8>(buf, &costs, &mut next);
        four::<B, D, 12>(buf, &costs, &mut next);
        costs = next;
    }
    let mut diagonal = f32::INFINITY;
    for k in 0..16 {
        if k == state as usize {
            diagonal = costs[k];
        }
    }
    let mut best = diagonal;
    for hop in [8, 4, 2, 1] {
        let peer = f32::from_bits(shuffle(best.to_bits(), (tid & 31) ^ hop));
        best = minf(best, peer);
    }
    // The first set bit is the least seed in this half of the warp.
    let winner = (ballot(best == diagonal) >> stripe).trailing_zeros();

    // Pass 2. Recompute the FP32 edge costs after rounding the restored
    // value to BF16. Keep just one history word per eight symbols.
    let pos = path * 32;
    let start = if state == winner { 0.0 } else { f32::INFINITY };
    let (v, h0) = advance::<B, D, RESIDUAL>(inputs, pos, levels, state, stripe, start);
    let (v, h1) = advance::<B, D, RESIDUAL>(inputs, pos + 8, levels, state, stripe, v);
    let (v, h2) = advance::<B, D, RESIDUAL>(inputs, pos + 16, levels, state, stripe, v);
    let (_, h3) = advance::<B, D, RESIDUAL>(inputs, pos + 24, levels, state, stripe, v);
    let last = back::<B, 15>(out, path * 4 + 3, h3, stripe, winner);
    let last = back::<B, 15>(out, path * 4 + 2, h2, stripe, last);
    let last = back::<B, 15>(out, path * 4 + 1, h1, stripe, last);
    back::<B, 15>(out, path * 4, h0, stripe, last);
}

macro_rules! launch {
    ($key:ident,$b:literal,$d:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $key(
            x: *const u16,
            col: *const f32,
            prior: *const f32,
            scales: *const f32,
            levels: *const f32,
            out: *mut u64,
        ) {
            search::<$b, $d, false>(
                Data {
                    x,
                    col,
                    prior,
                    scales,
                    levels,
                    correction: core::ptr::null(),
                },
                out,
            );
        }
    };
}
launch!(ring_pair2, 2, 4);
launch!(ring_pair3, 3, 8);

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ring_h16(
    x: *const u16,
    col: *const f32,
    prior: *const f32,
    scales: *const f32,
    levels: *const f32,
    correction: *const f32,
    out: *mut u64,
) {
    search::<3, 8, true>(
        Data {
            x,
            col,
            prior,
            scales,
            levels,
            correction,
        },
        out,
    );
}
