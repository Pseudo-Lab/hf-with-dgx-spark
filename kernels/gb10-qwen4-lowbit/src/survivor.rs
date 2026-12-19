//! Read-only W2/W3 solver with 16-state Viterbi paths.
//! Within a warp the half-warps consume different paths. One lane
//! holds the score of one state. For each ending state, save either
//! 8 predecessor digits (W2 experts) or the entry state + 8 symbols
//! (all other layouts). The latter takes a single shuffle to unpack.
//!
//! SAFETY: Launch at least count*16 threads in full warps, count even.
//! All allocations are live on the current device, aligned and contiguous.
//! For PLE, x holds count*128 BF16 inputs and scales has count FP16s.
//! For experts, x and weights have count*32 FP32 words each, count is
//! divisible by four and scales holds count/4 FP16s. book holds 16<<B
//! FP16s. Write one u16 per eight symbols and one u8 for W3 only.
//! The unused weight and W2 high arguments are never dereferenced.
use super::{ld, ring::mul, table_fit::hfloat};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn shfl(a: u32, p: u32) -> u32 {
    let x: u32;
    asm!("shfl.sync.idx.b32 {x},{a},{p},0x100f,0xffffffff;",x=out(reg32)x,a=in(reg32)a,p=in(reg32)p,options(nostack));
    x
}
#[inline(always)]
unsafe fn lower(x: f32, y: f32) -> f32 {
    let r: f32;
    asm!("min.f32 {r},{x},{y};",r=out(reg32)r,x=in(reg32)x,y=in(reg32)y,options(nomem,nostack,pure));
    r
}

#[inline(always)]
unsafe fn winner(s: u32, cost: f32) -> u32 {
    let mut best = cost;
    for i in [8, 4, 2, 1] {
        best = lower(best, f32::from_bits(shfl(best.to_bits(), s ^ i)));
    }
    let bits: u32;
    asm!("{{.reg .pred sel; setp.eq.f32 sel,{a},{b}; vote.sync.ballot.b32 {v},sel,0xffffffff;}}",
    a=in(reg32)cost,b=in(reg32)best,v=out(reg32)bits,options(nostack));
    ((bits >> (_thread_idx_x() & 16)) | (1 << 16)).trailing_zeros() & 15
}
#[inline(always)]
unsafe fn step<const B: u32, const D: usize, const ALG: u32, const W: bool, const TRACK: bool>(
    state: u32,
    score: f32,
    x: f32,
    weight: f32,
    levels: &[f32; D],
) -> (f32, u32) {
    let mut error = [0.0f32; D];
    let prev = state >> B;
    for j in 0..D {
        let delta = x - levels[j];
        let e = mul(delta, delta);
        let cost = if W { mul(e, weight) } else { e };
        error[j] = cost + f32::from_bits(shfl(score.to_bits(), prev | ((j as u32) << (4 - B))));
    }
    let mut best = error[0];
    let mut idx = 0;
    if ALG == 0 {
        for j in 1..D {
            if error[j] < best {
                idx = j as u32;
            }
            best = lower(best, error[j]);
        }
    } else {
        let mut digits = [0u32; D];
        for j in 0..D {
            digits[j] = j as u32;
        }
        let mut m = error;
        macro_rules! duel {
            ($i:literal,$j:literal) => {{
                if m[$j] < m[$i] {
                    digits[$i] = digits[$j];
                }
                m[$i] = lower(m[$i], m[$j]);
            }};
        }
        duel!(0, 1);
        duel!(2, 3);
        duel!(0, 2);
        if D == 8 {
            duel!(4, 5);
            duel!(6, 7);
            duel!(4, 6);
            duel!(0, 4);
        }
        best = m[0];
        idx = digits[0];
    }
    (best, if TRACK { prev | (idx << (4 - B)) } else { 0 })
}

#[derive(Clone, Copy)]
struct Data {
    x: *const u16,
    weights: *const f32,
    place: u32,
    local: u32,
}

impl Data {
    #[inline(always)]
    unsafe fn value<const BF: bool, const W: bool, const FEED: bool>(self, i: u32) -> (f32, f32) {
        let pos = self.place + if FEED { (i & !15) | self.local } else { i };
        let x = if BF {
            (ld(self.x, pos) as u32) << 16
        } else {
            ld(self.x as *const u32, pos)
        };
        let weight = if W {
            ld(self.weights, pos).to_bits()
        } else {
            1.0f32.to_bits()
        };
        if FEED {
            (
                f32::from_bits(shfl(x, i)),
                f32::from_bits(if W { shfl(weight, i) } else { weight }),
            )
        } else {
            (f32::from_bits(x), f32::from_bits(weight))
        }
    }
}

#[inline(always)]
unsafe fn solver<
    const B: u32,
    const D: usize,
    const CHUNKS: usize,
    const ALG: u32,
    const FEED: bool,
    const CYCLE: bool,
    const BF: bool,
    const W: bool,
    const KEEP: bool,
>(
    x: *const u16,
    weights: *const f32,
    scales: *const u16,
    book: *const u16,
    low: *mut u16,
    high: *mut u8,
    count: u32,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let s = t & 15;
    let n = t >> 4;
    // Output count is even so this is always warp-uniform.
    if n >= count {
        return;
    }
    let data = Data {
        x,
        weights,
        place: n * (8 * CHUNKS as u32),
        local: s,
    };
    let factor = hfloat(ld(scales, if W { n / 4 } else { n }));
    let mut levels = [0.0; D];
    for j in 0..D {
        levels[j] = mul(hfloat(ld(book, j as u32 * 16 + s)), factor);
    }
    let mut seed = 0;
    if CYCLE {
        let mut f = 0.0;
        for i in 16..32 {
            let (z, w) = data.value::<BF, W, FEED>(i);
            (f, _) = step::<B, D, ALG, W, false>(s, f, z, w, &levels);
        }
        let mut origin = s;
        for i in 0..16 {
            let (z, w) = data.value::<BF, W, FEED>(i);
            let prev;
            (f, prev) = step::<B, D, ALG, W, true>(s, f, z, w, &levels);
            origin = shfl(origin, prev);
        }
        seed = shfl(origin, winner(s, f));
    }
    let mut f = if s == seed { 0.0 } else { f32::INFINITY };
    let mut saved = [0u32; CHUNKS];
    let mask = (1 << B) - 1;
    for c in 0..CHUNKS {
        let mut survivor = if KEEP { s } else { 0 };
        for k in 0..8 {
            let (z, w) = data.value::<BF, W, FEED>(8 * c as u32 + k);
            let prev;
            (f, prev) = step::<B, D, ALG, W, true>(s, f, z, w, &levels);
            if KEEP {
                survivor = shfl(survivor, prev) | ((s & mask) << (4 + k * B));
            } else {
                survivor = (survivor << B) | (prev >> (4 - B));
            }
        }
        saved[c] = survivor;
    }
    let mut last = if CYCLE { seed } else { winner(s, f) };
    let mut word = 0;
    for c in (0..CHUNKS).rev() {
        let mut w = 0;
        if KEEP {
            let entry = shfl(saved[c], last);
            last = entry & 15;
            w = entry >> 4;
        } else {
            for j in 0..8 {
                let entry = shfl(saved[c], last);
                w = (w << B) | (last & mask);
                last = (last >> B) | (((entry >> (j * B)) & mask) << (4 - B));
            }
        }
        if s == c as u32 {
            word = w;
        }
    }
    if s < CHUNKS as u32 {
        let dst = (n * CHUNKS as u32 + s) as usize;
        if B == 2 {
            *low.add(dst) = word as u16;
        } else {
            let (mut lo, mut hi) = (0u32, 0u32);
            for j in 0..8 {
                lo |= ((word >> (3 * j)) & 3) << (j * 2);
                hi |= ((word >> (3 * j + 2)) & 1) << j;
            }
            *low.add(dst) = lo as u16;
            *high.add(dst) = hi as u8;
        }
    }
}

macro_rules! entry {
    ($name:ident, $b:literal, $d:literal, $chunks:literal, $alg:literal, $feed:literal, $cyclic:literal, $bf:literal, $w:literal, $track:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u16,
            w: *const f32,
            s: *const u16,
            b: *const u16,
            l: *mut u16,
            h: *mut u8,
            n: u64,
        ) {
            solver::<$b, $d, $chunks, $alg, $feed, $cyclic, $bf, $w, $track>(
                x, w, s, b, l, h, n as u32,
            );
        }
    };
}

entry!(survivor_exp2, 2, 4, 4, 1, true, false, false, true, false);
entry!(survivor_cyc2, 2, 4, 4, 1, true, true, false, true, false);
entry!(survivor_ple2, 2, 4, 16, 0, true, false, true, false, true);
entry!(survivor_exp3, 3, 8, 4, 0, true, false, false, true, true);
entry!(survivor_cyc3, 3, 8, 4, 0, false, true, false, true, true);
entry!(survivor_ple3, 3, 8, 16, 0, false, false, true, false, true);
