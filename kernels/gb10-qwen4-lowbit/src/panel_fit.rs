//! Scale fitting for 128-element W2/W3 expert panels during conversion.
//!
//! SAFETY: one full warp per panel, exactly N panels. All tensors are
//! contiguous and on the current device. N*128 < 2^31. A plane has M*K
//! BF16 weights with K a multiple of 128. One FP32 column gain and prior
//! per expert and column. One FP16 scale per panel. Each panel contains
//! four separate 32-symbol paths (4 u16 and, for W3, 4 u8 per path).
//! The codebook has 16 << B FP16 values. Outputs are disjoint N-element
//! arrays. Only lane zero writes them.
use super::{
    ld,
    ring::{add, mul, shuffle},
    table_fit::{bfloat, div, dot, half, hfloat},
};
use core::arch::nvptx::*;

// A lane owns four consecutive elements in the exact reduction order
// of the pinned sum(-1). They contain pairs from two independent paths.
// The preceding pair for either path belongs to lane i-2, not lane i-1.
#[inline(always)]
unsafe fn decode<const B: u32>(
    book: *const u16,
    lo: *const u16,
    hi: *const u8,
    t: u32,
    cyclic: bool,
) -> [f32; 4] {
    let lane = t & 31;
    let pair = lane >> 1;
    let offset = 16 * (t >> 5) + (lane & 1) * 8 + (pair >> 2);
    let shift = 2 * (pair & 3);
    let mut symbols = [0u32; 4];
    let mut tails = 0;
    for j in 0..2 {
        let pos = offset + 4 * j as u32;
        let l = (ld(lo, pos) as u32) >> (2 * shift);
        let h = if B == 3 {
            (ld(hi, pos) as u32) >> shift
        } else {
            0
        };
        let a = (l & 3) | ((h & 1) << 2);
        let b = ((l >> 2) & 3) | ((h & 2) << 1);
        symbols[2 * j] = a;
        symbols[2 * j + 1] = b;
        tails |= (((a << B) | b) & 15) << (4 * j);
    }
    let previous = shuffle(tails, lane.wrapping_sub(2) & 31);
    let start = if pair == 0 && !cyclic { 0 } else { previous };
    let mut decoded = [0.0; 4];
    for j in 0..2 {
        let prev = (start >> (4 * j)) & 15;
        let a = (prev << B) | symbols[2 * j];
        let b = ((a & 15) << B) | symbols[2 * j + 1];
        decoded[2 * j] = hfloat(ld(book, a));
        decoded[2 * j + 1] = hfloat(ld(book, b));
    }
    decoded
}

#[derive(Copy, Clone)]
struct Panel {
    source: [f32; 4],
    values: [f32; 4],
    col: [f32; 4],
    prior: [f32; 4],
}

impl Panel {
    #[inline(always)]
    unsafe fn restored(self, i: usize, s: f32) -> f32 {
        bfloat(mul(mul(self.values[i], s), self.col[i]))
    }

    #[inline(always)]
    unsafe fn measure(self, x: [f32; 4], s: f32, lane: u32) -> (f32, f32) {
        let mut y = [0.; 4];
        let mut diff = [0.; 4];
        for i in 0..4 {
            y[i] = mul(self.restored(i, s), self.prior[i]);
            diff[i] = add(x[i], -y[i]);
        }
        (dot(diff, diff, lane), dot(y, y, lane))
    }

    #[inline(always)]
    unsafe fn fit(self, s: f32, lane: u32) -> (f32, f32, f32) {
        let mut x = [0.; 4];
        let mut m = [0.; 4];
        for i in 0..4 {
            x[i] = mul(self.source[i], self.prior[i]);
            m[i] = mul(mul(self.values[i], self.col[i]), self.prior[i]);
        }
        let a = dot(x, m, lane);
        let b = dot(m, m, lane);
        let trial = if b > 0.0 {
            // sum(-1) has a +0 additive identity, even for all -0 products.
            hfloat(half(div(add(a, 0.0), b).clamp(0.0, 65504.0)))
        } else {
            s
        };
        let (old, p) = self.measure(x, s, lane);
        let (new, q) = self.measure(x, trial, lane);
        if new < old {
            (trial, new, q)
        } else {
            (s, old, p)
        }
    }

    // Ranking balanced candidates differs from fitting: apply the prior
    // AFTER subtraction. This ordering can change an FP32 tie.
    #[inline(always)]
    unsafe fn loss(self, s: f32, lane: u32) -> f32 {
        let mut diff = [0.; 4];
        for i in 0..4 {
            diff[i] = mul(add(self.source[i], -self.restored(i, s)), self.prior[i]);
        }
        dot(diff, diff, lane)
    }
}

#[inline(always)]
unsafe fn panel<const B: u32>(
    x: *const u16,
    col: *const f32,
    prior: *const f32,
    book: *const u16,
    lo: *const u16,
    hi: *const u8,
    t: u32,
    layout: u64,
) -> Panel {
    let width = layout as u32;
    let plane = ((layout >> 32) as u32) & 0x7fffffff;
    let j = (4 * t / plane) * width + (4 * t % width);
    let mut input = Panel {
        source: [0.; 4],
        col: [0.; 4],
        prior: [0.; 4],
        values: decode::<B>(book, lo, hi, t, layout >> 63 != 0),
    };
    for i in 0..4 {
        input.source[i] = f32::from_bits((ld(x, 4 * t + i as u32) as u32) << 16);
        input.col[i] = ld(col, j + i as u32);
        input.prior[i] = ld(prior, j + i as u32);
    }
    input
}

macro_rules! launch {
    ($fit:ident, $rank:ident, $b:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $fit(
            x: *const u16,
            col: *const f32,
            prior: *const f32,
            book: *const u16,
            lo: *const u16,
            hi: *const u8,
            scale: *const u16,
            out: *mut u16,
            error: *mut f32,
            power: *mut f32,
            layout: u64,
        ) {
            let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
            let p = panel::<$b>(x, col, prior, book, lo, hi, t, layout);
            let r = t >> 5;
            let (s, e, y) = p.fit(hfloat(ld(scale, r)), t & 31);
            if t & 31 == 0 {
                *out.add(r as usize) = half(s);
                *error.add(r as usize) = e;
                *power.add(r as usize) = y;
            }
        }
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $rank(
            x: *const u16,
            col: *const f32,
            prior: *const f32,
            book: *const u16,
            lo: *const u16,
            hi: *const u8,
            scale: *const u16,
            error: *mut f32,
            layout: u64,
        ) {
            let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
            let p = panel::<$b>(x, col, prior, book, lo, hi, t, layout);
            let r = t >> 5;
            let e = p.loss(hfloat(ld(scale, r)), t & 31);
            if t & 31 == 0 {
                *error.add(r as usize) = e;
            }
        }
    };
}
launch!(panel_fit2, panel_rank2, 2);
launch!(panel_fit3, panel_rank3, 3);
