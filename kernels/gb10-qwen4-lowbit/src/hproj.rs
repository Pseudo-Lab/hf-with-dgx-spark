//! Fused cyclic W3 + H16 expert projection, one warp per 16 BF16 outputs.
//!
//! SAFETY: K=2048,M=1024 or K=512,M=2048. The x grid supplies M/16
//! warps, y has 8..1024 route slots. The low and high arrays contain
//! 128 and 64 words per 16x128 tile, respectively. The other arrays
//! keep the portable per-expert layout documented in refine.rs. The
//! output has M elements per slot. Inputs are read only. The last
//! parameter encodes the number of experts (1..256) times two plus
//! the route mode. The private scheduler assigns each live position
//! to exactly one job, with eight int32 positions after each expert.
//! Ordinary routing uses int64 expert IDs and one job per slot.

use super::experts::{bf, mma};
use super::refine::{basis, diagonal, half};
use super::ring::{add, mul};
use super::{ld, pack, parity};
use core::arch::nvptx::*;

#[derive(Copy, Clone)]
struct Panel {
    sym: [u32; 3],
    a: u32,
    b: u32,
    c: u32,
    step: f32,
    gain: f32,
    diag: u32,
    mode: u32,
}
impl Panel {
    #[inline(always)]
    unsafe fn load(
        low: *const u32,
        high: *const u32,
        scale: *const u16,
        code: *const u32,
        group: u32,
        at: u32,
    ) -> Self {
        let sym = [
            ld(low, at),
            ld(low, at + 64),
            ld(high, at / 128 * 64 + at % 128),
        ];
        let a = ld(code, 3 * group);
        let b = ld(code, 3 * group + 1);
        let c = ld(code, 3 * group + 2);
        let mode = (c >> 24) & 15;
        let step = half(ld(scale, group));
        let mag = f32::from_bits(step.to_bits() & 0x7fffffff);
        let gain = mul(
            mul(mag, if mode == 0 { 1. / 64. } else { 1. / 512. }),
            (c >> 28) as f32,
        );
        Self {
            sym,
            a,
            b,
            c,
            step,
            gain,
            diag: diagonal(mode),
            mode,
        }
    }
    // 15 six-bit pairs and the six bits of the final pair distributed
    // across the three two-bit tails. Keep wraparound per lane.
    #[inline(always)]
    fn digit(&self, i: u32) -> u32 {
        let [a, b, c] = self.sym;
        if i == 15 {
            (a >> 30) | ((b >> 30) << 2) | ((c >> 30) << 4)
        } else {
            (self.sym[(i / 5) as usize] >> (6 * (i % 5))) & 63
        }
    }
    #[inline(always)]
    unsafe fn values(&self, book: *const u32, code: u32, cols: u32, i: u32, l: u32) -> u32 {
        let pos = (self.digit(i) << 4) | (self.digit((i + 15) & 15) >> 2);
        let x = ld(book, pos);
        let c0 = half(cols as u16);
        let c1 = half((cols >> 16) as u16);
        let base = pack(
            mul(mul(half(x as u16), self.step), c0),
            mul(mul(half((x >> 16) as u16), self.step), c1),
        );
        let j = (i % 4) * 8 + l * 2;
        let f0 = basis::<32>(code, self.diag, self.mode, j);
        let f1 = basis::<32>(code, self.diag, self.mode, j + 1);
        let s = add(f32::from_bits(base << 16), mul(self.gain, mul(f0, c0)));
        let t = add(
            f32::from_bits(base & 0xffff0000),
            mul(self.gain, mul(f1, c1)),
        );
        if self.gain == 0.0 {
            base
        } else {
            pack(s, t)
        }
    }
}

#[inline(always)]
unsafe fn apply<const K: u32, const M: u32>(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    scale: *const u16,
    column: *const u32,
    book: *const u32,
    code: *const u32,
    dict: *const u16,
    labels: *const i32,
    y: *mut u16,
    control: u64,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t & 31;
    let row = t / 32 * 16 + lane / 4;
    let l = lane % 4;
    let slot = _block_idx_y();
    let mapped = control & 1 != 0;
    let cap = control >> 1;
    let meta = labels.add((slot * if mapped { 9 } else { 2 }) as usize);
    let id = if mapped {
        ld(meta, 0) as i64
    } else {
        ld(meta.cast::<i64>(), 0)
    };
    if (id as u64) >= cap {
        if !mapped && l == 0 {
            let out = (slot * M + row) as usize;
            *y.add(out) = 0;
            *y.add(out + 8) = 0;
        }
        return;
    }
    let e = id as u32;
    let ix = if mapped {
        ld(meta, 1 + lane / 4) as u32
    } else {
        slot
    };
    let index = if ix < _grid_dim_y() { ix } else { 0 };
    let input = if K == 2048 { index / 8 } else { index };
    let mut acc = [0f32; 4];
    for panel in 0..K / 128 {
        let g = (e * M + row) * (K / 128) + panel;
        let at = ((e * M + row) / 16 * (K / 128) + panel) * 128 + lane;
        let u = Panel::load(low, high, scale, code, g, at);
        let v = Panel::load(low, high, scale, code, g + 8 * (K / 128), at + 32);
        let col = e * K / 2 + panel * 64 + l;
        let ix = input * K / 2 + panel * 64 + l;
        macro_rules! issue {
            ($pos:literal) => {{
                let h = parity::h16(u.a, u.b, u.c, $pos, dict);
                let z = parity::h16(v.a, v.b, v.c, $pos, dict);
                macro_rules! step {
                    ($delta:literal) => {{
                        let t = $pos * 4 + $delta;
                        let c0 = ld(column, col + 4 * t);
                        let c1 = ld(column, col + 4 * t + 4);
                        let a = u.values(book, h, c0, t, l);
                        let b = v.values(book, z, c0, t, l);
                        let c = u.values(book, h, c1, t + 1, l);
                        let d = v.values(book, z, c1, t + 1, l);
                        acc = mma([a, b, c, d], ld(x, ix + 4 * t), ld(x, ix + 4 * t + 4), acc);
                    }};
                }
                step!(0);
                step!(2);
            }};
        }
        issue!(0);
        issue!(1);
        issue!(2);
        issue!(3);
    }

    if mapped {
        for i in 0..2 {
            let z = ld(meta, 1 + l * 2 + i) as u32;
            if z < _grid_dim_y() {
                let off = (z * M + row) as usize;
                *y.add(off) = bf(acc[i as usize]);
                *y.add(off + 8) = bf(acc[2 + i as usize]);
            }
        }
    } else if l == 0 {
        let off = (slot * M + row) as usize;
        *y.add(off) = bf(acc[0]);
        *y.add(off + 8) = bf(acc[2]);
    }
}
macro_rules! entry {
    ($name:ident,$k:literal,$m:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            scale: *const u16,
            column: *const u32,
            book: *const u32,
            code: *const u32,
            dict: *const u16,
            labels: *const i32,
            y: *mut u16,
            control: u64,
        ) {
            apply::<$k, $m>(
                x, low, high, scale, column, book, code, dict, labels, y, control,
            )
        }
    };
}
entry!(ph_up, 2048, 1024);
entry!(ph_down, 512, 2048);
