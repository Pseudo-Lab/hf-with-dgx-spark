//! W3 positive and negative scale search for 128-value PLE rows.
//! One warp per row, four adjacent values per lane. Keep the FP32
//! reduction tree and both the FP16 scale and BF16 decode boundaries.
//!
//! SAFETY: launches use complete warps on disjoint, contiguous arrays.
//! For N rows, x has N*128 finite BF16s in [-64, 64]. The table holds
//! 128 FP16 centroids. Scales, errors, and energy are N-element FP16,
//! FP32 and FP32 arrays respectively. Low and high each have 16*N
//! entries (u16 and u8). The positive search initializes the outputs
//! consumed by the negative search on the same stream. Each fit uses
//! 32*N threads. The search uses 16*N threads, at most 256 per CTA.
use super::{
    ld,
    ring::{add, mul, shuffle},
};
use core::arch::{asm, nvptx::*};

#[inline(always)]
pub(super) unsafe fn hfloat(x: u16) -> f32 {
    let r: f32;
    asm!("cvt.f32.f16 {r},{x};", r=out(reg32)r,x=in(reg16)x,options(pure,nomem,nostack));
    r
}
#[inline(always)]
pub(super) unsafe fn half(x: f32) -> u16 {
    let r: u16;
    asm!("cvt.rn.f16.f32 {r},{x};", r=out(reg16)r,x=in(reg32)x,options(pure,nomem,nostack));
    r
}
#[inline(always)]
pub(super) unsafe fn bfloat(x: f32) -> f32 {
    let r: u16;
    asm!("cvt.rn.bf16.f32 {r},{x};", r=out(reg16)r,x=in(reg32)x,options(pure,nomem,nostack));
    f32::from_bits((r as u32) << 16)
}
#[inline(always)]
unsafe fn sqrt(x: f32) -> f32 {
    let r: f32;
    asm!("sqrt.rn.f32 {r},{x};",r=out(reg32)r,x=in(reg32)x,options(pure,nomem,nostack));
    r
}
#[inline(always)]
pub(super) unsafe fn div(x: f32, y: f32) -> f32 {
    let r: f32;
    asm!("div.rn.f32 {r},{x},{y};",r=out(reg32)r,x=in(reg32)x,y=in(reg32)y,options(pure,nomem,nostack));
    r
}
#[inline(always)]
pub(super) unsafe fn dot(x: [f32; 4], y: [f32; 4], lane: u32) -> f32 {
    let mut z = mul(x[0], y[0]);
    for i in 1..4 {
        z = add(z, mul(x[i], y[i]));
    }
    for d in [16, 8, 4, 2, 1] {
        let other = f32::from_bits(shuffle(z.to_bits(), lane ^ d));
        z = add(z, other);
    }
    z
}
#[inline(always)]
unsafe fn value(x: *const u16, t: u32) -> [f32; 4] {
    let mut result = [0.; 4];
    for i in 0..4 {
        result[i] = f32::from_bits((ld(x, t * 4 + i as u32) as u32) << 16);
    }
    result
}
#[inline(always)]
unsafe fn decode(book: *const u16, lo: u32, hi: u32, lane: u32) -> [f32; 4] {
    let a = (lo >> (8 * (lane % 2))) & 255;
    let b = (hi >> (4 * (lane % 2))) & 15;
    // The previous code and the low bit of the penultimate code
    // supply the four history bits for the first symbol of this lane.
    let tail = ((a >> 6) & 3) | ((b >> 1) & 4) | ((a & 16) >> 1);
    let start = shuffle(tail, lane.wrapping_sub(1) & 31);
    let mut prev = if lane == 0 { 0 } else { start };
    let mut z = [0.; 4];
    for i in 0..4 {
        let symbol = ((a >> (i * 2)) & 3) | (((b >> i) & 1) << 2);
        let at = (prev & 15) * 8 + symbol;
        z[i] = hfloat(ld(book, at));
        prev = at;
    }
    z
}
#[inline(always)]
unsafe fn score(x: [f32; 4], y: [f32; 4], s: f32, lane: u32) -> (f32, f32) {
    let mut z = [0.; 4];
    let mut d = [0.; 4];
    for i in 0..4 {
        z[i] = bfloat(mul(y[i], s));
        d[i] = add(x[i], -z[i]);
    }
    (dot(d, d, lane), dot(z, z, lane))
}
#[inline(always)]
unsafe fn fit(x: [f32; 4], y: [f32; 4], s: f32, lane: u32) -> (f32, f32, f32) {
    let a = dot(x, y, lane);
    let b = dot(y, y, lane);
    let coeff = if b > 0. {
        div(a, b).clamp(0., 65504.)
    } else {
        s
    };
    let trial = hfloat(half(coeff));
    let (old, p) = score(x, y, s, lane);
    let (new, q) = score(x, y, trial, lane);
    if new < old {
        (trial, new, q)
    } else {
        (s, old, p)
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn trellis_first(
    x: *const u16,
    book: *const u16,
    scale: *const u16,
    lo: *const u16,
    hi: *const u8,
    sc: *mut u16,
    err: *mut f32,
    power: *mut f32,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let r = t / 32;
    let w = decode(book, ld(lo, t / 2) as u32, ld(hi, t / 2) as u32, lane);
    let (s, e, p) = fit(value(x, t), w, hfloat(ld(scale, r)), lane);
    if lane == 0 {
        *sc.add(r as usize) = half(s);
        *err.add(r as usize) = e;
        *power.add(r as usize) = p;
    }
}

#[inline(always)]
unsafe fn second<const NEG: bool>(
    x: *const u16,
    book: *const u16,
    scale: *const u16,
    lo: *const u16,
    hi: *const u8,
    prev_lo: *const u16,
    prev_hi: *const u8,
    err: *const f32,
    power: *const f32,
    dst_lo: *mut u16,
    dst_hi: *mut u8,
    dst_s: *mut u16,
    dst_err: *mut f32,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let r = t / 32;
    let idx = t / 2;
    let x = value(x, t);
    let current = hfloat(ld(scale, r));
    let a = ld(lo, idx);
    let b = ld(hi, idx);
    let w = decode(book, a as u32, b as u32, lane);
    let (s, e, p) = fit(x, w, current, lane);
    // Prefer the original symbol path on ties. Apply half the
    // FP16-rounded RMS correction only after choosing the path.
    let update = e < ld(err, r);
    let (u, v, s, energy) = if update {
        (a, b, s, p)
    } else {
        (ld(prev_lo, idx), ld(prev_hi, idx), current, ld(power, r))
    };
    let target = dot(x, x, lane);
    let ratio = if energy > 0. {
        sqrt(div(target, energy)).clamp(0.875, 1.125)
    } else {
        1.
    };
    let factor = add(1., mul(0.5, add(hfloat(half(ratio)), -1.)));
    let scale_bits = half(mul(s, factor).min(65504.));
    let w = decode(book, u as u32, v as u32, lane);
    let (loss, _) = score(x, w, hfloat(scale_bits), lane);
    let take = !NEG || loss < ld(dst_err, r);
    if take && lane % 2 == 0 {
        *dst_lo.add(idx as usize) = u;
        *dst_hi.add(idx as usize) = v;
        if lane == 0 {
            *dst_s.add(r as usize) = scale_bits ^ (if NEG { 32768 } else { 0 });
            if !NEG {
                *dst_err.add(r as usize) = loss;
            }
        }
    }
}

macro_rules! step {
    ($name:ident,$neg:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u16,
            book: *const u16,
            scale: *const u16,
            lo: *const u16,
            hi: *const u8,
            prev_lo: *const u16,
            prev_hi: *const u8,
            err: *const f32,
            power: *const f32,
            dst_lo: *mut u16,
            dst_hi: *mut u8,
            dst_s: *mut u16,
            dst_err: *mut f32,
        ) {
            second::<$neg>(
                x, book, scale, lo, hi, prev_lo, prev_hi, err, power, dst_lo, dst_hi, dst_s,
                dst_err,
            )
        }
    };
}
step!(trellis_pos, false);
step!(trellis_neg, true);

// Two independent rows per warp. Archive all surviving eight-code paths
// and the four-bit origin state. This lets the back pass skip eight steps.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn trellis_search(
    x: *const u16,
    book: *const u16,
    scale: *const u16,
    lo: *mut u16,
    hi: *mut u8,
) {
    let shared: u32;
    asm!("{{.shared .align 16 .b8 backmem[16384];mov.u32 {p},backmem;}}",p=out(reg32)shared,options(nostack));
    let i = _thread_idx_x();
    let t = _block_idx_x() * _block_dim_x() + i;
    let r = t / 16;
    let state = i % 16;
    let base = i & 16;
    let coef = hfloat(ld(scale, r));
    let mut d = [0.; 8];
    for j in 0..8 {
        d[j] = mul(coef, hfloat(ld(book, j as u32 * 16 + state)));
    }
    let mut cost = if state == 0 { 0. } else { f32::INFINITY };
    for c in 0..16 {
        let mut trace = state << 24;
        for k in 0..8 {
            let v = f32::from_bits((ld(x, r * 128 + c * 8 + k) as u32) << 16);
            let mut best = f32::INFINITY;
            let mut choice = 0;
            macro_rules! relax {
                ($j:literal) => {{
                    let at = base + (state >> 3) + 2 * $j;
                    let prev = f32::from_bits(shuffle(cost.to_bits(), at));
                    let delta = add(v, -d[$j]);
                    let test = add(prev, mul(delta, delta));
                    if test < best {
                        choice = $j;
                    }
                    best = best.min(test);
                }};
            }
            relax!(0);
            relax!(1);
            relax!(2);
            relax!(3);
            relax!(4);
            relax!(5);
            relax!(6);
            relax!(7);
            trace = shuffle(trace, base + (state >> 3) + 2 * choice);
            trace |= (state & 3) << (k * 2) | ((state >> 2) & 1) << (16 + k);

            cost = best;
        }
        asm!("st.shared.u32 [{p}],{v};",p=in(reg32)shared+(c*_block_dim_x()+i)*4,v=in(reg32)trace,options(nostack));
    }
    let mut winner = state;
    for d in [8, 4, 2, 1] {
        let other = (i & 31) ^ d;
        let v = f32::from_bits(shuffle(cost.to_bits(), other));
        let otherstate = shuffle(winner, other);
        if v < cost || (v == cost && otherstate < winner) {
            cost = v;
            winner = otherstate;
        }
    }
    asm!("bar.sync 0;", options(nostack));
    let mut output = 0;
    for j in 0..16 {
        let c = 15 - j;
        let v: u32;
        asm!("ld.shared.u32 {v},[{p}];",p=in(reg32)shared+(c*_block_dim_x()+((i&!15)+winner))*4,v=out(reg32)v,options(nostack));
        if state == c {
            output = v;
        }
        winner = v >> 24;
    }
    *lo.add(t as usize) = output as u16;
    *hi.add(t as usize) = (output >> 16) as u8;
}
