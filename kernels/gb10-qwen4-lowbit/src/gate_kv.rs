//! Ordered BF16 projections for the shared MLP and the sparse attention index.
//!
//! SAFETY: gate_kv.py supplies one warp per output row. The launch has
//! exactly 1280 (gate, up, router), 1152 (K, V, index K) or 1664 rows
//! (K, V, index Q and K). Each warp reads one 2048-element exponent tile.
//! D = 1 uses a single BF16 input. Other inputs store groups of 2 or
//! 8 positions at each column, zero padded and aligned to 4 or 16 bytes.
//! The first destination has D * 1024 elements. The second holds all
//! remaining rows. Only the MLP reads the 65536-element SiLU table.
use super::{
    exponent::Data,
    ld,
    rows::{combine, each, each2, each4, finish},
    vector,
};
use core::arch::{asm, nvptx::*};

// The GB10 single-row cuBLAS path rounds once per product plus accumulator.
// Near FP32 underflow a separate product can change the final BF16 bit.
// Ask for FMA explicitly: older ptxas and newer ptxas disagree on whether
// to contract an adjacent mul.rn.f32x2 and add.rn.f32x2.
#[inline(always)]
unsafe fn mac<const D: usize>(x: u16, w: u16, s: f32) -> f32 {
    let value: f32;
    if D != 1 && D != 14 {
        asm!("fma.rn.f32.bf16 {z},{x},{w},{s};",
            x=in(reg16)x,w=in(reg16)w,s=in(reg32)s,z=out(reg32)value,
            options(pure,nomem,nostack));
    } else {
        // Explicit FP32 operands are useful at selected register counts.
        let a = f32::from_bits((x as u32) << 16);
        let b = f32::from_bits((w as u32) << 16);
        asm!("fma.rn.f32 {z},{x},{w},{s};",
            x=in(reg32)a,w=in(reg32)b,s=in(reg32)s,z=out(reg32)value,
            options(pure,nomem,nostack));
    }
    value
}
#[inline(always)]
unsafe fn pair<const D: usize>(x: u32, w: u16, s: f32, t: f32) -> (f32, f32) {
    (mac::<D>(x as u16, w, s), mac::<D>((x >> 16) as u16, w, t))
}
#[inline(always)]
unsafe fn project<const D: usize, const WIDE: bool, const VECTOR: bool>(
    x: *const u32,
    data: Data,
    activation: *const u16,
    first: *mut u16,
    second: *mut u16,
) {
    const K: u32 = 2048;
    let thread = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let row = thread / 32;
    let lane = thread % 32;
    let tail = _grid_dim_x() * _block_dim_x() / 32 - 1024;
    let mut acc = [0.0f32; D];
    let visit = |j: u32, w: [u32; 4]| {
        each4!(4, t, {
            let a = w[t] as u16;
            let b = (w[t] >> 16) as u16;
            let col = j * 256 + t as u32 * 64 + lane;
            if D == 1 {
                let p = ld(x as *const u16, col);
                let q = ld(x as *const u16, col + 32);
                acc[0] = mac::<D>(p, a, acc[0]);
                acc[0] = mac::<D>(q, b, acc[0]);
            } else {
                each2!(D.div_ceil(8), stripe, {
                    let origin = stripe as u32 * K * 4 + col * 4;
                    let u = if VECTOR { vector(x, origin) } else { [0; 4] };
                    let v = if VECTOR {
                        vector(x, origin + 128)
                    } else {
                        [0; 4]
                    };
                    each4!(4, i, {
                        let r = stripe * 4 + i;
                        if 2 * r < D {
                            let index = col + r as u32 * K;
                            let p = if VECTOR { u[i] } else { ld(x, index) };
                            let q = if VECTOR { v[i] } else { ld(x, index + 32) };
                            let (m, n) = pair::<D>(p, a, acc[2 * r], acc[2 * r + 1]);
                            (acc[2 * r], acc[2 * r + 1]) = pair::<D>(q, b, m, n);
                        }
                    });
                });
            }
        });
    };
    if D == 1 || D == 16 {
        // Compute nibble offsets without a serial prefix scan. Read
        // literal exponents only when the escape is consumed.
        data.read::<false, false, true>(row, lane, false, false, visit);
    } else if D == 4 {
        data.read::<false, false, true>(row, lane, false, true, visit);
    } else {
        data.tile(row, lane, WIDE, true, visit);
    }
    each!(D.min(8), i, {
        each2!(D.div_ceil(8), stripe, {
            let pos = stripe * 8 + i;
            if pos < D {
                let val = finish(combine::<16>(acc[pos]));
                if lane == 0 {
                    if row < 1024 {
                        let out = if tail == 256 && row < 512 {
                            ld(activation, val as u32)
                        } else {
                            val
                        };
                        *first.add(pos * 1024 + row as usize) = out;
                    } else {
                        *second.add(pos * tail as usize + (row - 1024) as usize) = val;
                    }
                }
            }
        });
    });
}
macro_rules! kernel {
    ($name:ident,$d:literal,$wide:literal,$vector:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            activation: *const u16,
            first: *mut u16,
            second: *mut u16,
        ) {
            project::<$d, $wide, $vector>(x, Data { low, high, side }, activation, first, second);
        }
    };
}
kernel!(gate_kv_d1, 1, false, false);
kernel!(gate_kv_d2, 2, true, false);
kernel!(gate_kv_d4, 4, false, true);
kernel!(gate_kv_d6, 6, false, true);
kernel!(gate_kv_d8, 8, false, true);
kernel!(gate_kv_d10, 10, false, true);
kernel!(gate_kv_d12, 12, false, true);
kernel!(gate_kv_d14, 14, false, true);
kernel!(gate_kv_d16, 16, false, true);
