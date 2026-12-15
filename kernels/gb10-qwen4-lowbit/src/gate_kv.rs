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

// Keep multiplication and addition separate as in the GB10 verifier.
#[inline(always)]
unsafe fn add_products(a: f32, b: f32, w: f32, s: f32, t: f32) -> (f32, f32) {
    let c: f32;
    let d: f32;
    asm!("{{ .reg .b64 x, y, z, rs;",
            "mov.b64 x, {{{a},{b}}};",
            "mov.b64 y, {{{w},{w}}};",
            "mov.b64 z, {{{s},{t}}};",
            "mul.rn.f32x2 rs,x,y;", "add.rn.f32x2 rs,rs,z;",
            "mov.b64 {{{c},{d}}}, rs; }}",
            c=out(reg32)c,d=out(reg32)d,a=in(reg32)a,b=in(reg32)b,w=in(reg32)w,s=in(reg32)s,t=in(reg32)t,options(nomem,nostack,pure));
    (c, d)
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
    data.tile(row, lane, WIDE, true, |j, w| {
        each4!(4, t, {
            let a = f32::from_bits(w[t] << 16);
            let b = f32::from_bits(w[t] & 0xffff0000);
            let col = j * 256 + t as u32 * 64 + lane;
            if D == 1 {
                let p = f32::from_bits((ld(x as *const u16, col) as u32) << 16);
                let q = f32::from_bits((ld(x as *const u16, col + 32) as u32) << 16);
                acc[0] += p * a;
                acc[0] += q * b;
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
                            let (m, n) = add_products(
                                f32::from_bits(p << 16),
                                f32::from_bits(p & 0xffff0000),
                                a,
                                acc[2 * r],
                                acc[2 * r + 1],
                            );
                            (acc[2 * r], acc[2 * r + 1]) = add_products(
                                f32::from_bits(q << 16),
                                f32::from_bits(q & 0xffff0000),
                                b,
                                m,
                                n,
                            );
                        }
                    });
                });
            }
        });
    });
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
