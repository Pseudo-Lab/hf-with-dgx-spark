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
    rows::{bf, combine, each, each2, each4, exchange, finish},
    vector,
};
use core::arch::{asm, nvptx::*};

// The GB10 single-row cuBLAS path rounds once per product plus accumulator.
// Near FP32 underflow a separate product can change the final BF16 bit.
// Ask for FMA explicitly: older ptxas and newer ptxas disagree on whether
// to contract an adjacent mul.rn.f32x2 and add.rn.f32x2.
#[inline(always)]
pub(super) unsafe fn mac<const D: usize>(x: u16, w: u16, s: f32) -> f32 {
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
// Share one reduction between two positions. At each XOR distance the
// lanes choose opposite positions to keep and exchange the other one.
// Both operands belong to the same position and the same two subtrees
// as in combine(). Every lane participates until the final conversion.
// SAFETY: D is 4, 8 or 16. Lane is the warp lane, in 0..32.
#[inline(always)]
pub(super) unsafe fn distribute<const D: usize>(mut a: [f32; D], lane: u32) -> u16 {
    if D == 16 {
        each!(8, i, {
            a[i] = exchange::<16>(a[i], a[i + 8], lane);
        });
    }
    if D >= 8 {
        each4!(4, i, {
            a[i] = if D == 8 {
                exchange::<16>(a[i], a[i + 4], lane)
            } else {
                exchange::<8>(a[i], a[i + 4], lane)
            };
        });
    }
    each2!(2, i, {
        a[i] = if D == 4 {
            exchange::<16>(a[i], a[i + 2], lane)
        } else if D == 8 {
            exchange::<8>(a[i], a[i + 2], lane)
        } else {
            exchange::<4>(a[i], a[i + 2], lane)
        };
    });
    let mut s = if D == 4 {
        exchange::<8>(a[0], a[1], lane)
    } else if D == 8 {
        exchange::<4>(a[0], a[1], lane)
    } else {
        exchange::<2>(a[0], a[1], lane)
    };
    if D == 4 {
        s = combine::<4>(s);
    }
    if D <= 8 {
        s = combine::<2>(s);
    }
    bf(combine::<1>(s))
}

// The first 1024 rows hold two 512-row matrices. Only the first
// half of the shared MLP output receives a SiLU lookup.
#[inline(always)]
unsafe fn write(
    row: u32,
    pos: usize,
    tail: u32,
    val: u16,
    activation: *const u16,
    first: *mut u16,
    second: *mut u16,
) {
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
    if D == 1 {
        data.read::<false, false, true>(row, lane, false, false, visit);
    } else if D == 4 || D == 16 {
        data.read::<false, false, true>(row, lane, false, true, visit);
    } else {
        data.tile(row, lane, WIDE, true, visit);
    }
    if D == 4 || D == 8 || D == 16 {
        let v = distribute(acc, lane);
        let span = 32 / D as u32;
        if lane % span == 0 {
            write(
                row,
                (lane / span) as usize,
                tail,
                v,
                activation,
                first,
                second,
            );
        }
        return;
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

// SAFETY: shared_panel.py provides 1280 * (N / 16) full warps. N is
// 32, 64 or 128. Input is aligned BF16 [N/16,2048,16]. The validated
// weight tables and activation table have gate_kv_d16 storage. Outputs
// are two disjoint BF16 buffers [N,1024] and [N,256].
#[no_mangle]
pub unsafe extern "ptx-kernel" fn linked_gate(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    side: *const u32,
    activation: *const u16,
    first: *mut u16,
    second: *mut u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let warp = t / 32;
    let tiles = _grid_dim_x() * _block_dim_x() / 32 / 1280;
    // Keep 128 adjacent output channels together across the position tiles.
    let tile = (warp >> 7) & (tiles - 1);
    let row = (warp & 127) + ((warp >> 7) / tiles) * 128;
    let data = Data { low, high, side };
    let mut acc = [0.0f32; 16];
    data.read::<false, false, true>(
        row,
        lane,
        false,
        true,
        #[inline(always)]
        |j, w| {
            each4!(4, h, {
                let col = j * 256 + h as u32 * 64 + lane;
                each2!(2, s, {
                    let k = col + s as u32 * 32;
                    let wt = (w[h] >> (16 * s)) as u16;
                    let v = super::int8_panel::wide(x, tile * 16384 + k * 8);
                    each!(8, p, {
                        let a = 2 * p;
                        let (lo, hi) = pair::<16>(v[p], wt, acc[a], acc[a + 1]);
                        acc[a] = lo;
                        acc[a + 1] = hi;
                    });
                });
            });
        },
    );
    let value = distribute::<16>(acc, lane);
    if lane % 2 == 0 {
        write(
            row,
            (tile * 16 + lane / 2) as usize,
            256,
            value,
            activation,
            first,
            second,
        );
    }
}
