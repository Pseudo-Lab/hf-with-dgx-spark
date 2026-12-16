//! Low-rank residual mixer. Never combine adjacent K192 partials.
use super::{
    experts::{bf, mma, pair},
    ld,
};
use core::arch::nvptx::*;

#[inline(always)]
unsafe fn tiles<const K: u32, const M: u32, const D: usize, const WIDE: bool>(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    tags: *const i32,
    side: *const u32,
    out: *mut u16,
) {
    let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = tid % 32;
    let r = tid / 32;
    let row = lane / 4;
    let l = lane % 4;
    // Split the up-projection at 64 rows to bound register pressure.
    let p = if K == 8192 { _block_idx_y() } else { 0 };
    let tile = if K == 256 {
        _block_idx_y() * 8 * D as u32
    } else {
        0
    };
    let slots = if K == 8192 { 43 } else { 1 };
    let count = if K == 8192 { 6 } else { 8 };
    let mut acc = [[0f32; 4]; D];
    macro_rules! step {
        ($j:expr) => {{
            let chunk = p * count + $j;
            if chunk < K / 32 {
                let g = r * (K / 128) + chunk / 4;
                let tag = ld(tags, g * 16 + row);
                let tag1 = ld(tags, g * 16 + row + 8);
                let h = g * 256 + (chunk % 4) * 64 + lane;
                let h0 = ld(high, h);
                let h1 = ld(high, h + 32);
                for k in 0..2 {
                    let s = (chunk % 4) * 2 + k;
                    let pos = g * 512 + s * 64 + lane;
                    let a = pair(ld(low, pos), h0 >> (k * 16), tag, side, s * 4 + l);
                    let b = pair(ld(low, pos + 32), h1 >> (k * 16), tag1, side, s * 4 + l);
                    for d in 0..D {
                        let f = (tile + 8 * d as u32 + row) * (K / 2) + chunk * 16 + k * 8 + l;
                        acc[d] = mma([a[0], b[0], a[1], b[1]], ld(x, f), ld(x, f + 4), acc[d]);
                    }
                }
            } else {
                // Match the reference's final two zero-filled chunks.
                for d in 0..D {
                    for _ in 0..2 {
                        acc[d] = mma([0; 4], 0, 0, acc[d]);
                    }
                }
            }
        }};
    }
    if WIDE {
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        step!(4);
        step!(5);
        if K == 256 {
            step!(6);
            step!(7);
        }
    } else {
        for j in 0..count {
            step!(j);
        }
    }
    for d in 0..D {
        for half in 0..2 {
            let address =
                (((tile + 8 * d as u32 + 2 * l + half) * slots + p) * M + r * 16 + row) as usize;
            *out.add(address) = bf(acc[d][half as usize]);
            *out.add(address + 8) = bf(acc[d][2 + half as usize]);
        }
    }
}

macro_rules! entry {
    ($name:ident,$k:literal,$m:literal,$d:literal,$wide:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            tags: *const i32,
            side: *const u32,
            out: *mut u16,
        ) {
            tiles::<$k, $m, $d, $wide>(x, low, high, tags, side, out);
        }
    };
}

entry!(mixer_down32, 8192, 256, 4, true);
entry!(mixer_down64, 8192, 256, 8, true);
entry!(mixer_down128, 8192, 256, 16, false);
entry!(mixer_up32, 256, 8192, 4, true);
entry!(mixer_up64, 256, 8192, 8, true);
