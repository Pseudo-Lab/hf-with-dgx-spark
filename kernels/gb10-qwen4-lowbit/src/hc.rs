//! Low-rank residual mixer. Never combine adjacent K192 partials.
use super::{
    experts::{bf, mma, pair},
    int8_panel::decode,
    ld,
    rows::scale16,
};
use core::arch::nvptx::*;

#[inline(always)]
unsafe fn tiles<const K: u32, const M: u32, const D: usize, const WIDE: bool, const I8: bool>(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    tags: *const i32,
    side: *const u32,
    scale: *const u16,
    out: *mut u16,
    active: u32,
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
                let index = g * 16 + row;
                // Both formats already share the 16 x 128 fragment order.
                // Null pointers to absent planes are never read.
                let (a0, a1, tag, tag1, h0, h1) = if I8 {
                    (
                        scale16(ld(scale, index)),
                        scale16(ld(scale, index + 8)),
                        0,
                        0,
                        0,
                        0,
                    )
                } else {
                    let h = g * 256 + (chunk % 4) * 64 + lane;
                    (
                        0.,
                        0.,
                        ld(tags, index),
                        ld(tags, index + 8),
                        ld(high, h),
                        ld(high, h + 32),
                    )
                };
                for k in 0..2 {
                    let s = (chunk % 4) * 2 + k;
                    let pos = g * 512 + s * 64 + lane;
                    let wa = ld(low, pos);
                    let wb = ld(low, pos + 32);
                    let (a, b) = if I8 {
                        // Signed bytes times a positive FP16 scale, rounded to BF16 before MMA.
                        (
                            [decode(wa, 0, a0), decode(wa, 16, a0)],
                            [decode(wb, 0, a1), decode(wb, 16, a1)],
                        )
                    } else {
                        (
                            pair(wa, h0 >> (k * 16), tag, side, s * 4 + l),
                            pair(wb, h1 >> (k * 16), tag1, side, s * 4 + l),
                        )
                    };
                    for d in 0..D {
                        // Keep all 32 lanes participating. Inactive rows reuse
                        // a valid input row and never reach a store.
                        let slot = tile + 8 * d as u32 + row;
                        let source = if D <= 2 { slot.min(active - 1) } else { slot };
                        let f = source * (K / 2) + chunk * 16 + k * 8 + l;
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
            if D <= 2 && 8 * d as u32 + 2 * l + half >= active {
                continue;
            }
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
            tiles::<$k, $m, $d, $wide, false>(
                x,
                low,
                high,
                tags,
                side,
                core::ptr::null(),
                out,
                8 * $d,
            );
        }
    };
}

entry!(mixer_down32, 8192, 256, 4, true);
entry!(mixer_down64, 8192, 256, 8, true);
entry!(mixer_down128, 8192, 256, 16, false);
entry!(mixer_up32, 256, 8192, 4, true);
entry!(mixer_up64, 256, 8192, 8, true);

// SAFETY: the host checks both contiguous planes, warp geometry and 17..128
// input rows padded to a power of two. Each warp writes 16 channels, times
// 8*D slots. Up128 uses two disjoint grid rows, one per group of 64 slots.
macro_rules! signed_entry {
    ($name:ident,$k:literal,$m:literal,$d:literal,$wide:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            scale: *const u16,
            out: *mut u16,
        ) {
            use core::ptr::null;
            tiles::<$k, $m, $d, $wide, true>(x, low, null(), null(), null(), scale, out, 8 * $d);
        }
    };
}
signed_entry!(mixer_i8_down32, 8192, 256, 4, true);
signed_entry!(mixer_i8_down64, 8192, 256, 8, true);
signed_entry!(mixer_i8_down128, 8192, 256, 16, false);
signed_entry!(mixer_i8_up32, 256, 8192, 4, true);
signed_entry!(mixer_i8_up64, 256, 8192, 8, true);

// SAFETY: Supplied rows are in 1..=8 or 9..=16 and the input and
// output contain exactly that many rows. The earlier 32/64/128
// entries still use complete, power-of-two tiles. Every warp issues
// the same ordered MMA instructions even across a short tail.
macro_rules! short_entry {
    ($name:ident,$signed:ident,$k:literal,$m:literal,$d:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            tags: *const i32,
            side: *const u32,
            out: *mut u16,
            rows: u64,
        ) {
            if rows == 0 || rows > 8 * $d {
                return;
            }
            tiles::<$k, $m, $d, true, false>(
                x,
                low,
                high,
                tags,
                side,
                core::ptr::null(),
                out,
                rows as u32,
            );
        }
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $signed(
            x: *const u32,
            low: *const u32,
            scale: *const u16,
            out: *mut u16,
            rows: u64,
        ) {
            if rows == 0 || rows > 8 * $d {
                return;
            }
            use core::ptr::null;
            tiles::<$k, $m, $d, true, true>(
                x,
                low,
                null(),
                null(),
                null(),
                scale,
                out,
                rows as u32,
            );
        }
    };
}
short_entry!(mixer_down8, mixer_i8_down8, 8192, 256, 1);
short_entry!(mixer_up8, mixer_i8_up8, 256, 8192, 1);
short_entry!(mixer_down16, mixer_i8_down16, 8192, 256, 2);
short_entry!(mixer_up16, mixer_i8_up16, 256, 8192, 2);
