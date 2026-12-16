//! Replicate a warp's MMA accumulator, keeping each 16-wide K step
//! in order. Each output slot belongs to exactly one group. Unused
//! lanes may read row zero but never write an output. Even with a
//! mask, row zero is initialized by the dense input and _activate.
use super::{
    experts::{bf, mma},
    exponent::Data,
    ld,
};
use core::arch::nvptx::*;

#[inline(always)]
unsafe fn tile<const K: u32, const M: u32, const F: usize, const WIDE: bool>(
    x: *const u32,
    data: Data,
    e: u32,
    meta: *const i32,
    y: *mut u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let r = t / 32;
    let row = lane / 4;
    let l = lane % 4;
    let mut at = [0u32; F];
    let mut acc = [[0.0f32; 4]; F];
    for u in 0..F {
        let slot = ld(meta, 1 + row + 8 * u as u32).max(0) as u32;
        at[u] = (if K == 2048 { slot / 8 } else { slot }) * (K / 2);
    }
    for i in 0..K / 128 {
        let g = (e * (M / 16) + r) * (K / 128) + i;
        data.tile(g, lane, WIDE, true, |j, w| {
            for u in 0..F {
                let index = at[u] + i * 64 + j * 8 + l;
                acc[u] = mma(w, ld(x, index), ld(x, index + 4), acc[u]);
            }
        });
    }
    for u in 0..F {
        for k in 0..2 {
            let s = ld(meta, 1 + 8 * u as u32 + l * 2 + k);
            if s >= 0 {
                let base = (s as u32 * M + r * 16 + row) as usize;
                *y.add(base) = bf(acc[u][k as usize]);
                *y.add(base + 8) = bf(acc[u][k as usize + 2]);
            }
        }
    }
}

#[inline(always)]
unsafe fn apply<const K: u32, const M: u32, const WIDE: bool>(
    x: *const u32,
    data: Data,
    labels: *const i32,
    y: *mut u16,
) {
    let meta = labels.add((_block_idx_y() * 33) as usize);
    let id = ld(meta, 0);
    if !(0..256).contains(&id) {
        return;
    }
    let e = id as u32;
    // Each branch is uniform for this job. A 9..16 slot job only
    // needs two fragments. The 1..8 path reads both halves as usual.
    if ld(meta, 17) >= 0 {
        tile::<K, M, 4, WIDE>(x, data, e, meta, y);
    } else if ld(meta, 9) >= 0 {
        tile::<K, M, 2, WIDE>(x, data, e, meta, y);
    } else {
        tile::<K, M, 1, true>(x, data, e, meta, y);
    }
}

macro_rules! projection {
    ($name:ident,$k:literal,$m:literal,$wide:literal) => {
        /// # Safety
        /// Exactly M/16 warps on the X axis and one Y row per route
        /// label. Contiguous internal buffers and indices must come
        /// from the lossless exponent table and gather_tiles variants.
        /// The output may not alias the inputs.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            keys: *const i32,
            y: *mut u16,
        ) {
            apply::<$k, $m, $wide>(x, Data { low, high, side }, keys, y);
        }
    };
}

projection!(tiled_up, 2048, 1024, false);
projection!(tiled_down, 512, 2048, true);
