//! Replicate a warp's MMA accumulator, keeping each 16-wide K step
//! in order. Each output slot belongs to exactly one group. Unused
//! lanes may read row zero but never write an output. Even with a
//! mask, row zero is initialized by the dense input and _activate.
use super::{
    experts::{bf, mma},
    exponent::Data,
    ld,
    prefill::{Packed, Reader},
};
use core::arch::nvptx::*;

// The exponent path keeps the wide load for one fragment on both axes.
#[derive(Copy, Clone)]
struct Exponent<const WIDE: bool>(Data);

impl<const WIDE: bool> Reader for Exponent<WIDE> {
    #[inline(always)]
    unsafe fn visit<const K: u32, const M: u32, const F: usize, const MED: bool>(
        self,
        _shared: u32,
        g: u32,
        lane: u32,
        issue: impl FnMut(u32, [u32; 4]),
    ) {
        self.0.tile(g, lane, WIDE || F == 1, true, issue);
    }
}

#[inline(always)]
pub(super) unsafe fn tile<const K: u32, const M: u32, const F: usize>(
    x: *const u32,
    data: impl Reader,
    shared: u32,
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
        data.visit::<K, M, F, false>(shared, g, lane, |j, w| {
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
unsafe fn apply<const K: u32, const M: u32>(
    x: *const u32,
    data: impl Reader,
    labels: *const i32,
    y: *mut u16,
) {
    let meta = labels.add((_block_idx_y() * 33) as usize);
    let id = ld(meta, 0);
    if !(0..256).contains(&id) {
        return;
    }
    fragments::<K, M>(x, data, id as u32, meta, y);
}

// Keep only one MMA fragment live, even for a long job. The shared
// dictionary stays resident. A 9..32 route job reads the weight panel
// again, so the trade-off depends on the actual routing distribution.
// Each group of eight writes disjoint slots using the original K order.
#[inline(always)]
unsafe fn rolling<const K: u32, const M: u32>(
    x: *const u32,
    data: impl Reader,
    labels: *const i32,
    y: *mut u16,
) {
    let meta = labels.add((_block_idx_y() * 33) as usize);
    let id = ld(meta, 0);
    if !(0..256).contains(&id) {
        return;
    }
    let shared = data.prepare();
    let mut offset = 0u32;
    loop {
        // tile reads only the eight slot indices at offsets 1..=8,
        // never the word preceding this fragment.
        tile::<K, M, 1>(x, data, shared, id as u32, meta.add(offset as usize), y);
        offset += 8;
        if offset == 32 || ld(meta, offset + 1) < 0 {
            break;
        }
    }
}

// A sparse W3 job amortizes one pair conversion over all the loops
// in this block. Larger jobs retain the compact book and the 1/2/4
// fragment path. Each predicate depends only on this block's job.
// The same private contiguous prefix, padding and grid as compressed!.
#[inline(always)]
unsafe fn selective<const K: u32, const M: u32>(
    x: *const u32,
    data: Packed<false, false, true>,
    labels: *const i32,
    y: *mut u16,
) {
    let meta = labels.add((_block_idx_y() * 33) as usize);
    let id = ld(meta, 0);
    if !(0..256).contains(&id) {
        return;
    }
    let e = id as u32;
    if ld(meta, if K == 2048 { 5 } else { 4 }) < 0 {
        let shared = data.prepare();
        tile::<K, M, 1>(x, data, shared, e, meta, y);
    } else {
        let small = Packed::<false, false> {
            low: data.low,
            high: data.high,
            scale: data.scale,
            column: data.column,
            book: data.book,
        };
        fragments::<K, M>(x, small, e, meta, y);
    }
}

#[inline(always)]
pub(super) unsafe fn fragments<const K: u32, const M: u32>(
    x: *const u32,
    data: impl Reader,
    e: u32,
    meta: *const i32,
    y: *mut u16,
) {
    let shared = data.prepare();
    // Each branch is uniform for this job. A 9..16 slot job only
    // needs two fragments. The 1..8 path reads both halves as usual.
    if ld(meta, 17) >= 0 {
        tile::<K, M, 4>(x, data, shared, e, meta, y);
    } else if ld(meta, 9) >= 0 {
        tile::<K, M, 2>(x, data, shared, e, meta, y);
    } else {
        tile::<K, M, 1>(x, data, shared, e, meta, y);
    }
}

// Load each paired BF16 expert tile once for up to four MMA fragments.
#[derive(Clone, Copy)]
struct VectorPairs(Data);

impl Reader for VectorPairs {
    #[inline(always)]
    unsafe fn visit<const K: u32, const M: u32, const F: usize, const MED: bool>(
        self,
        _shared: u32,
        g: u32,
        lane: u32,
        issue: impl FnMut(u32, [u32; 4]),
    ) {
        // A single fragment can keep both K64 halves in flight. Keeping
        // the inner loop on larger jobs bounds register pressure.
        self.0
            .read::<true, true, false>(g, lane, F == 1, true, issue);
    }
}

macro_rules! projection {
    ($name:ident,$k:literal,$m:literal,$reader:expr) => {
        /// # Safety
        /// Exactly M/16 warps on the X axis and one Y row per route
        /// label. Contiguous internal buffers and indices must come
        /// from the lossless exponent table and gather_tiles variants.
        /// Paired vector planes use 16-byte low and 8-byte high alignment.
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
            apply::<$k, $m>(x, ($reader)(Data { low, high, side }), keys, y);
        }
    };
}

projection!(tiled_up, 2048, 1024, Exponent::<false>);
projection!(tiled_down, 512, 2048, Exponent::<true>);
projection!(vzip_tiled_up, 2048, 1024, VectorPairs);
projection!(vzip_tiled_down, 512, 2048, VectorPairs);

// SAFETY: each job is a private gather_tiles row with one expert ID
// and 32 route indices, padded with -1. Grid Y is the number of routed
// positions. X and Y are disjoint, exactly M/16 complete warps per job.
// All formats have E=256 here. W2 never reads high. P4 reads low/book
// only. Stage the shared table once in the uniform live-job branch.
macro_rules! compressed {
    ($name:ident, $format:literal, $k:literal, $m:literal, $func:ident, $planar:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            scale: *const u16,
            column: *const u32,
            book: *const u32,
            keys: *const i32,
            y: *mut u16,
        ) {
            let data = Packed::<{ $format == 4 }, { $format == 2 }, $planar> {
                low,
                high,
                scale,
                column,
                book,
            };
            $func::<$k, $m>(x, data, keys, y);
        }
    };
}

compressed!(w3_roll_tiles_up, 3, 2048, 1024, rolling, false);
compressed!(w3_roll_tiles_down, 3, 512, 2048, rolling, false);
compressed!(w3_roll_fp32_tiles_up, 3, 2048, 1024, rolling, true);
compressed!(w3_roll_fp32_tiles_down, 3, 512, 2048, rolling, true);
compressed!(w2_tiles_up, 2, 2048, 1024, apply, false);
compressed!(w2_tiles_down, 2, 512, 2048, apply, false);
compressed!(w3_tiles_up, 3, 2048, 1024, apply, false);
compressed!(w3_planar_tiles_up, 3, 2048, 1024, selective, true);
compressed!(w3_tiles_down, 3, 512, 2048, apply, false);
compressed!(w3_planar_tiles_down, 3, 512, 2048, selective, true);
compressed!(p4_tiles_up, 4, 2048, 1024, apply, false);
compressed!(p4_tiles_down, 4, 512, 2048, apply, false);

// A GB10 verifier can have hundreds of consecutive slots for one
// expert. Decode a tile once for up to eight fragments. Preserve the
// K-step order and scatter every result into its original token slot.
macro_rules! broad_projection {
    ($name:ident,$k:literal,$m:literal) => {
        /// # Safety
        /// Unpaired BF16 exponent planes. Launch M/16 warps along X
        /// and one CTA row per private broad_jobs entry. The entry has
        /// one expert ID followed by 64 slot indices and -1 padding.
        /// Live slots must form a permutation. The output cannot alias
        /// any input buffer.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            keys: *const i32,
            y: *mut u16,
        ) {
            let meta = keys.add((65 * _block_idx_y()) as usize);
            let e = ld(meta, 0);
            if !(0..256).contains(&e) {
                return;
            }
            let data = Exponent::<false>(Data { low, high, side });
            if ld(meta, 33) >= 0 {
                tile::<$k, $m, 8>(x, data, 0, e as u32, meta, y);
            } else {
                fragments::<$k, $m>(x, data, e as u32, meta, y);
            }
        }
    };
}
broad_projection!(broad_up, 2048, 1024);
broad_projection!(broad_down, 512, 2048);

// Wide verification uses all 32 live or sentinel slots in one job.
// Only activations are permuted. Use independent loads for rare
// literal exponents and visit all K16 fragments in their original order.
#[inline(always)]
unsafe fn vector_tile<const K: u32, const M: u32, const F: usize>(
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
    let mut values = [[0u32; 4]; F];
    for i in 0..K / 128 {
        let g = (e * (M / 16) + r) * (K / 128) + i;
        data.tile(g, lane, F == 1, false, |j, w| {
            for u in 0..F {
                // In each 32-element stripe, move the low two lane
                // bits above the two pair bits in the address. The
                // next K16 step uses the second half of the same load.
                if j & 1 == 0 {
                    values[u] = super::vector(x, at[u] + i * 64 + j * 8 + 4 * l);
                }
                let pos = 2 * (j & 1) as usize;
                acc[u] = mma(w, values[u][pos], values[u][pos + 1], acc[u]);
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
unsafe fn vector_group<const K: u32, const M: u32>(
    x: *const u32,
    data: Data,
    keys: *const i32,
    y: *mut u16,
) {
    let meta = keys.add((_block_idx_y() * 33) as usize);
    let id = ld(meta, 0) as u32;
    if id >= 256 {
        return;
    }
    if ld(meta, 17) >= 0 {
        vector_tile::<K, M, 4>(x, data, id, meta, y)
    } else if ld(meta, 9) >= 0 {
        vector_tile::<K, M, 2>(x, data, id, meta, y)
    } else {
        vector_tile::<K, M, 1>(x, data, id, meta, y)
    }
}

macro_rules! vector_input {
    ($name:ident,$k:literal,$m:literal) => {
        /// One warp per 16 output rows of the private 32-slot plan.
        ///
        /// # Safety
        /// Launch M/(16*2) blocks of 64 threads in X and one block
        /// in Y per initialized 33-word job. Weights use the scalar
        /// lossless layout. The 16-byte aligned activation uses the
        /// same permutation as the rank planner and vector SiLU.
        /// Each nonnegative slot in the dense job prefix is in range
        /// and occurs exactly once. No input may alias the output.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            keys: *const i32,
            y: *mut u16,
        ) {
            vector_group::<$k, $m>(x, Data { low, high, side }, keys, y)
        }
    };
}
vector_input!(vector_tiled_up, 2048, 1024);
vector_input!(vector_tiled_down, 512, 2048);
