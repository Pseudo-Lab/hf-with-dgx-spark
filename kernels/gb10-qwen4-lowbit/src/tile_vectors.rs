//! W3 decode with 17..128 independent requests. The vector gather and
//! SiLU epilogue transpose 4x4 patches of BF16 pairs. This keeps each
//! lane's four successive K steps contiguous without changing MMA order.
//!
//! SAFETY: w3.project supplies private 33-word jobs from gather_tiles,
//! including compacted jobs. There are 256 experts. Live slots are in
//! 0..8*n and have exactly one writer. Dead lanes may read the initialized
//! row zero. Inputs, the FP16 book and low words are 16-byte aligned,
//! high words 8-byte aligned. The grid assigns M/16 complete warps along
//! X, one job along Y, and every thread in a block takes the same branch.

use super::{
    experts::{bf, mma},
    ld, vector,
    w3::{prefetch, Panel},
};
use core::arch::{asm, nvptx::*};

// One CTA per sorted tile. Screen slots uniformly before prefetching.
#[inline(always)]
unsafe fn visit<const K: u32, const M: u32, const F: usize>(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    scale: *const u16,
    column: *const u32,
    shared: u32,
    meta: *const i32,
    e: u32,
    y: *mut u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t & 31;
    let row = t / 32 * 16 + lane / 4;
    let l = lane & 3;
    let mut at = [0u32; F];
    let mut acc = [[0.0f32; 4]; F];
    for z in 0..F {
        let slot = ld(meta, 1 + (lane / 4) + 8 * z as u32).max(0) as u32;
        at[z] = (if K == 2048 { slot / 8 } else { slot }) * (K / 2);
    }
    for i in 0..K / 128 {
        let g = (e * M + row) * (K / 128) + i;
        let tile = (e * M + row) / 16 * (K / 128) + i;
        let [u, v] = Panel::<false, false>::load(low, high, scale, tile, lane, g, 8 * (K / 128));
        let col = e * K / 2 + i * 64 + l;
        if i == 0 {
            asm!("cp.async.wait_group 0; bar.sync 0;", options(nostack));
        }
        macro_rules! issue {
            ($pos:literal) => {{
                let mut xv = [[0u32; 4]; F];
                for z in 0..F {
                    xv[z] = vector(x, at[z] + i * 64 + 4 * l + 16 * $pos);
                }
                macro_rules! step {
                    ($delta:literal) => {{
                        let t = $pos * 4 + $delta;
                        let c0 = ld(column, col + 4 * t);
                        let c1 = ld(column, col + 4 * t + 4);
                        let a = u.values(shared, t, c0);
                        let b = v.values(shared, t, c0);
                        let c = u.values(shared, t + 1, c1);
                        let d = v.values(shared, t + 1, c1);
                        for z in 0..F {
                            acc[z] = mma(
                                [a, b, c, d],
                                xv[z][$delta as usize],
                                xv[z][$delta as usize + 1],
                                acc[z],
                            );
                        }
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
    for z in 0..F {
        for i in 0..2 {
            let slot = ld(meta, 1 + 8 * z as u32 + l * 2 + i);
            if slot >= 0 {
                let off = (slot as u32 * M + row) as usize;
                *y.add(off) = bf(acc[z][i as usize]);
                *y.add(off + 8) = bf(acc[z][2 + i as usize]);
            }
        }
    }
}
macro_rules! entry {
    ($name:ident,$k:literal,$m:literal) => {
        /// # Safety
        /// See module safety contract for packed inputs and output slots.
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
            let meta = keys.add((_block_idx_y() * 33) as usize);
            let id = ld(meta, 0);
            if !(0..256).contains(&id) {
                return;
            }
            let shared = prefetch(book);
            macro_rules! part {
                ($f:literal,$p:expr) => {
                    visit::<$k, $m, $f>(x, low, high, scale, column, shared, $p, id as u32, y)
                };
            }
            if ld(meta, 17) >= 0 {
                // Share a weight load across four fragments on the up
                // projection. Limit live accumulators on the shorter K.
                if $k == 2048 {
                    part!(4, meta);
                } else {
                    part!(2, meta);
                    part!(2, meta.add(16));
                }
            } else if ld(meta, 9) >= 0 {
                part!(2, meta);
            } else {
                part!(1, meta);
            }
        }
    };
}
entry!(w3_vector_tiles_up, 2048, 1024);
entry!(w3_vector_tiles_down, 512, 2048);
