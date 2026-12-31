//! W3 decode and wide verification. The vector gather and
//! SiLU epilogue transpose 4x4 patches of BF16 pairs. This keeps each
//! lane's four successive K steps contiguous without changing MMA order.
//!
//! SAFETY: w3.project supplies private 33-word jobs or 65-word jobs from the
//! wide ranked router. Each live row packs its slots before -1 padding.
//! There are 256 experts. Live slots are in
//! 0..8*n and have exactly one writer. Dead lanes may read the initialized
//! row zero. Inputs, the FP16 book and low words are 16-byte aligned,
//! high words 8-byte aligned. The grid assigns M/16 complete warps along
//! X (one, two or four passes), one job along Y. Each block branches uniformly.
//! Column-first uses finite FP16 factors and 16-byte aligned column tiles.

use super::{
    experts::{bf, mma},
    ld, vector,
    w3::{prefetch, Panel},
};
use core::arch::{asm, nvptx::*};

// These aligned words are immutable for every in-flight decode. Reuse
// the existing scale and column loads. Each warp consumes the code bits
// once while many warps share the same activation and route buffers.
#[inline(always)]
unsafe fn codes(
    low: *const u32,
    high: *const u32,
    scale: *const u16,
    tile: u32,
    lane: u32,
    group: u32,
    stride: u32,
) -> [Panel<false, false>; 2] {
    let (x, y, z, w, c): (u32, u32, u32, u32, u64);
    asm!("ld.global.L1::no_allocate.v4.u32 {{{x},{y},{z},{w}}}, [{p}];",
        x=out(reg32)x,y=out(reg32)y,z=out(reg32)z,w=out(reg32)w,
        p=in(reg64)low.add((tile*128 + lane*4) as usize),options(nostack,readonly));
    asm!("ld.global.L1::no_allocate.u64 {c}, [{p}];",
        c=out(reg64)c, p=in(reg64)high.cast::<u64>().add((tile*32+lane) as usize),
        options(nostack,readonly));
    Panel::unpack([x, y, z, w], c, scale, group, stride)
}

// The column-first path reads one aligned 16-byte patch in the same
// order as the activation vectors. Each CTA can retire up to four down-projection
// blocks, reusing the 4 KiB table. All lanes agree on the loop count.
#[inline(always)]
unsafe fn visit<const K: u32, const M: u32, const F: usize, const COLUMN: bool>(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    scale: *const u16,
    column: *const u32,
    shared: u32,
    meta: *const i32,
    e: u32,
    y: *mut u16,
    block: u32,
) {
    let t = block * _block_dim_x() + _thread_idx_x();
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
        let [u, v] = codes(low, high, scale, tile, lane, g, 8 * (K / 128));
        let col = e * K / 2 + i * 64 + l;
        if i == 0 && block == _block_idx_x() {
            asm!("cp.async.wait_group 0; bar.sync 0;", options(nostack));
        }
        macro_rules! issue {
            ($pos:literal) => {{
                let mut xv = [[0u32; 4]; F];
                for z in 0..F {
                    xv[z] = vector(x, at[z] + i * 64 + 4 * l + 16 * $pos);
                }
                let cs = if COLUMN {
                    vector(column, col + 3 * l + 16 * $pos)
                } else {
                    [0; 4]
                };
                macro_rules! step {
                    ($delta:literal) => {{
                        let t = $pos * 4 + $delta;
                        let [a, b, c, d] = if COLUMN {
                            let c0 = cs[$delta as usize];
                            let c1 = cs[$delta as usize + 1];
                            [
                                u.column_first(shared, t, c0),
                                v.column_first(shared, t, c0),
                                u.column_first(shared, t + 1, c1),
                                v.column_first(shared, t + 1, c1),
                            ]
                        } else {
                            let c0 = ld(column, col + 4 * t);
                            let c1 = ld(column, col + 4 * t + 4);
                            [
                                u.values(shared, t, c0),
                                v.values(shared, t, c0),
                                u.values(shared, t + 1, c1),
                                v.values(shared, t + 1, c1),
                            ]
                        };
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
    ($name:ident,$k:literal,$m:literal,$column:literal,$repeat:literal,$broad:literal) => {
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
            let stride = if $broad { 65 } else { 33 };
            let meta = keys.add((_block_idx_y() * stride) as usize);
            let id = ld(meta, 0);
            if !(0..256).contains(&id) {
                return;
            }
            let shared = prefetch(book);
            let mut block = _block_idx_x();
            while block < $m * 2 / _block_dim_x() {
                macro_rules! part {
                    ($f:literal, $p:expr) => {
                        visit::<$k, $m, $f, $column>(
                            x, low, high, scale, column, shared, $p, id as u32, y, block,
                        )
                    };
                }
                if $broad && ld(meta, 33) >= 0 {
                    // Split at six MMA fragments to cap registers on short tails.
                    if ld(meta, 49) >= 0 {
                        part!(8, meta);
                    } else {
                        part!(6, meta);
                    }
                } else if ld(meta, 17) >= 0 {
                    if $column && $k == 512 {
                        // Use only live fragments and read the weight once.
                        if ld(meta, 25) >= 0 {
                            part!(4, meta);
                        } else {
                            part!(3, meta);
                        }
                    } else if $k == 2048 {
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
                if !$repeat {
                    break;
                }
                block += _grid_dim_x();
            }
        }
    };
}
entry!(w3_vector_tiles_up, 2048, 1024, false, false, false);
entry!(w3_vector_tiles_down, 512, 2048, false, false, false);
entry!(w3_column_tiles_up, 2048, 1024, true, false, false);
entry!(w3_column_tiles_down, 512, 2048, true, true, false);

// The same 64 warp visits span 1024 outputs per job in two passes.
// Keep the per-block codebook live across both visits. No grid-wide state.
entry!(w3_reuse_tiles_up, 2048, 1024, true, true, false);

// Four warps per CTA. For 64-slot jobs reuse the dictionary across
// two up passes (1024 outputs) or four down passes (2048 outputs).
entry!(w3_broad_tiles_up, 2048, 1024, true, true, true);
entry!(w3_broad_tiles_down, 512, 2048, true, true, true);
