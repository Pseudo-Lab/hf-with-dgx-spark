//! Per-expert W3/P4 selection. Remap a routed expert exactly once per
//! block, independent of the input and output row permutation. Route IDs
//! never index outside the original 256-entry table. The storage index
//! selects either the W3 prefix or P4 prefix, both contiguous.
//!
//! SAFETY: mixed.py checks all pointer layouts, widths and current device.
//! Only internal schedules own the rows of each live job. Grid X covers
//! M/16 whole warps per stripe; every thread in a CTA selects the same dictionary
//! before the first shared-memory barrier. Each projection has <=256
//! experts, and the route table and dictionaries are immutable in use.
use super::{
    experts::{bf, mma},
    ld,
    prefill::{self, Packed, Reader},
    tiled,
};
use core::arch::nvptx::*;

// The sorted prefill still needs the original expert number to obtain
// offsets (and a prompt number for grouped inputs). Only its weight
// address changes. A 16x128 tile never straddles an expert boundary.
#[derive(Copy, Clone)]
struct Local<R: Reader> {
    data: R,
    index: u32,
}

impl<R: Reader> Reader for Local<R> {
    #[inline(always)]
    unsafe fn prepare(self) -> u32 {
        self.data.prepare()
    }

    #[inline(always)]
    unsafe fn visit<const K: u32, const M: u32, const W: usize, const MED: bool>(
        self,
        shared: u32,
        g: u32,
        lane: u32,
        issue: impl FnMut(u32, [u32; 4]),
    ) {
        let panels = (M / 16) * (K / 128);
        let physical = self.index * panels + g % panels;
        self.data
            .visit::<K, M, W, MED>(shared, physical, lane, issue)
    }
}

// mode 0 = ordinary generation, 1 = 8-slot jobs, 2 = 32-slot jobs.
// Unsorted activations hold one row per token on the up path, eight
// on the down path. A direct route only needs the first MMA column.
#[inline(always)]
unsafe fn decode<const K: u32, const M: u32>(
    x: *const u32,
    data: impl Reader,
    expert: u32,
    keys: *const i32,
    y: *mut u16,
    mode: u32,
) {
    if mode == 1 {
        let shared = data.prepare();
        tiled::tile::<K, M, 1>(x, data, shared, expert, keys, y);
    } else {
        let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
        let lane = t % 32;
        let r = t / 32;
        let l = lane % 4;
        let slot = _block_idx_y();
        let first = (if K == 2048 { slot / 8 } else { slot }) * (K / 2);
        let shared = data.prepare();
        let mut acc = [0.0f32; 4];
        for i in 0..K / 128 {
            let g = (expert * (M / 16) + r) * (K / 128) + i;
            data.visit::<K, M, 1, false>(shared, g, lane, |j, w| {
                let at = first + i * 64 + j * 8 + l;
                acc = mma(w, ld(x, at), ld(x, at + 4), acc);
            });
        }
        if l == 0 {
            let out = (slot * M + r * 16 + lane / 4) as usize;
            *y.add(out) = bf(acc[0]);
            *y.add(out + 8) = bf(acc[2]);
        }
    }
}

// Each entry point has one reduction order and one input stride. Only
// the operand reader is selected from the signed 256-entry lookup.
// A nonnegative entry addresses W3; -1-i addresses P4 expert i.
#[inline(always)]
unsafe fn compute<const K: u32, const M: u32, const W: usize>(
    x: *const u32,
    data: impl Reader,
    e: u32,
    offs: *const u32,
    jobs: *const i32,
    y: *mut u16,
    mode: u32,
) {
    if W == 16 {
        tiled::fragments::<K, M>(x, data, e, jobs, y);
    } else if W == 1 {
        decode::<K, M>(x, data, e, jobs, y, mode);
    } else {
        let mapped = Local { data, index: e };
        if W == 0 {
            prefill::singleton::<K, M>(x, mapped, offs, jobs.cast(), y);
        } else if W == 8 {
            prefill::group_impl::<false, K, M, 4, false, true>(x, mapped, offs, jobs.cast(), y);
        } else if W == 4 {
            prefill::group::<false, K, M, 4, true>(x, mapped, offs, jobs.cast(), y);
        } else {
            prefill::group::<false, K, M, W, false>(x, mapped, offs, jobs.cast(), y);
        }
    }
}

// control bits 0:1 give the route mode. Bits 2:10 give the W3 count.
// The other 256-n experts are P4. A sentinel job has no valid reads.
// Direct or privately grouped jobs, same slot order and MMA operands
// as decode(). Keep one accumulator over U adjacent 128-column panels.
// The two paths use different U in gate/up. U divides K/128. A masked
// lane reads the initialized first row and cannot write the output.
#[inline(always)]
unsafe fn unrolled<const K: u32, const M: u32, const U: u32>(
    x: *const u32,
    data: impl Reader,
    e: u32,
    keys: *const i32,
    y: *mut u16,
    mode: u32,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let l = lane % 4;
    let row = lane / 4;
    let r = t / 32;
    let slot = _block_idx_y();
    let shared = data.prepare();
    let index = if mode == 1 {
        let pos = ld(keys, 1 + row) as u32;
        if pos < _grid_dim_y() {
            pos
        } else {
            0
        }
    } else {
        slot
    };
    let first = (if K == 2048 { index / 8 } else { index }) * (K / 2);
    let mut acc = [0.0f32; 4];
    for block in 0..K / (128 * U) {
        macro_rules! part {
            ($n:literal) => {{
                let i = U * block + $n;
                let g = (e * (M / 16) + r) * (K / 128) + i;
                data.visit::<K, M, 1, false>(shared, g, lane, |j, w| {
                    let at = first + i * 64 + j * 8 + l;
                    acc = mma(w, ld(x, at), ld(x, at + 4), acc);
                });
            }};
        }
        part!(0);
        if U > 1 {
            part!(1);
        }
        if U > 2 {
            part!(2);
            part!(3);
        }
    }
    if mode == 1 {
        for k in 0..2 {
            let target = ld(keys, 1 + l * 2 + k) as u32;
            if target < _grid_dim_y() {
                let at = (target * M + r * 16 + row) as usize;
                *y.add(at) = bf(acc[k as usize]);
                *y.add(at + 8) = bf(acc[k as usize + 2]);
            }
        }
    } else if l == 0 {
        let at = (slot * M + r * 16 + row) as usize;
        *y.add(at) = bf(acc[0]);
        *y.add(at + 8) = bf(acc[2]);
    }
}

macro_rules! mixed {
    ($name:ident,$k:literal,$m:literal,$w:literal) => {
        mixed!($name, $k, $m, $w, false, 1, 1);
    };
    ($name:ident,$k:literal,$m:literal,$w:literal,$tuned:literal,$u3:literal,$u4:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            scale: *const u16,
            column: *const u32,
            book: *const u32,
            micro: *const u32,
            levels: *const u32,
            lookup: *const i32,
            offs: *const u32,
            jobs: *const i32,
            y: *mut u16,
            control: u64,
        ) {
            let slot = _block_idx_y();
            let mode = if $w == 16 { 2 } else { control as u32 & 1 };
            let count = control as u32 >> 2;
            let mut keys = jobs;
            let label = if $w == 1 || $w == 16 {
                if mode == 0 {
                    let v = ld(jobs.cast::<i64>(), slot);
                    if (v as u64) >= 256 {
                        let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
                        if t % 4 == 0 {
                            let offset = (slot * $m + t / 32 * 16 + t % 32 / 4) as usize;
                            *y.add(offset) = 0;
                            *y.add(offset + 8) = 0;
                        }
                        return;
                    }
                    v as u32
                } else {
                    keys = jobs.add((slot * if mode == 2 { 33 } else { 9 }) as usize);
                    let v = ld(keys, 0) as u32;
                    if v >= 256 {
                        return;
                    }
                    v
                }
            } else {
                let v = ld(jobs, slot) as u32;
                if v == u32::MAX {
                    return;
                }
                v % 256
            };
            let entry = ld(lookup, label);
            if entry >= 0 {
                let id = entry as u32;
                if id >= count {
                    return;
                }
                let data = Packed::<false, false> {
                    low,
                    high,
                    scale,
                    column,
                    book,
                };
                if $tuned {
                    unrolled::<$k, $m, $u3>(x, data, id, keys, y, mode);
                } else {
                    compute::<$k, $m, $w>(x, data, id, offs, keys, y, mode);
                }
            } else {
                let id = (!entry) as u32;
                if id >= 256 - count {
                    return;
                }
                let data = Packed::<true, false> {
                    low: micro,
                    book: levels,
                    high,
                    scale,
                    column,
                };
                if $tuned {
                    unrolled::<$k, $m, $u4>(x, data, id, keys, y, mode);
                } else {
                    compute::<$k, $m, $w>(x, data, id, offs, keys, y, mode);
                }
            }
        }
    };
}

mixed!(mixed_up, 2048, 1024, 1);
mixed!(mixed_down, 512, 2048, 1);
mixed!(mixed_tiles_up, 2048, 1024, 16);
mixed!(mixed_tiles_down, 512, 2048, 16);
mixed!(mixed_one_up, 2048, 1024, 0);
mixed!(mixed_one_down, 512, 2048, 0);
mixed!(mixed_short_up, 2048, 1024, 2);
mixed!(mixed_short_down, 512, 2048, 2);
mixed!(mixed_mid_up, 2048, 1024, 4);
mixed!(mixed_mid_down, 512, 2048, 4);
mixed!(mixed_long_up, 2048, 1024, 8);
mixed!(mixed_long_down, 512, 2048, 8);

// The optional entries only accept the ordinary and eight-slot routes.
mixed!(mixed_unrolled_up, 2048, 1024, 1, true, 1, 4);
mixed!(mixed_unrolled_down, 512, 2048, 1, true, 2, 2);
