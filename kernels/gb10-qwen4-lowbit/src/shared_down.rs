//! Shared expert output projection, BF16 [D,512] by [2048,512].
//! Each warp reads two weight rows. A lane visits 16 consecutive columns
//! of each dot product, in order, before the 16,8,4,2,1 XOR tree.
//!
//! SAFETY: shared_down.py passes 512 blocks of 64 threads. Both sources
//! are 16-byte aligned, contiguous BF16 on this device. The fresh output
//! has D * 2048 BF16 elements. For D in 1,2,4,8,16 every lane participates
//! in the shuffles and each (position, output channel) has one writer.
use super::{
    gate_kv::distribute,
    rows::{combine, each, each2, exchange, finish},
    vector,
};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn load(p: *const u32, offset: u32) -> [u16; 16] {
    // Two non-overlapping, aligned 16-byte loads. The target is little endian.
    core::mem::transmute([vector(p, offset), vector(p, offset + 4)])
}

#[inline(always)]
unsafe fn accumulate(x: u16, w: u16, sum: f32) -> f32 {
    let y: f32;
    asm!("fma.rn.f32 {y},{x},{w},{s};",
         x=in(reg32)((x as u32)<<16), w=in(reg32)((w as u32)<<16),
         s=in(reg32)sum, y=out(reg32)y, options(nostack,nomem,pure));
    y
}

#[inline(always)]
unsafe fn reduce<const D: usize>(v: [f32; D], lane: u32) -> u16 {
    if D == 1 {
        finish(combine::<16>(v[0]))
    } else if D == 2 {
        finish(exchange::<16>(v[0], v[1], lane))
    } else {
        distribute(v, lane)
    }
}

#[inline(always)]
unsafe fn project<const D: usize>(x: *const u32, w: *const u32, y: *mut u16) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let row = t / 32 * 2;
    let lane = t % 32;
    let weights = [
        load(w, row * 256 + lane * 8),
        load(w, (row + 1) * 256 + lane * 8),
    ];
    let mut sums = [[0.0f32; D]; 2];
    each2!(D.div_ceil(8), stripe, {
        each!(D.min(8), i, {
            let pos = stripe * 8 + i;
            let a = load(x, pos as u32 * 256 + lane * 8);
            each2!(2, m, {
                for k in 0..16 {
                    sums[m][pos] = accumulate(a[k], weights[m][k], sums[m][pos]);
                }
            });
        });
    });
    let span = 32 / D as u32;
    let a = reduce(sums[0], lane);
    let b = reduce(sums[1], lane);
    if lane % span == 0 {
        let dest = lane / span * 2048 + row;
        *y.add(dest as usize) = a;
        *y.add((dest + 1) as usize) = b;
    }
}
macro_rules! entry {
    ($name:ident,$d:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(x: *const u32, w: *const u32, y: *mut u16) {
            project::<$d>(x, w, y);
        }
    };
}
entry!(shared_down_d1, 1);
entry!(shared_down_d2, 2);
entry!(shared_down_d4, 4);
entry!(shared_down_d8, 8);
entry!(shared_down_d16, 16);

// SAFETY: shared_panel.py supplies 1024 * (N / 16) full warps for
// N=32,64,128. X and W are aligned contiguous BF16 [N,512] and
// [2048,512]. Each warp writes a distinct [16,2] tile of BF16 [N,2048].
#[no_mangle]
pub unsafe extern "ptx-kernel" fn linked_down(x: *const u32, w: *const u32, y: *mut u16) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let warp = t / 32;
    let tiles = _grid_dim_x() * _block_dim_x() / 32 / 1024;
    let tile = (warp >> 3) & (tiles - 1);
    let row = ((warp & 7) + ((warp >> 3) / tiles) * 8) * 2;
    let weights = [
        load(w, row * 256 + lane * 8),
        load(w, (row + 1) * 256 + lane * 8),
    ];
    let mut sums = [[0.0f32; 16]; 2];
    each2!(2, stripe, {
        each!(8, i, {
            let p = stripe * 8 + i;
            let a = load(x, (tile * 16 + p as u32) * 256 + lane * 8);
            for k in 0..16 {
                each2!(2, m, {
                    sums[m][p] = super::gate_kv::mac::<16>(a[k], weights[m][k], sums[m][p]);
                });
            }
        });
    });
    each2!(2, m, {
        let value = distribute(sums[m], lane);
        if lane % 2 == 0 {
            *y.add(((tile * 16 + lane / 2) * 2048 + row + m as u32) as usize) = value;
        }
    });
}
