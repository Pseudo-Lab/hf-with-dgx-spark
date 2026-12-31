//! Shared Qwen4 PLE projection. K=2048, outputs 8192 keys then 2048 values.
//! A half-warp computes 32 token rows at one output channel. Reorder loads
//! only: each lane still visits k=lane, lane+16, ... and uses the original
//! 8/4/2/1 reduction. Never perform a matrix-multiply reduction here.
use super::{prefill::mac, rows::each, vector};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn fold<const OFFSET: u32>(x: f32) -> f32 {
    let z: f32;
    asm!("{{.reg .f32 y;shfl.sync.bfly.b32 y,{x},{s},31,0xffffffff;add.rn.f32 {z},{x},y;}}",
         z=out(reg32)z,x=in(reg32)x,s=const OFFSET,options(nostack));
    z
}
#[inline(always)]
unsafe fn finish(x: f32) -> u16 {
    let v = fold::<1>(fold::<2>(fold::<4>(fold::<8>(x))));
    let z: u16;
    asm!("cvt.rn.bf16.f32 {z},{x};",z=out(reg16)z,x=in(reg32)v,options(nostack,nomem,pure));
    z
}

#[inline(always)]
unsafe fn read8(p: *const u16, tile: u32) -> [u16; 8] {
    // Both tensors are 16-byte aligned. tile counts vectors, not elements.
    let words = vector(p as *const u32, tile * 4);
    core::mem::transmute::<[u32; 4], [u16; 8]>(words)
}

macro_rules! tokens {
    ($i:ident,$body:block) => {
        each!(4, block, {
            each!(8, q, {
                let $i = block * 8 + q;
                $body
            });
        });
    };
}

/// grid = (10240*16/128, n/32), 128 threads. The host checks n and the
/// packed extents before graph capture. All 32 lanes reach every shuffle.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ple_project32(
    src: *const u16,
    weight: *const u16,
    dst: *mut u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 16;
    let ch = t / 16;
    let first = _block_idx_y() * 32;
    let n = 32 * _grid_dim_y();
    let mut dot = [0_f32; 32];
    for s in 0..16 {
        // [320,16,32,16,8] and [16,n,16,8]. Only the last two
        // coordinates within each 128-wide K slice have been exchanged.
        let w = read8(weight, (((ch / 32) * 16 + s) * 32 + ch % 32) * 16 + lane);
        tokens!(i, {
            let x = read8(src, (s * n + first + i as u32) * 16 + lane);
            each!(8, k, {
                dot[i] = mac(w[k], x[k], dot[i]);
            });
        });
    }
    tokens!(i, {
        let v = finish(dot[i]);
        if lane == 0 {
            *dst.add(((first + i as u32) * 10240 + ch) as usize) = v;
        }
    });
}
