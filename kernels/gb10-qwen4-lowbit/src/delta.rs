//! DeltaNet A and B. Each position gets 64 warps, one per output.
//! The lane with index l visits l, l+32, ..., l+2016 in that order.
//! Grouping eight coefficients in one load never permutes the additions.
//!
//! SAFETY: one 16 x N grid of 128-thread CTAs, N in 1..=16. The input
//! is N x 2048 aligned BF16. A and B each have shape [32, 8, 32, 8]
//! in BF16, 16-byte aligned. Only lane zero writes the N x 2 x 32 output.
//! Python owns the packed copies and output, disjoint from the input.

use super::rows::{combine, finish};
use super::{ld, vector};
use core::arch::{asm, nvptx::*};

#[no_mangle]
pub unsafe extern "ptx-kernel" fn delta_ab(
    x: *const u16,
    a: *const u32,
    b: *const u32,
    y: *mut u16,
) {
    let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = tid % 32;
    let row = tid / 32;
    let n = _block_idx_y();
    let weights = if row < 32 { a } else { b };
    let mut sum = 0.0f32;
    for panel in 0..8 {
        let words = vector(weights, (row % 32) * 1024 + panel * 128 + lane * 4);
        for j in 0..8 {
            let word = words[(j / 2) as usize];
            let w = f32::from_bits(if j % 2 == 0 {
                word << 16
            } else {
                word & 0xffff0000
            });
            let at = n * 2048 + panel * 256 + j * 32 + lane;
            let value = f32::from_bits((ld(x, at) as u32) << 16);
            asm!("fma.rn.f32 {sum},{w},{x},{sum};",sum=inout(reg32)sum,w=in(reg32)w,x=in(reg32)value,options(nomem,nostack,pure));
        }
    }
    let result = finish(combine::<16>(sum));
    if lane == 0 {
        *y.add((n * 64 + row) as usize) = result;
    }
}
