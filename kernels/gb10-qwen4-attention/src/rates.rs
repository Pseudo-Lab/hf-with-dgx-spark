//! Independent decay scans for fresh prompts containing one or two 64-token chunks.
//! The summation tree is selected by the number of rows in ONE prompt.
//! Changing that number to the aggregate batch count can change FP32 state.
//!
//! Safety: 256 threads per CTA, grid (4 * chunks, batch, 1), control =
//! total number of packed tokens. Span holds batch pairs (offset,length).
//! For one chunk lengths are 33..=64, for two they are 65..=128. Raw
//! inputs are [tokens,32]. The caller owns a contiguous FP32 cumulative
//! array [batch,32,chunks,64] and BF16 scale [batch,chunks*64,32].
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn add(x: f32, y: f32) -> f32 {
    let out: f32;
    asm!("add.rn.f32 {v},{x},{y};",x=in(reg32)x,y=in(reg32)y,v=out(reg32)out,options(nostack,nomem,pure));
    out
}

#[inline(always)]
unsafe fn from_lane(v: f32, source: u32) -> f32 {
    let out: f32;
    asm!("shfl.sync.idx.b32 {o},{v},{src},31,0xffffffff;",o=out(reg32)out,v=in(reg32)v,src=in(reg32)source,options(nostack));
    out
}

#[inline(always)]
unsafe fn prefix(mut x: f32, lane: u32) -> f32 {
    // All lanes participate even when the prefix will not be added.
    macro_rules! step {
        ($stride:expr) => {
            let left = from_lane(x, (lane & !(2 * $stride - 1)) + ($stride - 1));
            if lane & $stride != 0 {
                x = add(x, left);
            }
        };
    }
    step!(1u32);
    step!(2u32);
    step!(4u32);
    step!(8u32);
    step!(16u32);
    x
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn prefill_rates(
    g: *const f32,
    beta: *const u16,
    span: *const u32,
    cumulative: *mut f32,
    scale: *mut u16,
    control: u64,
) {
    let row = _block_idx_y();
    let chunks = _grid_dim_x() / 4;
    let width = 64 * chunks;
    let warp = _block_idx_x() * 8 + _thread_idx_x() / 32;
    let h = warp / chunks;
    let c = warp % chunks;
    let lane = _thread_idx_x() % 32;
    let start = *span.add((row * 2) as usize);
    let n = *span.add((row * 2 + 1) as usize);
    if n > width || (start as u64) + (n as u64) > control {
        return;
    }
    let t = c * 64 + lane;
    let read = |p: u32| {
        let mut x = 0.0f32;
        let mut b = 0u16;
        if p < n {
            let src = ((start + p) * 32 + h) as usize;
            x = *g.add(src);
            b = *beta.add(src);
        }
        *scale.add(((row * width + p) * 32 + h) as usize) = b;
        x
    };
    let mut a = read(t);
    let mut b = read(t + 32);
    if lane == 0 {
        a = add(a, 0.0);
    }
    let first = prefix(a, lane);
    let carry = from_lane(first, 31);
    if chunks == 1 {
        // 32 threads per reference row, a single 64-value tree.
        b = add(prefix(b, lane), carry);
    } else {
        // 16 threads per row: carry feeds just the first element
        // before the second 32-value tree is evaluated.
        if lane == 0 {
            b = add(b, carry);
        }
        b = prefix(b, lane);
    }
    let dst = ((row * 32 + h) * width + t) as usize;
    *cumulative.add(dst) = first;
    *cumulative.add(dst + 32) = b;
}
