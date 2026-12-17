//! Bit-preserving encoder for the original 128-value BF16 layout.
//!
//! SAFETY: pack_lossless.py owns disjoint, contiguous segments. One warp
//! per 128 inputs, one 32-bit output and one 16-bit output per lane.
//! The first pass emits flags in block order. The second uses their
//! inclusive sum to scatter the literal bytes in that same order.
//! Segments contain at most 2^28 values. Table offsets are in blocks.
use super::ld;
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn permute(x: u32, y: u32, order: u32) -> u32 {
    let z: u32;
    asm!("prmt.b32 {z}, {x}, {y}, {order};",
        z=out(reg32)z,x=in(reg32)x,y=in(reg32)y,order=in(reg32)order,
        options(nomem,nostack,pure));
    z
}

#[inline(always)]
unsafe fn span(h: u32) -> (u32, u32) {
    let mut lo = h & 127;
    let mut hi = lo;
    for i in 1..4 {
        let e = (h >> (8 * i)) & 127;
        lo = lo.min(e);
        hi = hi.max(e);
    }
    // Both reductions operate on a complete, active warp.
    asm!("redux.sync.min.u32 {lo}, {lo}, 0xffffffff;",
         "redux.sync.max.u32 {hi}, {hi}, 0xffffffff;",
         lo=inout(reg32)lo,hi=inout(reg32)hi,options(nostack));
    (lo, hi)
}

#[inline(always)]
fn nibbles(h: u32, base: u32) -> u16 {
    // Put a guard in every byte before subtracting. No byte can borrow
    // from its neighbor, including in the otherwise unused escape words.
    let diff = (h | 0x80808080).wrapping_sub(0x01010101 * base);
    let d = (diff & 0x07070707) | ((h >> 4) & 0x08080808);
    let pair = (d | (d >> 4)) & 0x00ff00ff;
    (pair | (pair >> 8)) as u16
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn bf12_pack(
    x: *const u32,
    low: *mut u32,
    high: *mut u16,
    tags: *mut u32,
    flags: *mut u32,
    blocks: u64,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let b = t / 32;
    if b >= blocks as u32 {
        return;
    }
    let x0 = ld(x, 2 * t);
    let x1 = ld(x, 2 * t + 1);
    let h = permute(x0, x1, 0x7531);
    let (min, max) = span(h);
    *low.add(t as usize) = permute(x0, x1, 0x6420);
    *high.add(t as usize) = nibbles(h, min);
    if t % 32 == 0 {
        *tags.add(b as usize) = min;
        *flags.add(b as usize) = (max - min > 7) as u32;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn bf12_literals(
    x: *const u32,
    prefix: *const u32,
    tags: *mut i32,
    raw: *mut u32,
    control: u64,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let b = t / 32;
    if b >= control as u32 {
        return;
    }
    let index = ld(prefix, b);
    let previous = if b == 0 { 0 } else { ld(prefix, b - 1) };
    if index == previous {
        return;
    }
    let lane = t % 32;
    let h = permute(ld(x, 2 * t), ld(x, 2 * t + 1), 0x7531);
    *raw.add((previous * 32 + lane) as usize) = h;
    if lane == 0 {
        let prior = (control >> 32) as u32;
        *tags.add(b as usize) = -((prior + index) as i32);
    }
}
