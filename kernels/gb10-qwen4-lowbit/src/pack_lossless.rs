//! Bit-preserving encoder for the original 128-value BF16 layout.
//!
//! SAFETY: pack_lossless.py owns disjoint, contiguous segments. One warp
//! per 128 inputs, one 32-bit output and one 16-bit output per lane.
//! The first pass emits flags in block order. The second uses their
//! inclusive sum to scatter the literal bytes in that same order.
//! Segments contain at most 2^28 values. Table offsets are in blocks.
//! The read-only x pointer is device memory or a private, driver-verified
//! pinned allocation fenced on this stream. It is never a file mapping.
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

/// Check each complete 128-element group against the actual device input.
/// Unlike bf12_pack, reconstruct the four original high bytes explicitly.
/// A single-bit change, including a flipped sign on zero, is an error.
///
/// SAFETY: one warp per group, 128 threads per CTA. All buffers belong to
/// the current CUDA context. Bits 0..19 hold group count, 20..39 the number
/// of literal groups in this segment, and 40..63 the preceding literal count.
/// No tag can address an earlier segment or exceed the current allocation.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn bf12_compare(
    x: *const u32,
    low: *const u32,
    high: *const u16,
    tags: *const i32,
    literals: *const u32,
    errors: *mut u32,
    control: u64,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let b = t / 32;
    if b >= (control as u32 & 0xfffff) {
        return;
    }
    let count = (control >> 20) as u32 & 0xfffff;
    let prior = (control >> 40) as u32;
    let lane = t % 32;
    let tag = ld(tags, b);
    let lo = ld(low, t);
    let mut hi = 0u32;
    let mut invalid = false;
    if tag >= 0 {
        let word = ld(high, t) as u32;
        for i in 0..4 {
            let nibble = (word >> (4 * i)) & 15;
            let exponent = (tag as u32).wrapping_add(nibble & 7);
            invalid |= exponent > 127;
            hi |= (exponent | ((nibble & 8) << 4)) << (8 * i);
        }
    } else {
        let index = (!tag as u32).wrapping_sub(prior);
        if index < count {
            hi = ld(literals, index * 32 + lane);
        } else {
            invalid = true;
        }
    }
    let mismatch = invalid
        || permute(lo, hi, 0x5140) != ld(x, 2 * t)
        || permute(lo, hi, 0x7362) != ld(x, 2 * t + 1);
    let ballot: u32;
    asm!(
        "{{ .reg .pred p; setp.ne.u32 p,{v},0; vote.sync.ballot.b32 {mask},p,0xffffffff; }}",
        v=in(reg32)mismatch as u32, mask=out(reg32)ballot, options(nomem,nostack)
    );
    if lane == 0 {
        *errors.add(b as usize) = ballot;
    }
}
