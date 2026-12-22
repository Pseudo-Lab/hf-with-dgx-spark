//! Lossless row storage for Qwen4 token embeddings and W3 PLE scales.
//!
//! The private kernels require disjoint contiguous buffers and full warps.
//! The only legal offsets are exclusive scans (one trailing total) of
//! token_sizes or ple_sizes on the SAME immutable source. Never accept a
//! user-supplied bit stream. Python limits rows and offsets to fit in u32.
//! Input ids are checked before dereferencing either table.
//!
//! One warp per 128 BF16 values. The 32 lanes own four neighbors each.
//! Every sign and mantissa stays in one byte. Two more bits encode the
//! exponent or point into a byte-aligned stream of 3-bit exceptions,
//! followed by literal bytes. Within each pass the order is (step, lane).
use super::{ld, pack, ring::shuffle};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn votes(yes: bool) -> u32 {
    let v: u32;
    asm!("{{ .reg .pred p; setp.ne.u32 p, {x}, 0; vote.sync.ballot.b32 {v}, p, 0xffffffff; }}",
         x=in(reg32)yes as u32,v=out(reg32)v,options(nomem,nostack));
    v
}

#[inline(always)]
unsafe fn rank(yes: bool, lane: u32, count: &mut u32) -> u32 {
    let mask = votes(yes);
    let k = *count + (mask & ((1u32 << lane) - 1)).count_ones();
    *count += mask.count_ones();
    k
}

#[inline(always)]
unsafe fn thread() -> u32 {
    _block_idx_x() * _block_dim_x() + _thread_idx_x()
}

#[inline(always)]
fn main_code(e: u32) -> u32 {
    e.wrapping_sub(119).min(3)
}

#[inline(always)]
fn side_code(e: u32) -> u32 {
    if e == 122 {
        6
    } else {
        e.wrapping_sub(113).min(7)
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn token_sizes(x: *const u64, lengths: *mut u32) {
    let t = thread();
    let w = ld(x, t);
    let mut bits = 0;
    for i in 0..4 {
        let e = (w >> (16 * i + 7)) as u32 & 255;
        bits += 3 * votes(main_code(e) == 3).count_ones();
        bits += 8 * votes(side_code(e) == 7 && main_code(e) == 3).count_ones();
    }
    if t % 32 == 0 {
        *lengths.add((t / 32 + 1) as usize) = bits.div_ceil(8);
    }
}

// Bit fields are disjoint. Consecutive groups may share the same word.
// The tail is zero-filled, rounded to u32, with a guard word for fetch().
#[inline(always)]
unsafe fn join(addr: *mut u32, value: u32) {
    asm!("red.global.or.b32 [{p}],{x};",p=in(reg64)addr,x=in(reg32)value,options(nostack));
}

#[inline(always)]
unsafe fn put(tail: *mut u32, start: u32, bit: u32, code: u32) {
    let word = tail.add(((start + bit / 8) / 4) as usize);
    let shift = ((start & 3) * 8 + bit) % 32;
    join(word, code << shift);
    if shift > 24 {
        join(word.add(1), code >> (32 - shift));
    }
}

#[inline(always)]
unsafe fn fetch(tail: *const u32, start: u32, bit: u32) -> u32 {
    let word = (start + bit / 8) / 4;
    let shift = ((start & 3) * 8 + bit) % 32;
    let v = ld(tail, word) as u64 | ((ld(tail, word + 1) as u64) << 32);
    (v >> shift) as u32
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn token_pack(
    x: *const u64,
    starts: *const u32,
    bytes: *mut u32,
    tags: *mut u8,
    tail: *mut u32,
) {
    let t = thread();
    let start = ld(starts, t / 32);
    let w = ld(x, t);
    let mut lo = 0;
    let mut hi = 0;
    let mut n = 0;
    for i in 0..4 {
        let a = (w >> (i * 16)) as u32;
        let e = (a >> 7) & 255;
        let q = main_code(e);
        lo |= ((a & 127) | ((a >> 8) & 128)) << (8 * i);
        hi |= q << (2 * i);
        let p = rank(q == 3, t % 32, &mut n);
        if q == 3 {
            put(tail, start, 3 * p, side_code(e));
        }
    }
    let mut m = 0;
    for i in 0..4 {
        let e = (w >> (i * 16 + 7)) as u32 & 255;
        let raw = main_code(e) == 3 && side_code(e) == 7;
        let p = rank(raw, t % 32, &mut m);
        if raw {
            put(tail, start, 3 * n + 8 * p, e);
        }
    }
    *bytes.add(t as usize) = lo;
    *tags.add(t as usize) = hi as u8;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn token_rows(
    ids: *const u64,
    bytes: *const u32,
    tags: *const u8,
    starts: *const u32,
    tail: *const u32,
    out: *mut u64,
    rows: u64,
) {
    let t = thread();
    let id = ld(ids, t / 512);
    if id >= rows {
        *out.add(t as usize) = 0;
        return;
    }
    let k = (id as u32) * 512 + t % 512;
    let start = ld(starts, k / 32);
    let lo = ld(bytes, k);
    let hi = ld(tags, k) as u32;
    let mut n = 0;
    let mut ex = [0u32; 4];
    for i in 0..4 {
        let q = (hi >> (2 * i)) & 3;
        let r = rank(q == 3, t % 32, &mut n);
        ex[i] = if q == 3 {
            let v = fetch(tail, start, 3 * r) & 7;
            match v {
                6 => 122,
                7 => 256,
                _ => v + 113,
            }
        } else {
            q + 119
        };
    }
    let mut m = 0;
    let mut result = 0u64;
    for i in 0..4 {
        let raw = ex[i] == 256;
        let r = rank(raw, t % 32, &mut m);
        let e = if raw {
            fetch(tail, start, 3 * n + 8 * r) & 255
        } else {
            ex[i]
        };
        let a = lo >> (8 * i);
        let v = (a & 127) | ((a & 128) << 8) | (e << 7);
        result |= (v as u64) << (16 * i);
    }
    *out.add(t as usize) = result;
}

// Each group of 512 scales has one offset. When at most 32 magnitudes
// are outside [12726, 13734), their literal FP16 payloads are addressed
// by escape codes 2016..2047. Otherwise keep all 512 literals. This
// bound works even on an all-exception group. No rounding or clipping.
const BASE: u32 = 12726;
const RANGE: u32 = 1008;
#[inline(always)]
fn scale_code(x: u16) -> u32 {
    let z = x as u32;
    let v = (z & 0x7fff).wrapping_sub(BASE);
    if v < RANGE {
        2 * v + (z >> 15)
    } else {
        2 * RANGE
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn ple_sizes(x: *const u16, lengths: *mut u32) {
    let t = thread();
    let g = t / 32;
    let mut n = 0;
    for i in 0..16 {
        let q = scale_code(ld(x, g * 512 + i * 32 + t % 32));
        n += votes(q >= 2 * RANGE).count_ones();
    }
    if t % 32 == 0 {
        *lengths.add((g + 1) as usize) = if n <= 32 { n } else { 512 };
    }
}

// One warp per 512 scales. The compact payload for 32 scales is
// 32 low bytes followed by three 32-bit planes of high bits.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ple_pack(
    x: *const u16,
    starts: *const u32,
    codes: *mut u32,
    raw: *mut u16,
) {
    let t = thread();
    let g = t / 32;
    let lane = t % 32;
    let first = ld(starts, g);
    let dense = ld(starts, g + 1) - first == 512;
    let mut count = 0;
    for i in 0..16 {
        let j = i * 32 + lane;
        let value = ld(x, g * 512 + j);
        let q = scale_code(value);
        let p = rank(q == 2 * RANGE, lane, &mut count);
        let u = if dense || q == 2 * RANGE {
            *raw.add((first + if dense { j } else { p }) as usize) = value;
            2 * RANGE + if dense { 0 } else { p }
        } else {
            q
        };
        let off = (g * 16 + i) * 11;
        *codes.cast::<u8>().add((off * 4 + lane) as usize) = u as u8;
        for k in 0..3 {
            let bits = votes((u & (256 << k)) != 0);
            if lane == k {
                *codes.add((off + 8 + k) as usize) = bits;
            }
        }
    }
}

#[inline(always)]
unsafe fn scale_at(codes: *const u32, starts: *const u32, raw: *const u16, row: u32) -> u16 {
    let off = row / 32 * 11;
    let lane = row % 32;
    let mut q = ld(codes.cast::<u8>(), off * 4 + lane) as u32;
    for k in 0..3 {
        q |= ((ld(codes, off + 8 + k) >> lane) & 1) << (8 + k);
    }
    if q < 2 * RANGE {
        ((BASE + q / 2) | ((q & 1) << 15)) as u16
    } else {
        let g = row / 512;
        let first = ld(starts, g);
        let i = if ld(starts, g + 1) - first == 512 {
            row % 512
        } else {
            q - 2 * RANGE
        };
        ld(raw, first + i)
    }
}

// Standalone audit. Cover every payload including signed zeros.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ple_scales(
    codes: *const u32,
    starts: *const u32,
    raw: *const u16,
    out: *mut u16,
) {
    let t = thread();
    *out.add(t as usize) = scale_at(codes, starts, raw, t);
}

// One warp for each requested W3 PLE row. The code path resets at
// position zero. A symbol uses the previous four bits of history.
// As in trellis._lookup, multiply the FP16 operands in FP32, then
// round just once to BF16. Keep the final offset unsigned (>2^31).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ple_rows(
    ids: *const u64,
    low: *const u16,
    high: *const u8,
    codes: *const u32,
    starts: *const u32,
    raw: *const u16,
    book: *const u16,
    out: *mut u32,
    rows: u64,
) {
    let t = thread();
    let lane = t % 32;
    let id = ld(ids, t / 32);
    if id >= rows {
        *out.add((t * 2) as usize) = 0;
        *out.add((t * 2 + 1) as usize) = 0;
        return;
    }
    let row = id as u32;
    let s = super::table_fit::hfloat(scale_at(codes, starts, raw, row));
    let p = row * 16 + lane / 2;
    let a = (ld(low, p) as u32) >> ((lane & 1) * 8);
    let b = (ld(high, p) as u32) >> ((lane & 1) * 4);
    let mut q = [0u32; 4];
    for i in 0..4 {
        q[i] = ((a >> (2 * i)) & 3) | (((b >> i) & 1) << 2);
    }
    let prior = shuffle(q[3] | ((q[2] & 1) << 3), lane.wrapping_sub(1) & 31);
    let mut state = if lane == 0 { 0 } else { prior };
    let mut result = [0f32; 4];
    for i in 0..4 {
        let entry = (state << 3) | q[i];
        result[i] = super::table_fit::hfloat(ld(book, entry)) * s;
        state = entry & 15;
    }
    for j in 0..2 {
        *out.add((t as usize) * 2 + j) = pack(result[2 * j], result[2 * j + 1]);
    }
}
