//! Short, systematic sign codes for a weight-only refinement pass.
//!
//! The H16 solver is used only at conversion time. For each set of 16
//! FP32 coordinates, minimize the cost of disagreements with their signs.
//! Each negative sign toggles one odd-parity bit and four index checks.
//! The 32 lanes carry the best cost for all five-bit check values. Ties
//! prefer a zero bit at the current (most significant) position.
use super::ld;
use super::ring::{add, shuffle};
use core::arch::nvptx::*;

// SAFETY: 128 threads per block. One block processes 64 consecutive
// coordinates (four warp groups), with an independent u16 result per
// group. All lanes execute every shuffle with the full warp mask.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn match_h16(x: *const f32, out: *mut u16) {
    let lane = _thread_idx_x() & 31;
    let group = _block_idx_x() * 4 + _thread_idx_x() / 32;
    let v = if lane < 16 {
        ld(x, group * 16 + lane)
    } else {
        0.0
    };
    let mut cost = if lane == 0 { 0.0f32 } else { f32::INFINITY };
    let mut word = 0u32;
    for i in 0..16 {
        let f = f32::from_bits(shuffle(v.to_bits(), i));
        let other = lane ^ (16 | i);
        let previous = f32::from_bits(shuffle(cost.to_bits(), other));
        let path = shuffle(word, other);
        let a = add(cost, if f < 0.0 { -f } else { 0.0 });
        let b = add(previous, if f > 0.0 { f } else { 0.0 });
        if b < a {
            cost = b;
            word = path | (1 << i);
        } else {
            cost = a;
        }
    }
    if lane == 0 {
        *out.add(group as usize) = word as u16;
    }
}

// Spread eight triples into consecutive nibbles and fill the last bit
// with even parity. All 2^24 payloads have a defined reconstruction.
#[inline(always)]
pub(super) fn even4(x: u32) -> u32 {
    let a = (x & 0xfff) | ((x & 0xfff000) << 4);
    let b = (a & 0x003f003f) | ((a & 0x0fc00fc0) << 2);
    let c = (b & 0x07070707) | ((b & 0x38383838) << 1);
    c | (((c << 1) ^ (c << 2) ^ (c << 3)) & 0x88888888)
}

// Eight 11-bit H16 indices in 88 bits. The tag is the top byte of c.
// SAFETY: dictionary has all 2048 entries. Neither index exceeds 2047.
#[inline(always)]
pub(super) unsafe fn h16(a: u32, b: u32, c: u32, slot: u32, dictionary: *const u16) -> u32 {
    let code = match slot {
        0 => a,
        1 => b,
        2 => c,
        _ => (a >> 22) | ((b >> 22) << 10) | (((c >> 22) & 3) << 20),
    };
    let u = ld(dictionary, code & 2047) as u32;
    let v = ld(dictionary, (code >> 11) & 2047) as u32;
    u | (v << 16)
}
