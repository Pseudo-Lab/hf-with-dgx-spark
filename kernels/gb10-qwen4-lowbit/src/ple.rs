//! Hash a causal PLE window and evaluate the four-tap dilated filter.
//! Launch only from the checked, resident, single-request decoder.
use super::ld;
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn accumulate(x: f32, y: f32, z: f32) -> f32 {
    let value: f32;
    asm!("fma.rn.f32 {a},{x},{y},{z};", a=out(reg32)value,
        x=in(reg32)x,y=in(reg32)y,z=in(reg32)z,options(nostack,pure,nomem));
    value
}
#[inline(always)]
unsafe fn round(x: f32) -> u16 {
    let word: u16;
    asm!("cvt.rn.bf16.f32 {a},{x};",a=out(reg16)word,x=in(reg32)x,options(nostack,pure,nomem));
    word
}
#[inline(always)]
fn widen(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}
#[inline(always)]
unsafe fn plus(x: u16, y: u16) -> u16 {
    round(widen(x) + widen(y))
}

// One half warp per position. The two IDs preceding this block occupy
// entries 0 and 1. A stop token at j+1 hides j from the trigram. A stop
// at j already is the padding ID. The current ID never hides its prefix.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ple_grams(
    ids: *const u64,
    multipliers: *const u64,
    sizes: *const u64,
    offsets: *const u64,
    out: *mut u64,
) {
    let i = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let h = i % 16;
    let j = i / 16;
    let a = ld(ids, j + 2);
    let b = ld(ids, j + 1);
    let c = if b == 248044 { b } else { ld(ids, j) };
    // Pinned token IDs and multipliers have products below i64::MAX.
    let two = (a * ld(multipliers, 0)) ^ (b * ld(multipliers, 1));
    let hash = if h < 8 {
        two
    } else {
        two ^ (c * ld(multipliers, 2))
    };
    let size = ld(sizes, h);
    *out.add(i as usize) = if size > 0 {
        hash % size + ld(offsets, h)
    } else {
        0
    };
}

// Input has nine previous states and n new states per channel. The four
// offsets below therefore never read beyond the current token. Round the
// convolution before the SiLU lookup and each residual addition separately.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ple_residual(
    whole: *const u16,
    weights: *const u16,
    silu: *const u16,
    gated: *const u16,
    hidden: *const u16,
    out: *mut u16,
) {
    let i = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let t = i / 8192;
    let c = i % 8192;
    let n = (_grid_dim_x() * _block_dim_x()) / 8192;
    let mut value = 0.0;
    for k in 0..4 {
        let v = ld(whole, c * (n + 9) + t + k * 3);
        value = accumulate(widen(v), widen(ld(weights, c * 4 + k)), value);
    }
    let residual = ld(silu, round(value) as u32);
    *out.add(i as usize) = plus(ld(hidden, i), plus(ld(gated, i), residual));
}

// SAFETY: one block of exactly sixteen threads per request, one per head.
// The current IDs and two retained IDs per row are contiguous. The histories
// and output are disjoint and every token ID belongs to the pinned vocabulary.
// The pinned shape has three multipliers, sixteen positive sizes and offsets.
// Read the previous two token IDs before thread zero advances the buffer.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ple_independent_ids(
    tokens: *const u64,
    history: *mut u64,
    multipliers: *const u64,
    sizes: *const u64,
    offsets: *const u64,
    out: *mut u64,
) {
    let row = _block_idx_x();
    let h = _thread_idx_x();
    let a = ld(tokens, row);
    let b = ld(history, 2 * row + 1);
    let c = if b == 248044 { b } else { ld(history, 2 * row) };
    asm!("bar.sync 0;", options(nostack));
    if h == 0 {
        *history.add((2 * row) as usize) = b;
        *history.add((2 * row + 1) as usize) = a;
    }
    let two = (a * ld(multipliers, 0)) ^ (b * ld(multipliers, 1));
    let hash = if h < 8 {
        two
    } else {
        two ^ (c * ld(multipliers, 2))
    };
    let size = ld(sizes, h);
    *out.add((16 * row + h) as usize) = if size > 0 {
        hash % size + ld(offsets, h)
    } else {
        0
    };
}

// SAFETY: 32 blocks of 256 threads per row, one owner per channel.
// Each thread reads and shifts its nine BF16 history entries. All four
// 8192-wide operands and the [8192, 4] weights are contiguous BF16.
// Only the private history is updated in place. The SiLU table has
// one entry per BF16 bit pattern, including both signed zeros.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn ple_independent_filter(
    state: *mut u16,
    values: *const u16,
    weights: *const u16,
    silu: *const u16,
    gated: *const u16,
    hidden: *const u16,
    out: *mut u16,
) {
    let i = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let c = i % 8192;
    let base = i * 9;

    let last = ld(values, i);
    let mut value = 0.0;
    for k in 0..3 {
        let v = ld(state, base + k * 3);
        value = accumulate(widen(v), widen(ld(weights, c * 4 + k)), value);
    }
    value = accumulate(widen(last), widen(ld(weights, c * 4 + 3)), value);
    let residual = ld(silu, round(value) as u32);
    *out.add(i as usize) = plus(ld(hidden, i), plus(ld(gated, i), residual));
    for k in 0..8 {
        *state.add((base + k) as usize) = ld(state, base + (k + 1));
    }
    *state.add((base + 8) as usize) = last;
}
