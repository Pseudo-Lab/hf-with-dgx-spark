//! Reconstruct one cyclic W2 or W3 expert plus 32 or 24 correction signs per 32 weights.
//!
//! SAFETY: For n contiguous row-major experts, grid = [m*k/1024,n,1]
//! and block = [128,1,1]. One thread reads a word of 8 base symbols and
//! its predecessor in the same 128-entry panel. The pair table contains
//! 16 << (2*B) aligned pairs of halves. There are n*k FP16 columns,
//! one signed FP16 base scale and one residual tag per panel, and four
//! residual u32 words per panel. The trimmed variant uses three u32
//! words and a u8 tag per panel. E4 uses this layout with parity.
//! H16 has the tag in the third word and metadata points to a complete
//! 2048-entry u16 check-code dictionary. Column and output pointers must be
//! 16-byte aligned. Output is disjoint and has n*m*k BF16 elements.
use super::ring::{add, mul};
use super::{ld, pack, save, vector};
use core::arch::{asm, nvptx::*};

#[inline(always)]
pub(super) unsafe fn half(h: u16) -> f32 {
    let x: f32;
    asm!("cvt.f32.f16 {x},{h};",x=out(reg32)x,h=in(reg16)h,options(nomem,nostack,pure));
    x
}

// Encoding is stable across compiler versions. Bit j flips input j
// before the unnormalized order-32 Walsh transform.
#[inline(always)]
pub(super) fn diagonal(mode: u32) -> u32 {
    match mode {
        1 => 0x74d95ec9,
        2 => 0xdbaa4fb2,
        3 => 0x9449047e,
        4 => 0x04e0b4b1,
        5 => 0xa8d89e4c,
        6 => 0x1c72b81f,
        7 => 0x04ef65e1,
        8 => 0x6ad93a23,
        9 => 0x2b242a52,
        10 => 0x34b1b48d,
        11 => 0xac9b2b1a,
        12 => 0x85d5bd7e,
        13 => 0x9d3cf5cc,
        14 => 0xed16018d,
        15 => 0x0d2b2223,
        _ => 0,
    }
}

#[inline(always)]
unsafe fn pair<const B: u32>(lo: u32, hi: u32, i: u32) -> u32 {
    let q = (lo >> (4 * i)) & 15;
    if B == 2 {
        q
    } else {
        let top = hi >> (2 * i);
        (q & 3) | ((q & 12) << 1) | ((top & 1) << 2) | ((top & 2) << 4)
    }
}

#[inline(always)]
pub(super) fn basis<const WIDTH: u32>(code: u32, diag: u32, mode: u32, j: u32) -> f32 {
    if mode == 0 {
        if WIDTH == 24 && j >= 24 {
            return 0.0;
        }
        (1 - 2 * ((code >> j) & 1) as i32) as f32
    } else {
        // Bit i in the mask is parity(i & j). The signed row dot
        // product is the number of matching bits minus mismatches.
        let h = (if j & 1 != 0 { 0xaaaaaaaa } else { 0 })
            ^ (if j & 2 != 0 { 0xcccccccc } else { 0 })
            ^ (if j & 4 != 0 { 0xf0f0f0f0 } else { 0 })
            ^ (if j & 8 != 0 { 0xff00ff00 } else { 0 })
            ^ (if j & 16 != 0 { 0xffff0000 } else { 0 });
        let value = if WIDTH == 24 {
            24 - 2 * ((code ^ h) & 0xffffff).count_ones() as i32
        } else {
            32 - 2 * (code ^ h).count_ones() as i32
        };
        (if (diag >> j) & 1 != 0 { -value } else { value }) as f32
    }
}

#[inline(always)]
unsafe fn recover<const B: u32, const K: u32, const WIDTH: u32>(
    low: *const u16,
    high: *const u8,
    scale: *const u16,
    column: *const u32,
    book: *const u32,
    residual: *const u32,
    metadata: *const u16,
    out: *mut u32,
) {
    let e = _block_idx_y();
    let word = (e * _grid_dim_x() + _block_idx_x()) * 128 + _thread_idx_x();
    let prev = (word & !15) | (word.wrapping_sub(1) & 15);
    let lo = ld(low, word) as u32;
    let plo = ld(low, prev) as u32;
    let hi = if B == 3 { ld(high, word) as u32 } else { 0 };
    let phi = if B == 3 { ld(high, prev) as u32 } else { 0 };
    let cols = vector(column, (e * K + (word * 8) % K) / 2);
    let step = half(ld(scale, word / 16));
    let (code, mode, gain) = if WIDTH != 32 {
        let group = word / 16;
        let pos = (word / 4) & 3;
        // Pack the fourth 24-bit word in the three high bytes.
        let start = 3 * group;
        let a = ld(residual, start);
        let b = ld(residual, start + 1);
        let c = ld(residual, start + 2);
        let tag = if WIDTH == 16 {
            c >> 24
        } else {
            ld(metadata.cast::<u8>(), group) as u32
        };
        let mode = tag & 15;
        let alpha = if B == 3 { 1.0 / 512.0 } else { 1.0 / 256.0 };
        let magnitude = f32::from_bits(step.to_bits() & 0x7fffffff);
        let gain = mul(
            mul(magnitude, if mode == 0 { 8.0 * alpha } else { alpha }),
            (tag >> 4) as f32,
        );
        let code = match pos {
            0 => a,
            1 => b,
            2 => c,
            _ => (a >> 24) | ((b >> 24) << 8) | ((c >> 24) << 16),
        };
        let full = if WIDTH == 16 {
            super::parity::h16(a, b, c, pos, metadata)
        } else if WIDTH == 4 {
            super::parity::even4(code)
        } else {
            code & 0xffffff
        };
        (full, mode, gain)
    } else {
        let tag = ld(metadata, word / 16) as u32;
        let mode = (tag & 7) | ((tag >> 12) & 8);
        let gain = half((tag & 0x7ff8) as u16);
        (ld(residual, word / 4), mode, gain)
    };
    let diag = diagonal(mode);
    let mut result = [0u32; 4];
    for i in 0..4 {
        let v = pair::<B>(lo, hi, i);
        let history = pair::<B>(plo, phi, i) >> (2 * B - 4);
        let x = ld(book, (v << 4) | history);
        let c = cols[i as usize];
        let c0 = half(c as u16);
        let c1 = half((c >> 16) as u16);
        let x0 = mul(mul(half(x as u16), step), c0);
        let x1 = mul(mul(half((x >> 16) as u16), step), c1);
        // The second pass refines the stored BF16 reconstruction.
        // Preserve the base sign bit of zero on a disabled panel.
        let base = pack(x0, x1);
        let a = f32::from_bits(base << 16);
        let b = f32::from_bits(base & 0xffff0000);
        let j = (word & 3) * 8 + i * 2;
        let y0 = add(a, mul(gain, mul(basis::<WIDTH>(code, diag, mode, j), c0)));
        let y1 = add(
            b,
            mul(gain, mul(basis::<WIDTH>(code, diag, mode, j + 1), c1)),
        );
        result[i as usize] = if gain == 0.0 { base } else { pack(y0, y1) };
    }
    save(out, word * 4, result);
}

macro_rules! entry {
    ($name:ident,$bits:literal,$k:literal,$width:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            low: *const u16,
            high: *const u8,
            scale: *const u16,
            column: *const u32,
            book: *const u32,
            residual: *const u32,
            metadata: *const u16,
            out: *mut u32,
        ) {
            recover::<$bits, $k, $width>(low, high, scale, column, book, residual, metadata, out)
        }
    };
}
entry!(recover2_up, 2, 2048, 32);
entry!(recover2_down, 2, 512, 32);
entry!(recover3_up, 3, 2048, 32);
entry!(recover3_down, 3, 512, 32);
entry!(recover2t_up, 2, 2048, 24);
entry!(recover2t_down, 2, 512, 24);
entry!(recover3t_up, 3, 2048, 24);
entry!(recover3t_down, 3, 512, 24);
entry!(recover2e4_up, 2, 2048, 4);
entry!(recover2e4_down, 2, 512, 4);
entry!(recover3e4_up, 3, 2048, 4);
entry!(recover3e4_down, 3, 512, 4);
entry!(recover2h16_up, 2, 2048, 16);
entry!(recover2h16_down, 2, 512, 16);
entry!(recover3h16_up, 3, 2048, 16);
entry!(recover3h16_down, 3, 512, 16);
