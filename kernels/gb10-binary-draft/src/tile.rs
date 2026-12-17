//! Score one W1A8 draft row with 16-byte loads. Reorder storage only.
//! The activation scale, INT8 rounding, eight integer sums and the order
//! of their scaled FP32 contributions are the same as rank256_1.

use super::{bf16, load, mma, quantize};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn four(p: *const u32, i: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!("ld.global.v4.b32 {{{a},{b},{c},{d}}},[{p}];",
        a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,p=in(reg64)p.add(i as usize),options(nostack,readonly));
    [a, b, c, d]
}

// SAFETY: Launch eight warps of 32 threads. One 2048-element BF16 input,
// 2048 contiguous INT8 bytes, eight scales and eight i32 offsets. As with
// input256, the latter three destinations are disjoint from all sources.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn input_tile(
    x: *const u16,
    q: *mut u8,
    step: *mut f32,
    sum: *mut i32,
) {
    quantize::<256, true, true>(x, q, step, sum);
}

// SAFETY: Launch one warp per 16 vocabulary rows. Each warp owns
// 8 groups of 128 u32 words and 16 scales per group. The activation
// and weight vectors are 16-byte aligned. Write each of M scores once.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn rank_tile(
    words: *const u32,
    scale: *const f32,
    x: *const u32,
    sx: *const f32,
    offset: *const i32,
    result: *mut u16,
) {
    let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let tile = tid >> 5;
    let lane = tid % 32;
    let r = lane / 4;
    let col = lane % 4;
    let (mut a, mut b) = (0.0f32, 0.0f32);
    for j in 0..8u32 {
        let f = four(words, (tile * 8 + j) * 128 + lane * 4);
        let mut s = [0; 4];
        macro_rules! half {
            ($v:expr,$x:expr,$y:expr,$sh:expr) => {
                let v = $v >> $sh;
                let m = 0x01010101;
                s = mma([v & m, (v >> 1) & m, (v >> 2) & m, (v >> 3) & m], $x, $y, s);
            };
        }
        macro_rules! pair {
            ($i:expr) => {
                let e = four(x, j * 64 + ($i as u32) * 16 + col * 4);
                half!(f[$i], e[0], e[1], 0);
                half!(f[$i], e[2], e[3], 4);
            };
        }
        pair!(0);
        pair!(1);
        pair!(2);
        pair!(3);
        let i = (tile * 8 + j) * 16 + r;
        let step = load(sx, j);
        let adjust = load(offset, j);
        a += (2 * s[0] - adjust) as f32 * (load(scale, i) * step);
        b += (2 * s[2] - adjust) as f32 * (load(scale, i + 8) * step);
    }
    if col == 0 {
        *result.add((tile * 16 + r) as usize) = bf16(a);
        *result.add((tile * 16 + r + 8) as usize) = bf16(b);
    }
}
