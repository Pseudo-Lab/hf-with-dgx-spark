//! W1A8 candidate retrieval and low-bit auxiliary linear layers for a draft model on NVIDIA GB10.
//!
//! Supported shapes and pointer contracts are checked by the host. A warp owns
//! one 256/128 element activation group or a complete 16 x D score tile.
//! Nothing here implements the target's projection or selects a final token.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch, stdarch_nvptx)]
use core::arch::{asm, nvptx::*};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { trap() }
}

mod block;
mod cut;
mod tile;
mod vector;

const K: u32 = 2048;

#[inline(always)]
unsafe fn load<T: Copy>(p: *const T, index: u32) -> T {
    *p.add(index as usize)
}

#[inline(always)]
unsafe fn bf16(x: f32) -> u16 {
    let v: u16;
    asm!("cvt.rn.bf16.f32 {v}, {x};",v=out(reg16)v,x=in(reg32)x,options(nostack,nomem,pure));
    v
}

// All 32 lanes are active on every exchange.
#[inline(always)]
unsafe fn xor<const DIST: u32>(value: u32) -> u32 {
    let other: u32;
    asm!("shfl.sync.bfly.b32 {v}, {x}, {d}, 31, 0xffffffff;",v=out(reg32)other,
        x=in(reg32)value,d=const DIST,options(nostack));
    other
}

#[inline(always)]
unsafe fn quantize<const G: u32, const BIAS: bool, const TRANSPOSE: bool>(
    x: *const u16,
    q: *mut u8,
    step: *mut f32,
    offset: *mut i32,
) {
    let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let group = tid / 32;
    let lane = tid % 32;
    let base = group * G + lane;
    let mut high = 0;
    let mut raw = [0u16; 8];
    for i in 0..G / 32 {
        let h = load(x, base + i * 32);
        raw[i as usize] = h;
        high = high.max((h & 0x7fff) as u32);
    }
    high = high.max(xor::<16>(high));
    high = high.max(xor::<8>(high));
    high = high.max(xor::<4>(high));
    high = high.max(xor::<2>(high));
    high = high.max(xor::<1>(high));
    // Keep zero groups and values below the FP32 scale floor well-defined.
    // PyTorch on CUDA turns division by the host scalar 127 into a multiply
    // by its rounded FP32 reciprocal. A direct div.rn can move a halfway
    // activation across the integer threshold (e.g. abs=4.5, peak=9).
    let inv = (f32::from_bits(high << 16) * (1.0_f32 / 127.0_f32)).max(1.0e-12);
    let mut sum = 0i32;
    for i in 0..G / 32 {
        let val = raw[i as usize];
        let abs = f32::from_bits(((val & 0x7fff) as u32) << 16);
        let rounded = (abs / inv + 0.5).min(127.0) as i32;
        let v = if val & 0x8000 != 0 { -rounded } else { rounded };
        // Each K64 includes four K16 fragments. For single-row MTP,
        // store the four words read by the same MMA lane together.
        let j = i * 32 + lane;
        let at = if TRANSPOSE {
            (j / 64) * 64 + (j % 16) / 4 * 16 + (j % 64) / 16 * 4 + j % 4
        } else {
            j
        };
        *q.add((group * G + at) as usize) = v as u8;
        sum += v;
    }
    if BIAS {
        sum += xor::<16>(sum as u32) as i32;
        sum += xor::<8>(sum as u32) as i32;
        sum += xor::<4>(sum as u32) as i32;
        sum += xor::<2>(sum as u32) as i32;
        sum += xor::<1>(sum as u32) as i32;
        if lane == 0 {
            *offset.add(group as usize) = sum;
        }
    }
    if lane == 0 {
        *step.add(group as usize) = inv;
    }
}

// SAFETY: one warp for each contiguous group, x BF16[D,2048], q int8 of
// equal length, step and offset have D*2048/G entries. Buffers do not alias.
macro_rules! inputs {
    ($name:ident,$g:expr) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u16,
            q: *mut u8,
            step: *mut f32,
            sum: *mut i32,
        ) {
            quantize::<$g, true, false>(x, q, step, sum);
        }
    };
}
inputs!(input128, 128);
inputs!(input256, 256);
#[inline(always)]
unsafe fn mma(w: [u32; 4], x: u32, y: u32, acc: [i32; 4]) -> [i32; 4] {
    let a: i32;
    let b: i32;
    let c: i32;
    let d: i32;
    asm!("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
           {{{a},{b},{c},{d}}}, {{{w0},{w1},{w2},{w3}}}, {{{x},{y}}}, {{{v0},{v1},{v2},{v3}}};",
         a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
         w0=in(reg32)w[0],w1=in(reg32)w[1],w2=in(reg32)w[2],w3=in(reg32)w[3],
         x=in(reg32)x, y=in(reg32)y, v0=in(reg32)acc[0],v1=in(reg32)acc[1],v2=in(reg32)acc[2],v3=in(reg32)acc[3],options(nomem,nostack));
    [a, b, c, d]
}

// An unsigned bit selects +1 (set) or -1 (clear). For each 32-lane
// fragment, two successive K32 operations share one word per thread.
#[inline(always)]
unsafe fn dot<const D: u32, const G: u32>(
    words: *const u32,
    scale: *const f32,
    x: *const u32,
    sx: *const f32,
    offset: *const i32,
    scores: *mut u16,
) {
    let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let rows = _grid_dim_x() * _block_dim_x() / 2;
    let tile = tid >> 5;
    let lane = tid & 31;
    let r = lane >> 2;
    let col = lane & 3;
    let row = tile * 16 + r;
    let mut sums = [0.0f32; 4];
    for j in 0..K / G {
        let mut total = [0; 4];
        macro_rules! pair {
            ($i:expr) => {
                if $i < G / 64 {
                    let pair = j * (G / 64) + $i;
                    let v = load(words, (tile * (K / 64) + pair) * 32 + lane);
                    let p = (r % D) * (K / 4) + pair * 16 + col;
                    let m = 0x01010101;
                    total = mma(
                        [v & m, (v >> 1) & m, (v >> 2) & m, (v >> 3) & m],
                        load(x, p),
                        load(x, p + 4),
                        total,
                    );
                    total = mma(
                        [(v >> 4) & m, (v >> 5) & m, (v >> 6) & m, (v >> 7) & m],
                        load(x, p + 8),
                        load(x, p + 12),
                        total,
                    );
                }
            };
        }
        pair!(0);
        pair!(1);
        pair!(2);
        pair!(3);
        let ix = (tile * (K / G) + j) * 16 + r;
        let s0 = load(scale, ix);
        let s1 = load(scale, ix + 8);
        // For activation integers a and bits b, dot(a,2b-1) = 2 dot(a,b) - sum(a).
        // Each 256-element integer reduction fits comfortably in int32.
        macro_rules! finish {
            ($i:expr) => {{
                let loc = ((2 * col + $i) % D) * (K / G) + j;
                let step = load(sx, loc);
                let adjust = load(offset, loc);
                sums[$i] += (2 * total[$i] - adjust) as f32 * (s0 * step);
                sums[$i + 2] += (2 * total[$i + 2] - adjust) as f32 * (s1 * step);
            }};
        }
        finish!(0);
        if D > 1 {
            finish!(1);
        }
    }
    for i in 0..4 {
        let index = col * 2 + i % 2;
        if index < D {
            let k = index * rows + row + (i >> 1) * 8;
            *scores.add(k as usize) = bf16(sums[i as usize]);
        }
    }
}

// SAFETY: M is a multiple of 32, D in 1..8. Launch M/32 blocks of 64
// threads. All pointers are naturally aligned and output has M*D elements.
// Each warp consumes K/64*32 words, K/G*16 scales and D rows of packed
// inputs. Inactive MMA columns reuse real input rows and never store.
macro_rules! export {
    ($name:ident,$d:expr,$g:expr) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            words: *const u32,
            scale: *const f32,
            x: *const u32,
            step: *const f32,
            offset: *const i32,
            scores: *mut u16,
        ) {
            dot::<$d, $g>(words, scale, x, step, offset, scores)
        }
    };
}
export!(rank128_1, 1, 128);
export!(rank128_2, 2, 128);
export!(rank128_3, 3, 128);
export!(rank128_4, 4, 128);
export!(rank128_5, 5, 128);
export!(rank128_6, 6, 128);
export!(rank128_7, 7, 128);
export!(rank128_8, 8, 128);
export!(rank256_1, 1, 256);
export!(rank256_2, 2, 256);
export!(rank256_3, 3, 256);
export!(rank256_4, 4, 256);
export!(rank256_5, 5, 256);
export!(rank256_6, 6, 256);
export!(rank256_7, 7, 256);
export!(rank256_8, 8, 256);
