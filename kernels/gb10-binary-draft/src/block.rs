//! W4A8 and W8A8 projections for a single eight-position DFlash2 block.
//! The target does not share weights, activation scales or state with this code.

use super::{bf16, load, mma, quantize};
use core::arch::{asm, nvptx::*};

// SAFETY: launch 4 warps per block for eight contiguous BF16 rows of
// 2048, 4096 or 6144 values. q has the same element count and step has 1/128.
// This specialization never accesses the null offset pointer.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn act128(x: *const u16, q: *mut u8, step: *mut f32) {
    quantize::<128, false, false>(x, q, step, core::ptr::null_mut())
}

#[inline(always)]
pub(super) unsafe fn shared(addr: u32, a: f32) {
    asm!("st.shared.f32 [{p}],{x};",p=in(reg32)addr,x=in(reg32)a,options(nostack));
}
#[inline(always)]
pub(super) unsafe fn fetch(addr: u32) -> f32 {
    let a: f32;
    asm!("ld.shared.f32 {x},[{addr}];",addr=in(reg32)addr,x=out(reg32)a,options(nostack));
    a
}

#[inline(always)]
// Two signed nibbles become signed bytes scaled by 16; the host
// divides the W4 scale by 16. No sign extension or lookup table.
pub(super) unsafe fn packed<const B: u32>(ptr: *const u32, offset: u32) -> [u32; 4] {
    let (a, b): (u32, u32);
    if B == 8 {
        let (c, d): (u32, u32);
        asm!("ld.global.v4.u32 {{{a},{b},{c},{d}}},[{p}];",p=in(reg64)ptr.add((offset*4) as usize),a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,options(readonly,nostack));
        [a, b, c, d]
    } else {
        asm!("ld.global.v2.u32 {{{a},{b}}},[{p}];",p=in(reg64)ptr.add((offset*2) as usize),a=out(reg32)a,b=out(reg32)b,options(readonly,nostack));
        const MASK: u32 = 0xf0f0f0f0;
        [a & MASK, b & MASK, (a << 4) & MASK, (b << 4) & MASK]
    }
}

#[inline(always)]
unsafe fn dot<const INNER: u32, const B: u32, const NW: u32>(
    w: *const u32,
    sw: *const f32,
    x: *const u32,
    sx: *const f32,
    y: *mut u16,
) {
    // One block owns 16 output channels. Each warp reduces a disjoint
    // strided set of K128 groups, four signed K32 products per group.
    // Worst absolute sum is 128 * 127 * 127 < 2^21. Both conversion to
    // FP32 and the integer reduction are exact. Scale before combining groups.
    let groups = INNER / 128;
    let tile = _block_idx_x();
    let id = _thread_idx_x();
    let warp = id / 32;
    let lane = id % 32;
    let pos = lane / 4;
    let rem = lane % 4;
    let dst = tile * 16 + pos;
    let width = _grid_dim_x() * 16;
    let mut vals = [0.0f32; 4];
    for i in 0..groups / NW {
        let g = warp + i * NW;
        let row = tile * groups + g;
        let base = (pos * groups + g) * 32 + rem;
        let mut z = [0i32; 4];
        macro_rules! mult {
            ($index:expr) => {{
                let q = load(x, base + $index * 8);
                let b = load(x, base + $index * 8 + 4);
                let a = packed::<B>(w, (row * 4 + $index) * 32 + lane);
                z = mma(a, q, b, z);
            }};
        }
        mult!(0);
        mult!(1);
        mult!(2);
        mult!(3);
        let scale_a = load(sw, row * 16 + pos);
        let scale_b = load(sw, row * 16 + pos + 8);
        let act = load(sx, rem * 2 * groups + g);
        let act1 = load(sx, (rem * 2 + 1) * groups + g);
        vals[0] += z[0] as f32 * (scale_a * act);
        vals[1] += z[1] as f32 * (scale_a * act1);
        vals[2] += z[2] as f32 * (scale_b * act);
        vals[3] += z[3] as f32 * (scale_b * act1);
    }
    let sm: u32;
    asm!("{{.shared .align 16 .b8 scratch[{bytes}];mov.u32 {p},scratch;}}",bytes=const NW*512,p=out(reg32)sm,options(nostack));
    for m in 0..4 {
        shared(sm + warp * 512 + m * 128 + lane * 4, vals[m as usize]);
    }
    asm!("bar.sync 0;", options(nostack));
    // Four warps each produce two columns of the eight-row result.
    if warp < 4 {
        let mut v = fetch(sm + warp * 128 + lane * 4);
        for s in 1..NW {
            v += fetch(sm + s * 512 + warp * 128 + lane * 4);
        }
        let col = rem * 2 + (warp % 2);
        *y.add((col * width + dst + (warp / 2) * 8) as usize) = bf16(v);
    }
}

// SAFETY: M/16 blocks of 32*NW threads, 16<=M<=65536. x is
// INT8[8,INNER]. w contains M*INNER*B/8 bytes in the host's MMA
// layout, aligned to 16 (W8) or 8 (W4). sw and sx are FP32 values per
// group of 128 weights and activations. y is BF16[8,M]. No aliasing.
macro_rules! kernel {
    ($name:ident,$n:expr,$b:expr,$w:expr) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            w: *const u32,
            sw: *const f32,
            x: *const u32,
            sx: *const f32,
            y: *mut u16,
        ) {
            dot::<$n, $b, $w>(w, sw, x, sx, y)
        }
    };
}
kernel!(block2048_4_4, 2048, 4, 4);
kernel!(block2048_4_8, 2048, 4, 8);
kernel!(block4096_4_8, 4096, 4, 8);
kernel!(block6144_4_8, 6144, 4, 8);
kernel!(block2048_8_4, 2048, 8, 4);
kernel!(block2048_8_8, 2048, 8, 8);
kernel!(block4096_8_8, 4096, 8, 8);
kernel!(block6144_8_8, 6144, 8, 8);
