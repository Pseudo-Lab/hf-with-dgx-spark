//! Read-only diagnostic for a private synthetic file on a GB10.
//! Each 4 KiB page has one CTA. Only counts leave the GPU.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch, stdarch_nvptx)]
use core::arch::{asm, nvptx::*};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { trap() }
}

#[inline(always)]
fn tag(i: u32) -> u32 {
    // Invertible over u32. Offsets in the file have distinct values.
    let x = (i ^ 0xa5a5a5a5).wrapping_mul(0x9e3779b1);
    let y = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    y ^ (y >> 16)
}

/// # Safety
/// Exactly 256 threads per block. Input is an unmodified test allocation
/// or a private mapping of our own synthetic data, 4096 bytes per block.
/// Output is an independent, zeroed CUDA allocation, 16 counters per block.
/// first is the aligned file position in words, a multiple of 16384.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn check_pages(input: *const u32, counts: *mut u32, first: u64) {
    let t = _block_idx_x() * 256 + _thread_idx_x();
    let word = t * 4;
    let i = word + first as u32;
    let source = i & !0x3c00; // Same location in the first 4 KiB of the 64 KiB interval.
    let a: u32;
    let b: u32;
    let c: u32;
    let d: u32;
    asm!("ld.global.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",
        p=in(reg64)input.add(word as usize),
        a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
        options(readonly,nostack));
    let mut n = 0u32;
    for (j, x) in [a, b, c, d].into_iter().enumerate() {
        let bad = x != tag(i + j as u32);
        let matches = bad && x == tag(source + j as u32);
        n += bad as u32 + ((matches as u32) << 8);
    }
    if n != 0 {
        // 16 threads per 256 B piece. Each count is at most 64.
        let p = counts.add((t / 16) as usize);
        asm!("red.global.add.u32 [{p}],{n};", p=in(reg64)p,n=in(reg32)n,options(nostack));
    }
}
