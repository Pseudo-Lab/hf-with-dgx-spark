//! Compare the *bits* of every committed state buffer, logit and
//! counter. No floating operations, hashes, sampling or early exits.
use super::ld;
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn mismatch(status: *mut u32, bits: u32) {
    asm!("red.global.or.b32 [{p}],{x};",p=in(reg64)status,x=in(reg32)bits,options(nostack));
}

/// # Safety
/// One 256-thread block per 1024 u64 words of each disjoint logical slice.
/// The trusted, private manifest has four u64s per row: live address,
/// reference address, size in words and first block relative to cache
/// block zero. First blocks strictly increase from 0. Host retains both
/// owners of every aligned, nonempty, contiguous slice until completion.
/// Control is u16 manifest length, u16 position and u32 logit word count,
/// most significant field first. The only write is to a fresh u32 flag.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn preflight_bits(
    table: *const u64,
    live: *const u64,
    reference: *const u64,
    position: *const u64,
    status: *mut u32,
    control: u64,
) {
    let block = _block_idx_x();
    let t = _thread_idx_x();
    let count = control as u32;
    let first = count.div_ceil(1024);
    if block == 0 && t == 0 && *position != ((control >> 32) & 65535) {
        mismatch(status, 1);
    }
    let (a, b, n, tile, mask) = if block < first {
        (live, reference, count, block, 2)
    } else {
        let part = block - first;
        let mut lo = 0;
        let mut hi = (control >> 48) as u32;
        while hi > lo + 1 {
            let m = (hi + lo) >> 1;
            if ld(table, 4 * m + 3) as u32 <= part {
                lo = m;
            } else {
                hi = m;
            }
        }
        let i = 4 * lo;
        (
            ld(table, i) as *const u64,
            ld(table, i + 1) as *const u64,
            ld(table, i + 2) as u32,
            part - ld(table, i + 3) as u32,
            4,
        )
    };
    let mut different = 0_u64;
    for j in 0..4 {
        let index = tile * 1024 + t + j * 256;
        if index < n {
            different |= ld(a, index) ^ ld(b, index);
        }
    }
    if different != 0 {
        mismatch(status, mask);
    }
}
