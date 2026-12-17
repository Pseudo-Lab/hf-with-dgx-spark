//! Fetch only requested BF16 n-gram rows directly from a file-backed mapping.
//!
//! SAFETY: mapped_grams.py creates and retains all 128 aligned CPU mappings
//! and their read-only address table on a GB10 with hardware page-table
//! access. Each mapping covers exactly 1,250,028 rows of 32 u64 words.
//! An invalid i64 never participates in address calculation. The caller
//! allocates fresh output for fewer than 2^24 rows. No floating-point ops.
use super::ld;
use core::arch::nvptx::*;

const ROWS: u32 = 1_250_028;

#[no_mangle]
pub unsafe extern "ptx-kernel" fn zero_copy_grams(
    indices: *const u64,
    addresses: *const u64,
    output: *mut u64,
    count: u64,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let i = t / 32;
    if i >= count as u32 {
        return;
    }
    let id = ld(indices, i);
    let mut word = 0;
    // The unsigned bound excludes negative IDs and positive high bits.
    if id < (128 * ROWS) as u64 {
        let row = id as u32;
        let base = ld(addresses, row / ROWS) as *const u64;
        word = ld(base, (row % ROWS) * 32 + t % 32);
    }
    *output.add(t as usize) = word;
}
