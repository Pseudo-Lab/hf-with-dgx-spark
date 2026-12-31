//! Find causal QSA tiles and DeltaNet input rows whose inputs match a private anchor.
//!
//! Compare the same packed words consumed by attend, including signed
//! zeroes, all mask words and the padded end. A 128-key tile can contain
//! keys beyond the last visible query. Conservatively reject this entire
//! tile and everything following it if even one word differs.
use super::{tiles::global, vote};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn compare(x: *const u32, y: *const u32, offset: u32) -> u32 {
    let a = global(x, offset);
    let b = global(y, offset);
    (a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) | (a[3] ^ b[3])
}

/// SAFETY: both sides are produced by prompt.prep for the same padded
/// length N in 2176..32768. The grid is (N / 32, 16) with 128 threads.
/// The first three packed planes are aligned to 16 bytes, mask to 4.
/// The separate 32-bit result starts at N. No input aliases the result.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn common_qsa(
    q: *const u32,
    k: *const u32,
    v: *const u32,
    mask: *const u32,
    aq: *const u32,
    ak: *const u32,
    av: *const u32,
    am: *const u32,
    cut: *mut u32,
) {
    let i = _thread_idx_x();
    let block = _block_idx_x();
    let row = block * 32;
    let h = _block_idx_y();
    let n = _grid_dim_x() * 32;
    // A CTA compares 32 rows x 256 BF16 words of a query head.
    let mut bad = 0;
    for panel in 0..8 {
        bad |= compare(q, aq, ((h * 8 + panel) * n + row) * 16 + i * 4);
    }
    // The 16 query heads split the 2 KV heads into eight panels each.
    bad |= compare(k, ak, (h * n + row) * 16 + i * 4);
    bad |= compare(
        v,
        av,
        (((h / 8) * (n / 32) + block) * 8 + h % 8) * 512 + i * 4,
    );
    // Mask is transposed [N/128,N] and can have an odd number of planes.
    let mut j = h * 128 + i;
    while j < (n / 128) * 32 {
        let at = ((j / 32) * n + row + j % 32) as usize;
        bad |= *mask.add(at) ^ *am.add(at);
        j += 16 * 128;
    }
    if vote(bad != 0) != 0 && i % 32 == 0 {
        asm!("red.global.min.u32 [{p}], {v};",
            p=in(reg64)cut,v=in(reg32)(row/128*128),options(nostack));
    }
}

/// SAFETY: two contiguous prefix inputs each span gridDim.x tokens.
/// The BF16 QKV matrix has stride 8192 in elements and 16-byte alignment.
/// G and beta have 32 FP32 and BF16 elements per row, respectively.
/// Compare all 32 * gridDim.x FP32 cumulative decay words as well.
/// The separate, aligned four-byte mismatch flag is initially zero.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn delta_equal(
    x: *const u32,
    g: *const u32,
    b: *const u32,
    c: *const u32,
    ax: *const u32,
    ag: *const u32,
    ab: *const u32,
    ac: *const u32,
    bad: *mut u32,
) {
    let row = _block_idx_x();
    let t = _thread_idx_x();
    let mut diff = 0;
    // 256 threads x 4 reads x four 32-bit words cover Q, K and V.
    // A compact checkpoint already compared all QKV bits. The caller
    // passes X twice to check just the remaining three raw arrays.
    if x != ax {
        for part in 0..4 {
            diff |= compare(x, ax, row * 4096 + part * 1024 + t * 4);
        }
    }
    if t < 32 {
        let off = (row * 32 + t) as usize;
        diff |= *g.add(off) ^ *ag.add(off);
        diff |= *c.add(off) ^ *ac.add(off);
    }
    if t < 16 {
        let off = (row * 16 + t) as usize;
        diff |= *b.add(off) ^ *ab.add(off);
    }
    if vote(diff != 0) != 0 && t % 32 == 0 {
        asm!("red.global.or.b32 [{p}], 1;",p=in(reg64)bad,options(nostack));
    }
}
