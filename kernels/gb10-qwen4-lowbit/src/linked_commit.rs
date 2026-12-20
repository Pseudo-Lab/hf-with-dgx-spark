//! One exact commit for the 32K linked verifier. A block of 128 threads
//! owns eight recurrent rows of one head, or one disjoint history slice.
//! The host selects the accepted length, never the proposed length.
use super::{ld, save, vector};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn mul(x: f32, y: f32) -> f32 {
    let r: f32;
    asm!("mul.rn.f32 {r},{x},{y};",x=in(reg32)x,y=in(reg32)y,r=out(reg32)r,options(nostack,nomem,pure));
    r
}
#[inline(always)]
unsafe fn add(x: f32, y: f32) -> f32 {
    let r: f32;
    asm!("add.rn.f32 {r},{x},{y};",x=in(reg32)x,y=in(reg32)y,r=out(reg32)r,options(nostack,nomem,pure));
    r
}

const STATES: u32 = 30 * 32 * 16;

#[inline(always)]
unsafe fn settle(states: *const u64, b: u32, t: u32, take: u32) {
    let layer = b / 512;
    let h = (b / 16) % 32;
    let row = (b % 16) * 8 + t / 32;
    let col = (t % 32) * 4;
    let start = (h * 128 + row) * 128 + col;
    let tile = (take - 1) / 16;
    let m = 3 * (tile * 30 + layer);
    let dst = ld(states, m) as *mut u32;
    let src = ld(states, m + 1) as *const u32;
    let rec = ld(states, m + 2) as *const f32;
    let mut first = vector(src, start).map(f32::from_bits);
    let mut second = vector(src, start + 512).map(f32::from_bits);
    for i in 0..(take - 16 * tile) {
        let base = (i * 32 + h) * 260;
        let d = ld(rec, base + 256);
        let a = ld(rec, base + row);
        let b = ld(rec, base + row + 4);
        let delta = vector(rec as *const u32, base + 128 + col).map(f32::from_bits);
        for j in 0..4 {
            // Match the non-contracted FP32 update, including both products.
            first[j] = add(mul(first[j], d), mul(a, delta[j]));
            second[j] = add(mul(second[j], d), mul(b, delta[j]));
        }
    }
    save(dst, start, first.map(f32::to_bits));
    save(dst, start + 512, second.map(f32::to_bits));
}

// Per prefix: 30 conv4 pairs, 10 tail pairs, 10 indexed group triples,
// one token pair and one strided PLE pair. The 31 counters are shared.
#[inline(always)]
unsafe fn restore(undo: *const u64, b: u32, t: u32, take: u32, width: u32) {
    let p = undo.add((31 + (take - 1) * 114) as usize);
    if b < 970 {
        // 32 CTAs of 2 KiB per convolution, one CTA per QSA tail.
        let idx = if b < 960 { b / 32 } else { b - 930 };
        let j = if b < 960 { (b % 32) * 128 + t } else { t };
        let dst = ld(p, 2 * idx) as *mut u32;
        let src = ld(p, 2 * idx + 1) as *const u32;
        save(dst, j * 4, vector(src, j * 4));
    } else if b < 980 {
        if t < 16 {
            let k = 80 + 3 * (b - 970);
            let dst = ld(p, k) as *mut u32;
            let src = ld(p, k + 1) as *const u32;
            let group = *(ld(p, k + 2) as *const u64);
            if group >= 8192 {
                trap()
            }
            save(dst, (group as u32) * 64 + 4 * t, vector(src, 4 * t));
        }
    } else if b < 1044 {
        // Snapshot starts at a variable BF16 offset within 9+16 columns.
        let row = (b - 980) * 128 + t;
        let dst = ld(p, 112) as *mut u16;
        let src = ld(p, 113) as *const u16;
        for j in 0..9 {
            *dst.add((row * 9 + j) as usize) = ld(src, 25 * row + j);
        }
    } else if b == 1044 {
        if t < 31 {
            let cursor = ld(undo, t) as *mut u64;
            *cursor = (*cursor).wrapping_sub((width - take) as u64);
        } else if (32..34).contains(&t) {
            let dst = ld(p, 110) as *mut u64;
            let src = ld(p, 111) as *const u64;
            *dst.add((t - 32) as usize) = ld(src, t - 32);
        }
    }
}

/// # Safety
/// Internal graph-owned descriptors only. For every tile and layer,
/// states has a live (destination, initial, records) address triple,
/// respectively two aligned [32,128,128] FP32 slabs (identical for tile
/// zero, disjoint otherwise) and [16,32,260] FP32 records. Undo holds 31
/// aligned i64 counter addresses and width-1 rows described above. BF16
/// conv4, tail and group data have 16-byte alignment. All destinations
/// are disjoint, there are no cross-thread dependencies, and host code
/// retains all storage on this stream. Launch 15360 CTAs, adding 1045
/// only for a partial commit. The low 32 bits of size are the prefix.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn linked_commit(states: *const u64, undo: *const u64, size: u64) {
    let b = _block_idx_x();
    let t = _thread_idx_x();
    let width = (size >> 32) as u32;
    let take = size as u32;
    if _block_dim_x() != 128
        || !(1..=width).contains(&take)
        || !matches!(width, 32 | 64 | 128 | 256 | 512 | 1024)
    {
        trap()
    }
    if b < STATES {
        settle(states, b, t, take);
    } else if take < width {
        restore(undo, b - STATES, t, take, width);
    }
}
