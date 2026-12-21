//! Exact greedy selection on unmasked, contiguous BF16 Qwen4 scores.
//!
//! A vocabulary row has 970 tiles of 256 IDs. A 16-bit numerical order
//! and a reversed 18-bit ID would not fit in one u32. First reduce the
//! order with the low eight ID bits. Then use the high ten ID bits and
//! recover the winning offset from its tile. The score tensor is read-only.

#[inline(always)]
fn order(word: u32) -> u32 {
    let mag = word & 0x7fff;
    // Interpret the magnitude as a signed distance from the common zero.
    // This maps both signed zeros to 0x8000, and never flushes subnormals.
    let sign = 1 - 2 * ((word >> 15) as i32);
    let rank = (0x8000 + (mag as i32) * sign) as u32;
    // A single NaN bucket outranks infinity. Tied NaNs use the earlier ID.
    let nan = (0x7f80u32.wrapping_sub(mag) as i32 >> 31) as u32;
    rank | (nan & 0xffff)
}

#[inline(always)]
fn candidate(word: u32, index: u32) -> u32 {
    (order(word) << 8) | (255 - index)
}

#[inline(always)]
fn region(score: u32, tile: u32) -> u32 {
    ((score & 0xffff00) << 2) | (1023 - tile)
}

#[inline(always)]
fn tile(key: u32) -> u32 {
    1023 - (key & 1023)
}

#[inline(always)]
fn position(t: u32, score: u32) -> u32 {
    t * 256 + 255 - (score & 255)
}

#[cfg(target_arch = "nvptx64")]
mod kernels {
    use super::{candidate, position, region, tile};
    use crate::{ld, vector};
    use core::arch::{asm, nvptx::*};

    #[inline(always)]
    unsafe fn maximum(value: u32) -> u32 {
        let out;
        asm!("redux.sync.max.u32 {r}, {v}, 0xffffffff;",
            r=out(reg32)out,v=in(reg32)value,options(nomem,nostack));
        out
    }

    #[inline(always)]
    fn pair(word: u32, column: u32) -> u32 {
        candidate(word & 65535, column).max(candidate(word >> 16, column + 1))
    }

    // grid (243, rows), 128 threads. The last two warps exit together.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn zmax_tile256(scores: *const u32, scratch: *mut u32) {
        let t = _block_idx_x() * 4 + (_thread_idx_x() >> 5);
        if t >= 970 {
            return;
        }
        let lane = _thread_idx_x() & 31;
        let slot = _block_idx_y() * 970 + t;
        let v = vector(scores, slot * 128 + lane * 4);
        let base = lane * 8;
        let a = pair(v[0], base).max(pair(v[1], base + 2));
        let b = pair(v[2], base + 4).max(pair(v[3], base + 6));
        let win = maximum(a.max(b));
        if lane == 0 {
            *scratch.add(slot as usize) = win;
        }
    }

    // One full warp per row, after every tile is visible on the same stream.
    #[no_mangle]
    pub unsafe extern "ptx-kernel" fn zmax_row970(scratch: *const u32, ids: *mut i64) {
        let row = _block_idx_x();
        let lane = _thread_idx_x();
        let first = row * 970;
        let mut t = lane;
        let mut best = 0;
        while t < 970 {
            best = best.max(region(ld(scratch, first + t), t));
            t += 32;
        }
        let chosen = tile(maximum(best));
        if lane == 0 {
            let word = ld(scratch, first + chosen);
            *ids.add(row as usize) = position(chosen, word) as i64;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn value(bits: u32) -> f32 {
        f32::from_bits(bits << 16)
    }
    #[test]
    fn all_bfloat16_values() {
        let mut values: Vec<u32> = (0..=65535).collect();
        values.sort_by_key(|&x| order(x));
        for w in values.windows(2) {
            let (a, b) = (value(w[0]), value(w[1]));
            if a == b || (a.is_nan() && b.is_nan()) {
                assert_eq!(order(w[0]), order(w[1]));
            } else {
                assert!(a < b || (!a.is_nan() && b.is_nan()));
                assert!(order(w[0]) < order(w[1]));
            }
        }
        for x in [0, 0x8000] {
            assert_eq!(order(x), order(0));
        }
        assert_eq!(order(0xffc1), order(0x7f81));
        assert!(order(0xff80) > 0);
    }
    #[test]
    fn earlier_id_wins_every_tie() {
        for word in [0x7fc1, 0x8000, 0x0001, 0x807f, 0x7f80, 0xff80] {
            let mut prev = u32::MAX;
            for t in 0..970 {
                let mut local = u32::MAX;
                for i in 0..256 {
                    let score = candidate(word, i);
                    let high = region(score, t);
                    assert_eq!(tile(high), t);
                    assert_eq!(position(t, score), 256 * t + i);
                    assert!(local > score);
                    local = score;
                    if i == 0 {
                        assert!(prev > high);
                        prev = high;
                    }
                }
            }
        }
    }
    #[test]
    fn adjacent_values_beat_every_tie_break() {
        for pair in [
            [0xff80, 0xff7f],
            [0x8001, 0x8000],
            [0, 1],
            [0x3f80, 0x3f81],
            [0x7f7f, 0x7f80],
            [0x7f80, 0x7f81],
        ] {
            let first = candidate(pair[0], 0);
            let last = candidate(pair[1], 255);
            assert!(first < last);
            assert!(region(first, 0) < region(last, 969));
        }
    }
}
