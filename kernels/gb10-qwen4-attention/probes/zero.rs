//! Isolated GB10 tests for additions of masked BF16 fragments.
//! Built in a temporary crate by zero_mma_check.py. Never linked into
//! the package PTX. Assumes the exact launch geometry in that runner.
use super::attend::mma8;
use core::arch::nvptx::*;

#[no_mangle]
pub unsafe extern "ptx-kernel" fn check_accum(out: *mut u32, word: u64) {
    // 2^24 threads, 64 fragments each. Discard NaN and infinity encodings.
    let idx = _block_idx_x() * 256 + _thread_idx_x();
    let mut m = 0u32;
    let mut z = 0u32;
    let mut diff = 0u32;
    let mut cnt = 0u32;
    let mut first = 0xffffffffu32;
    let v = if word >> 32 != 0 {
        // mix signs within one product
        if _thread_idx_x() % 4 == 0 {
            word as u32
        } else {
            (word as u32) ^ 0x80008000
        }
    } else {
        word as u32
    };
    for k in 0u32..64 {
        let base = idx * 4 + (k << 26);
        let c = [
            f32::from_bits(base),
            f32::from_bits(base + 1),
            f32::from_bits(base + 2),
            f32::from_bits(base + 3),
        ];
        let y = mma8(0, 0, v, c);
        let mut repeated = y;
        for _ in 0..3 {
            repeated = mma8(0, 0, v, repeated);
        }
        let once = mma8(0, 0, 0, c);
        for i in 0..4 {
            if (c[i].to_bits() & 0x7fffffff) < 0x7f800000 {
                cnt += 1;
                diff += (repeated[i].to_bits() != once[i].to_bits()) as u32;
                if y[i].to_bits() != c[i].to_bits() {
                    m += 1;
                    z += (c[i].to_bits() == 0x80000000 && y[i].to_bits() == 0) as u32;
                    first = first.min(c[i].to_bits());
                }
            }
        }
    }
    for (i, x) in [cnt, m, z, first, diff].into_iter().enumerate() {
        *out.add(idx as usize + i * (1 << 24)) = x;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn check_zero(out: *mut u32, word: u64) {
    // 2^21 threads. Each warp takes 256 adjacent probability values,
    // one at a time, holding the negative BF16 value fixed across lanes.
    let idx = _block_idx_x() * 256 + _thread_idx_x();
    let id = idx / 32;
    let b0 = (id >> 6) + ((word as u32) & 0x7fff);
    let v = (b0 | 0x8000) * 0x10001;
    let mut nz = 0u32;
    let mut sub = 0u32;
    let mut co = 0u32;
    let mut first = 0xffffffffu32;
    for k in 0u32..256 {
        let q = k + (id % 64) * 256;
        let p = q * 0x10001;
        let y = mma8(p, p, v, [0f32; 4]);
        if q <= 0x3f80 && b0 <= 0x4f80 {
            co += 1;
            let x = y[0].to_bits();
            if x == 0x80000000 {
                nz += 1;
                first = first.min(q * 65536 + b0);
            }
            sub += ((x & 0x7fffffff) != 0 && (x & 0x7fffffff) < 0x800000) as u32;
        }
    }
    if idx % 32 == 0 {
        for (i, x) in [co, nz, sub, first].into_iter().enumerate() {
            *out.add(id as usize + i * 65536) = x;
        }
    }
}
