//! Causal QSA for two consecutive suffix rows at a time.
//!
//! The grid stride only partitions independent 128-key tiles. A single
//! load serves both queries when either may read that key. Each row still
//! has its own validity test, softmax reduction, tail and K=8 multiply
//! order. In particular the older row must never consume the newer V,
//! even when multiplying by a zero probability. A NaN there would leak.
//! Prefix maxima and the final ordered sum use the single-query code.
use super::{
    barrier, ex2, flip, global, keys, lane_max, ld, mma8, pair, peak, permute, save, st, stripe,
    transform, vec2, warp_any,
};
use core::arch::{asm, nvptx::*};

/// # Safety
/// Launch with 128 threads and grid (d/2, 2, tiles) for d consecutive
/// positions starting at p[0], 1..=256 tiles. Capacity is a multiple of
/// 128 in 4096..=32768. Q is [d,16,256] BF16, K is [2,capacity,256] BF16,
/// both word aligned. Mask and read are [d,capacity] bytes. L is private
/// [d,16,capacity], T is [d,16,capacity/128], both FP32. Within each
/// row only ceil(n/128) tiles per head are live, packed at that stride.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn query_pairs(
    q: *const u32,
    k: *const u32,
    mask: *const u8,
    read: *const u8,
    p: *const i64,
    l: *mut f32,
    t: *mut f32,
    capacity: u64,
) {
    let j0 = _block_idx_x() * 2;
    let g = _block_idx_y();
    let nt = capacity as u32 / 128;
    let cap = nt * 128;
    let n0 = *p as u32 + j0 + 1;
    let m1 = (n0 + 128) / 128;
    let id = _thread_idx_x();
    let (u, r, w) = (id % 32 / 4, id % 4, id / 32);
    let head = g * 8 + 2 * r;
    let mut tile = _block_idx_z();
    let sh: u32;
    asm!("{{.shared .align 16 .b8 scratch[256];mov.u32 {p},scratch;}}",p=out(reg32)sh,options(nostack));
    while tile < m1 {
        let key = tile * 128 + w * 32 + u;
        let mut active = [[false; 4]; 2];
        let mut good = false;
        e4!(a, {
            let i = key + a as u32 * 8;
            e2!(b, {
                let on = *read.add(((j0 + b as u32) * cap + i) as usize) != 0 && i < n0 + b as u32;
                active[b][a] = on;
                good = good || on;
            });
        });
        let mut sums = [[[0.0f32; 4]; 2]; 2];
        if warp_any(good) {
            e8!(b, {
                let row = j0 * 16 + g * 8 + u;
                let qq = [
                    stripe(q, row, r, b as u32),
                    stripe(q, row + 16, r, b as u32),
                ];
                e2!(a, {
                    let line = g * cap + key + a as u32 * 16;
                    let aa = if active[0][2 * a] || active[1][2 * a] {
                        keys::<false>(k, line, r, b as u32)
                    } else {
                        [0u32; 4]
                    };
                    let bb = if active[0][2 * a + 1] || active[1][2 * a + 1] {
                        keys::<false>(k, line + 8, r, b as u32)
                    } else {
                        [0u32; 4]
                    };
                    e4!(i, {
                        e2!(s, {
                            let a0 = if active[s][2 * a] { aa[i] } else { 0 };
                            let b0 = if active[s][2 * a + 1] { bb[i] } else { 0 };
                            sums[s][a] = mma8(a0, b0, qq[s][i], sums[s][a]);
                        });
                    });
                });
            });
        }
        e2!(s, {
            let n = n0 + s as u32;
            let j = j0 + s as u32;
            let m = (n + 127) / 128;
            if tile < m {
                let mut peaks = [f32::NEG_INFINITY; 2];
                e4!(a, {
                    let i = key + a as u32 * 8;
                    let live = *mask.add((j * cap + i) as usize) != 0;
                    e2!(b, {
                        let h = head + b as u32;
                        let v = transform(sums[s][a / 2][a % 2 * 2 + b], live, i < n);
                        *l.add((j * 16 * cap + h * m * 128 + i) as usize) = v;
                        peaks[b] = peak(peaks[b], v);
                    });
                });
                e2!(a, {
                    let v = lane_max(peaks[a]);
                    if u == 0 {
                        st(
                            sh + s as u32 * 128 + w * 32 + r * 8 + a as u32 * 4,
                            v.to_bits(),
                        );
                    }
                });
            }
        });
        barrier();
        if id < 16 {
            let slot = id / 8;
            let h = id % 8;
            let m = (n0 + slot + 127) / 128;
            if tile < m {
                let base = sh + slot * 128 + h * 4;
                let a = f32::from_bits(ld(base));
                let b = f32::from_bits(ld(base + 32));
                let c = f32::from_bits(ld(base + 64));
                let d = f32::from_bits(ld(base + 96));
                *t.add(((j0 + slot) * nt * 16 + (g * 8 + h) * m + tile) as usize) =
                    peak(peak(a, b), peak(c, d));
            }
        }
        tile += _grid_dim_z();
        if tile < m1 {
            barrier();
        }
    }
}

/// # Safety
/// Same launch and private layout as query_pairs. Max and scale use T's
/// shape and strides. V is [2,capacity,256] BF16 aligned to 16 bytes.
/// Sum and out use 4 and 256 FP32 entries per [row,tile,head] with the
/// full reserved stride between rows. L, V and out must be vector aligned.
/// Every lane reaches both barriers when this block processes more tiles.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn value_pairs(
    x: *const f32,
    max: *const f32,
    val: *const u32,
    read: *const u8,
    p: *const i64,
    scale: *mut f32,
    sum: *mut f32,
    out: *mut u32,
    capacity: u64,
) {
    let j0 = _block_idx_x() * 2;
    let g = _block_idx_y();
    let nt = capacity as u32 / 128;
    let cap = nt * 128;
    let n0 = *p as u32 + j0 + 1;
    let m1 = (n0 + 128) / 128;
    let id = _thread_idx_x();
    let (u, l, w) = (id % 32 / 4, id % 4, id / 32);
    let h = g * 8 + u;
    let mut i = _block_idx_z();
    let sh: u32;
    asm!("{{.shared .align 16 .b8 scratch[4096];mov.u32 {p},scratch;}}",p=out(reg32)sh,options(nostack));
    while i < m1 {
        e2!(r, {
            let j = j0 + r as u32;
            let m = (n0 + 127 + r as u32) / 128;
            let base = sh + r as u32 * 2048 + u * 16 + w * 512 + l * 4;
            if i < m {
                let idx = j * nt * 16 + h * m + i;
                let offset = idx * 128 + w * 32 + l * 2;
                let last = if i == 0 {
                    f32::NEG_INFINITY
                } else {
                    *max.add((idx - 1) as usize)
                };
                let mx = *max.add(idx as usize);
                let norm = if mx == f32::NEG_INFINITY { 0.0f32 } else { mx };
                let mut total = 0.0f32;
                e4!(a, {
                    let vals = vec2(x.add((offset + a as u32 * 8) as usize) as *const u32);
                    let v = ex2(f32::from_bits(vals[0]) - norm);
                    let u1 = ex2(f32::from_bits(vals[1]) - norm);
                    total = (total + v) + u1;
                    st(base + a as u32 * 128, pair(v, u1));
                });
                total = total + flip::<1>(total);
                total = total + flip::<2>(total);
                if l == 0 {
                    *sum.add((((j * nt + i) * 16 + h) * 4 + w) as usize) = total;
                    if w == 0 {
                        *scale.add(idx as usize) = if mx > last { ex2(last - mx) } else { 1.0 };
                    }
                }
            } else {
                e4!(a, {
                    st(base + a as u32 * 128, 0);
                });
            }
        });
        barrier();
        let dr = (w * 8 + u) * 4;
        let mut s = [[[0.0f32; 4]; 4]; 2];
        e16!(a, {
            let k = i * 128 + a as u32 * 8 + l * 2;
            let mut e = [false; 2];
            let mut f = [false; 2];
            e2!(r, {
                let live = read.add(((j0 + r as u32) * cap + k) as usize);
                e[r] = *live != 0 && k < n0 + r as u32;
                f[r] = *live.add(1) != 0 && k + 1 < n0 + r as u32;
            });
            let src = val.add(((g * cap + k) * 128 + dr) as usize);
            let left = if e[0] || e[1] {
                global(src, 0)
            } else {
                [0u32; 4]
            };
            let right = if f[0] || f[1] {
                global(src, 128)
            } else {
                [0u32; 4]
            };
            e2!(r, {
                let prob = ld(sh + r as u32 * 2048 + u * 16 + a as u32 * 128 + l * 4);
                e4!(b, {
                    let x = if e[r] { left[b] } else { 0 };
                    let y = if f[r] { right[b] } else { 0 };
                    let aa = permute::<0x5410>(x, y);
                    let bb = permute::<0x7632>(x, y);
                    s[r][b] = mma8(aa, bb, prob, s[r][b]);
                });
            });
        });
        e2!(r, {
            let m = (n0 + 127 + r as u32) / 128;
            if i < m {
                let dst = out.add(
                    ((((j0 + r as u32) * nt + i) * 16 + g * 8 + l * 2) * 256 + dr * 2) as usize,
                );
                e2!(a, {
                    let b = s[r][2 * a];
                    let c = s[r][2 * a + 1];
                    save(dst, a as u32 * 4, [b[0], b[2], c[0], c[2]]);
                    save(dst, a as u32 * 4 + 256, [b[1], b[3], c[1], c[3]]);
                });
            }
        });
        i += _grid_dim_z();
        if i < m1 {
            barrier();
        }
    }
}
