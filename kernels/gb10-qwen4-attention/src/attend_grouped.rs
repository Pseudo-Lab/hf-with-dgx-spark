//! Full-prompt QSA. Assign 32 or 16 query rows to
//! 4 or 2 positions x 8 heads of one KV group. Reuse the same mask word
//! across dot products and skip a key fragment only if it contributes
//! to none of the positions. Preserve the arithmetic and signed
//! zero rules of attend_sparse. The caller retains the base path if
//! this kernel fails its separate check.
use super::{barrier, dot, ex2, flip, g2s, global, inv, lv, mma8, pair, peak, st, store4, update};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn union_mask(x: u32) -> u32 {
    let v: u32;
    asm!("redux.sync.or.b32 {v},{x},0xffffffff;",v=out(reg32)v,x=in(reg32)x,options(nostack,nomem));
    v
}

/// # Safety
/// Same packed buffers and grid as attend_sparse: n/32 by 16 CTAs,
/// 128 threads, n padded to 128. No suffix or extra grid rows.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attend_grouped(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
) {
    compute::<2, false, false, false>(query, key, value, mask, out);
}

/// Divide the 64 value channels of a warp into two 32-channel passes.
/// A pass needs half the intermediate FP32 accumulator storage. Both
/// passes use the full, ordered 128-key reduction before the old FMA.
///
/// # Safety
/// Use the same buffers, strides and launch dimensions as attend_grouped.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attend_channels(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
) {
    compute::<2, true, false, false>(query, key, value, mask, out);
}

/// Bound the live Q/K fragments. Keep the ordered reduction over
/// all eight 32-channel fragments, four fragments per loop iteration.
///
/// # Safety
/// Use the exact launch contract of attend_grouped.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attend_bands(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
) {
    compute::<2, true, true, false>(query, key, value, mask, out);
}

/// Cover two positions of a KV head. Iterate the four probability
/// fragments in order with all 64 value channels live per warp.
///
/// # Safety
/// Same buffers and threads as attend_grouped. Double the X grid to
/// n/16. A mismatched grid changes the inferred input length.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attend_pairs(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
) {
    compute::<1, false, false, false>(query, key, value, mask, out);
}

/// Four positions and 64 output channels per warp. Pack values
/// by groups of eight keys. The zero markers share the live bitset.
///
/// # Safety
/// As for attend_grouped but V must use the eight-key layout produced
/// by prep(..., narrow=True). The old layout has the same byte size.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attend_bands8(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
) {
    compute::<2, false, true, true>(query, key, value, mask, out);
}

/// Two positions. Walk the live fragments directly and insert a zero
/// MMA only where consecutive fragments have a gap or the last one
/// omits the end of this tile.
///
/// # Safety
/// As for attend_bands8, with twice the X grid (n/16).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attend_pairs8(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
) {
    compute::<1, false, true, true>(query, key, value, mask, out);
}

#[inline(always)]
unsafe fn compute<const H: usize, const SPLIT: bool, const LOOP_K: bool, const VALUES8: bool>(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
) {
    const {
        assert!(!VALUES8 || !SPLIT);
    }
    // H is the number of m16 row groups. Make each index a constant
    // so all accumulators stay in registers in both specializations.
    macro_rules! rows {
        ($a:ident, $body:block) => {{
            let $a:usize=0;
            $body
            if H==2 {
               let $a:usize=1;
               $body
            }
        }};
    }
    let positions = H as u32 * 2;
    let base: u32;
    if H == 1 {
        asm!("{{.shared .align 16 .b8 scratch[12800];mov.u32 {p},scratch;}}",p=out(reg32)base,options(nostack));
    } else {
        asm!("{{.shared .align 16 .b8 scratch[25600];mov.u32 {p},scratch;}}",p=out(reg32)base,options(nostack));
    }
    let tid = _thread_idx_x();
    let w = tid / 32;
    let t = tid % 32;
    let l = t % 4;
    let u = t / 4;
    let m = H as u32 * 16;
    let bx = _block_idx_x();
    let h = _block_idx_y();
    let n = _grid_dim_x() * m;
    // Keep one query in each MMA row. Adjacent positions
    // share a causal cutoff tile (2 and 4 divide 128). Query heads
    // within each group share the KV and mask buffers. Assign the
    // long causal reductions first to limit the final wave of CTAs.
    let row0 = n - positions * (1 + bx + (h & 7) * _grid_dim_x());
    let g = h / 8;
    // Scratch holds m x 128 BF16 probabilities, four maxima and
    // four partial sums per row, and m x 256 resident BF16 queries.
    let sb = base;
    let mx = sb + m * 256;
    let sm = mx + m * 16;
    let qb = sm + m * 16;
    {
        for j in 0..(H * 4) {
            let pos = j as u32 * 128 + tid;
            let local = (pos / 4) % m;
            let offset = ((g * 8 + local / positions) * 8 + pos / (m * 4)) * n * 16
                + (row0 + local % positions) * 16
                + pos % 4 * 4;
            g2s(qb + pos * 16, query, offset);
        }
        asm!(
            "cp.async.commit_group; cp.async.wait_group 0;",
            options(nostack)
        );
        barrier();
    }
    // Static trips in PTX keep LLVM from duplicating all loop bodies.
    // The values are fixed for every thread and input.
    let qk_steps = if LOOP_K {
        let count: u32;
        asm!("mov.u32 {n},8;",n=out(reg32)count,options(nostack,nomem));
        count
    } else {
        8
    };
    let value_steps = if H == 1 {
        let count: u32;
        asm!("mov.u32 {n},4;",n=out(reg32)count,options(nostack,nomem));
        count
    } else {
        4
    };
    let mut prior = [[[0.0f32; 4]; 8]; H];
    let mut peak_row = [[f32::NEG_INFINITY; 2]; H];
    let mut norm = [[0.0f32; 2]; H];
    let mut i = 0;
    // Each warp first owns 32 keys. No row in this CTA can see a
    // later 128-key tile, even in the final partial query block.
    while i <= row0 / 128 {
        let mut z = [[[0.0f32; 4]; 4]; H];
        // One warp covers 32 keys across all query rows. A zero
        // mask in every lane makes each of its attention logits -inf.
        // All eight lanes for a position observe the same mask.
        // All warps see all positions and agree on skipping
        // both barriers even for the final partial query tile.
        let row = row0 + u % positions;
        let raw = *mask.add((i * n + row) as usize);
        let bits = raw >> (w * 8 + l / 2);
        let all = union_mask(raw);
        // Keep the initial and final epilogues and the FMA's +0.
        if i > 0 && i + 1 < n / 128 && all == 0 {
            rows!(a, {
                e8!(j, {
                    e4!(c, {
                        prior[a][j][c] += 0.0;
                    });
                });
            });
            i += 1;
            continue;
        }
        let selected_bits = (all >> (w * 8)) & 255;
        // Each bit covers four consecutive keys. If all positions
        // omit both bits of a key fragment, no lane can consume its
        // score. Preserve all K=8 steps for every retained dot.
        e4!(j, {
            if selected_bits & (3 << (j * 2)) != 0 {
                macro_rules! fragment {
                    ($index:expr) => {{
                        let step: u32 = $index;
                        let kv = global(
                            key,
                            ((g * 8 + step) * n + i * 128 + w * 32 + j as u32 * 8) * 16 + t * 4,
                        );
                        rows!(a, {
                            let slot = a as u32 * 16 * 16 + t * 4;
                            let addr = qb + 4 * (step * m * 16 + slot);
                            let left = lv(addr);
                            let right = lv(addr + 8 * 16 * 4);
                            z[a][j] = dot(left, right, kv, z[a][j]);
                        });
                    }};
                }
                if LOOP_K {
                    let mut start = 0;
                    while start < qk_steps {
                        fragment!(start);
                        fragment!(start + 1);
                        fragment!(start + 2);
                        fragment!(start + 3);
                        start += 4;
                    }
                } else {
                    e8!(panel, {
                        fragment!(panel as u32);
                    });
                }
            }
        });
        rows!(a, {
            e2!(r, {
                let record = a as u32 * 2 + r as u32;
                let mut best = f32::NEG_INFINITY;
                e4!(j, {
                    let ok = bits & (1 << (2 * j)) != 0;
                    let offset = i * 128 + w * 32 + j as u32 * 8 + l * 2;
                    e2!(c, {
                        let val = if ok && (i < row0 / 128 || offset + c as u32 <= row) {
                            z[a][j][2 * r + c] * 0.0625 * core::f32::consts::LOG2_E
                        } else {
                            f32::NEG_INFINITY
                        };
                        best = peak(best, val);
                        z[a][j][2 * r + c] = val;
                    });
                });
                best = peak(best, flip::<1>(best));
                best = peak(best, flip::<2>(best));
                if l == 0 {
                    st(mx + record * 128 + (u * 16 + w * 4), best.to_bits());
                }
            });
        });
        barrier();
        // Within each warp: eight probabilities per lane, then
        // neighboring lanes, then pairs of lanes. Reduce the four
        // warp contributions sequentially onto the previous mass.
        let mut ratios = [[0.0f32; 2]; H];
        rows!(a, {
            e2!(r, {
                let record = a as u32 * 2 + r as u32;
                let old = peak_row[a][r];
                let best = {
                    let v = lv(mx + record * 128 + u * 16);
                    let a = peak(f32::from_bits(v[0]), f32::from_bits(v[1]));
                    let b = peak(f32::from_bits(v[2]), f32::from_bits(v[3]));
                    peak(peak(a, b), old)
                };
                let ratio = if best > old { ex2(old - best) } else { 1.0 };
                let subtract = if best == f32::NEG_INFINITY { 0.0 } else { best };
                let mut sum = 0.0f32;
                let mut probs = [0u32; 4];
                e4!(j, {
                    let x = ex2(z[a][j][r * 2] - subtract);
                    let y = ex2(z[a][j][r * 2 + 1] - subtract);
                    sum = (sum + x) + y;
                    probs[j] = pair(x, y);
                });
                if VALUES8 {
                    // Store one word per lane per octet for the sparse walk.
                    e4!(j, {
                        let slot = 4 * w + j as u32;
                        st(sb + (slot * m * 4 + record * 32 + t) * 4, probs[j]);
                    });
                } else {
                    store4(sb + (w * m * 4 + record * 32 + t) * 16, probs);
                }
                sum += flip::<1>(sum);
                sum += flip::<2>(sum);
                if l == 0 {
                    st(sm + record * 128 + (u * 16 + w * 4), sum.to_bits());
                }
                peak_row[a][r] = best;
                ratios[a][r] = ratio;
            });
        });
        barrier();
        let last = i + 1 == n / 128;
        let mut alpha = [[0.0f32; 2]; H];
        rows!(a, {
            e2!(r, {
                let record = a as u32 * 2 + r as u32;
                norm[a][r] = {
                    let v = lv(sm + record * 128 + u * 16);
                    let x = norm[a][r] * ratios[a][r];
                    (((x + f32::from_bits(v[0])) + f32::from_bits(v[1])) + f32::from_bits(v[2]))
                        + f32::from_bits(v[3])
                };
                alpha[a][r] = if last { inv(norm[a][r]) } else { 1.0 };
            });
        });
        // Warps now own 64 output channels apiece. Probabilities
        // are rounded to BF16 before multiplying by V.
        // Only a tile's output columns are independent. Splitting the K
        // reduction or changing the normalization point would alter bits.
        macro_rules! panel {
            ($first:expr, $width:expr, $cols:ident) => {{
                let mut term = [[[0.0f32; 4]; $width]; H];
                macro_rules! partial {
                    ($idx:expr) => {{
                        let step: u32 = $idx;
                        if (all >> (step * 8)) & 255 != 0 {
                            let mut p = [[[0u32; 4]; 2]; H];
                            rows!(a, {
                                e2!(r, {
                                    let row = a as u32 * 2 + r as u32;
                                    p[a][r] = lv(sb + (step * m * 4 + row * 32 + t) * 16);
                                });
                            });
                            $cols!(off, {
                                let j = $first + off;
                                let v = global(
                                    value,
                                    (((g * (n / 32) + 4 * i + step) * 256 + w * 64 + j as u32 * 8)
                                        * 16)
                                        + t * 4,
                                );
                                rows!(a, {
                                    term[a][off] = dot(p[a][0], p[a][1], v, term[a][off]);
                                });
                            });
                        } else {
                            // One zero MMA reproduces the -0 to +0 transition.
                            $cols!(off, {
                                rows!(a, {
                                    term[a][off] = mma8(0, 0, 0, term[a][off]);
                                });
                            });
                        }
                    }};
                }
                if VALUES8 {
                    // A retained octet uses the original K=8 MMA, in order.
                    // A run of omitted octets contributes only +0. Keep one
                    // zero MMA to reproduce a possible -0 -> +0 transition.
                    // Leading zeros cannot change the initial +0.
                    macro_rules! zero {
                        () => {{
                            $cols!(off, {
                                rows!(a, {
                                    term[a][off] = mma8(0, 0, 0, term[a][off]);
                                });
                            });
                        }};
                    }
                    // Two mask bits per octet. The low bit of each pair
                    // represents its union over all positions in the CTA.
                    let active = (all | (all >> 1)) & 0x55555555;
                    // For H=2, include the successor of each live octet.
                    // Shift out the successor of octet 15. An already
                    // live successor consumes its own data exactly once.
                    let mut walk = if H == 2 {
                        active | (active << 2)
                    } else {
                        active
                    };
                    let mut next = 16;
                    while walk != 0 {
                        let bit = walk.trailing_zeros();
                        let slot = bit >> 1;
                        if H == 2 && active & (1 << bit) == 0 {
                            zero!();
                        } else {
                            let mut p = [[0u32; 2]; H];
                            rows!(a, {
                                e2!(r, {
                                    let row = a as u32 * 2 + r as u32;
                                    let index = slot * m * 4 + row * 32 + t;
                                    p[a][r] = super::ld(sb + index * 4);
                                });
                            });
                            // The two 32-column panels each have 32 lanes
                            // of four u32s. Each u32 holds two BF16 keys.
                            let octet = g * (n / 8) + 16 * i + slot;
                            let index = (octet * 8 + w * 2) * 128 + t * 4;
                            let left = global(value, index);
                            let right = global(value, index + 128);
                            if H == 1 && next < slot {
                                zero!();
                            }
                            $cols!(off, {
                                let v = if off < 4 {
                                    left[off % 4]
                                } else {
                                    right[off % 4]
                                };
                                rows!(a, {
                                    term[a][off] = mma8(p[a][0], p[a][1], v, term[a][off]);
                                });
                            });
                        }
                        next = slot + 1;
                        walk &= walk - 1;
                    }
                    if H == 1 && next < 16 {
                        zero!();
                    }
                } else if H == 1 {
                    let mut idx = 0;
                    while idx < value_steps {
                        partial!(idx);
                        idx += 1;
                    }
                } else {
                    e4!(vstep, {
                        partial!(vstep as u32);
                    });
                }
                rows!(a, {
                    $cols!(off, {
                        let j = $first + off;
                        e4!(c, {
                            prior[a][j][c] = update(
                                prior[a][j][c],
                                term[a][off][c],
                                ratios[a][c / 2],
                                alpha[a][c / 2],
                                i == 0,
                                last,
                            );
                        });
                    });
                });
            }};
        }
        if SPLIT {
            panel!(0, 4, e4);
            panel!(4, 4, e4);
        } else {
            panel!(0, 8, e8);
        }
        i += 1;
    }
    rows!(a, {
        e2!(r, {
            let pos = row0 + u % positions;
            // An omitted masked final tile would have normalized
            // the intermediate FP32 sum here. Never fold this into
            // the last visible tile's special FMA.
            let alpha = if i < n / 128 { inv(norm[a][r]) } else { 1.0 };
            e8!(j, {
                let x = prior[a][j][r * 2] * alpha;
                let y = prior[a][j][r * 2 + 1] * alpha;
                // The omitted final tile contributes +0. In the reference
                // epilogue this addition follows FP32 normalization and
                // changes an underflowed -0 to +0. A computed final tile
                // can legitimately produce -0. Leave that sign intact.
                let x = if i < n / 128 { x + 0.0 } else { x };
                let y = if i < n / 128 { y + 0.0 } else { y };
                let h = g * 8 + (a as u32 * 2 + r as u32) * (8 / positions) + u / positions;
                let off = ((pos * 16 + h) * 128 + w * 32 + j as u32 * 4 + l) as usize;
                *out.add(off) = pair(x, y);
            });
        });
    });
}
