//! Full-prompt QSA. Keep a 32-row query tile, but assign it to
//! 4 positions x 8 heads of one KV group. Reuse the same mask word
//! across dot products and skip a key fragment only if it contributes
//! to none of the four positions. Preserve the arithmetic and signed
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
    compute::<false>(query, key, value, mask, out);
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
    compute::<true>(query, key, value, mask, out);
}

#[inline(always)]
unsafe fn compute<const SPLIT: bool>(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
) {
    const H: usize = 2;
    let base: u32;
    asm!("{{.shared .align 16 .b8 scratch[25600];mov.u32 {p},scratch;}}",p=out(reg32)base,options(nostack));
    let tid = _thread_idx_x();
    let w = tid / 32;
    let t = tid % 32;
    let l = t % 4;
    let u = t / 4;
    let m = H as u32 * 16;
    let bx = _block_idx_x();
    let h = _block_idx_y();
    let n = _grid_dim_x() * m;
    // Keep one query in each MMA row. Four adjacent positions
    // share the causal cutoff tile (4 divides 128). Query heads
    // within each group share the KV and mask buffers. Assign the
    // long causal reductions first to limit the final wave of CTAs.
    let row0 = n - 4 * (1 + bx + (h & 7) * _grid_dim_x());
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
            let offset = ((g * 8 + local / 4) * 8 + pos / (m * 4)) * n * 16
                + (row0 + local % 4) * 16
                + pos % 4 * 4;
            g2s(qb + pos * 16, query, offset);
        }
        asm!(
            "cp.async.commit_group; cp.async.wait_group 0;",
            options(nostack)
        );
        barrier();
    }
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
        // All warps see all four rows and agree on skipping
        // both barriers even for the final partial query tile.
        let row = row0 + u % 4;
        let raw = *mask.add((i * n + row) as usize);
        let bits = raw >> (w * 8 + l / 2);
        let all = union_mask(raw);
        // Keep the initial and final epilogues and the FMA's +0.
        if i > 0 && i + 1 < n / 128 && all == 0 {
            e2!(a, {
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
        // Each bit covers four consecutive keys. If all four rows
        // omit both bits of a key fragment, no lane can consume its
        // score. Preserve all K=8 steps for every retained dot.
        e4!(j, {
            if selected_bits & (3 << (j * 2)) != 0 {
                e8!(panel, {
                    let step = panel as u32;
                    let kv = global(
                        key,
                        ((g * 8 + step) * n + i * 128 + w * 32 + j as u32 * 8) * 16 + t * 4,
                    );
                    e2!(a, {
                        let slot = a as u32 * 16 * 16 + t * 4;
                        let addr = qb + 4 * (step * m * 16 + slot);
                        let left = lv(addr);
                        let right = lv(addr + 8 * 16 * 4);
                        z[a][j] = dot(left, right, kv, z[a][j]);
                    });
                });
            }
        });
        e2!(a, {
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
        let active = [all & 255, all & 0xff00, all & 0xff0000, all & 0xff000000];
        let mut ratios = [[0.0f32; 2]; H];
        e2!(a, {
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
                store4(sb + (w * m * 4 + record * 32 + t) * 16, probs);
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
        e2!(a, {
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
                e4!(step, {
                    if active[step] != 0 {
                        let mut p = [[[0u32; 4]; 2]; H];
                        e2!(a, {
                            e2!(r, {
                                let row = a as u32 * 2 + r as u32;
                                p[a][r] = lv(sb + (step as u32 * m * 4 + row * 32 + t) * 16);
                            });
                        });
                        $cols!(off, {
                            let j = $first + off;
                            let v = global(
                                value,
                                (((g * (n / 32) + 4 * i + step as u32) * 256
                                    + w * 64
                                    + j as u32 * 8)
                                    * 16)
                                    + t * 4,
                            );
                            e2!(a, {
                                term[a][off] = dot(p[a][0], p[a][1], v, term[a][off]);
                            });
                        });
                    } else {
                        // One zero MMA reproduces the -0 to +0 transition.
                        $cols!(off, {
                            e2!(a, {
                                term[a][off] = mma8(0, 0, 0, term[a][off]);
                            });
                        });
                    }
                });
                e2!(a, {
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
    e2!(a, {
        e2!(r, {
            let pos = row0 + u % 4;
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
                let h = g * 8 + (a as u32 * 2 + r as u32) * 2 + u / 4;
                let off = ((pos * 16 + h) * 128 + w * 32 + j as u32 * 4 + l) as usize;
                *out.add(off) = pair(x, y);
            });
        });
    });
}
