//! Qwen 4 prefix attention on SM 12.1. The grid has 16 or 32 queries per
//! block, 16 query heads, eight sharing one KV head. A group bit covers
//! four adjacent keys, with a separate causal comparison per key.
//!
//! Match the pinned efficient attention kernel's two K=8 products,
//! online softmax, and distinct intermediate and final epilogues.
//! The Python caller supplies padded, immutable inputs in MMA order.
use core::arch::{asm, nvptx::*};

use super::tiles::{barrier, fma, global, ld, lv, st, store4};

#[inline(always)]
unsafe fn g2s(base: u32, p: *const u32, off: u32) {
    asm!("cp.async.cg.shared.global [{dst}],[{src}],16;",dst=in(reg32)base,src=in(reg64)p.add(off as usize),options(nostack));
}
#[inline(always)]
pub(super) unsafe fn pair(a: f32, b: f32) -> u32 {
    let z: u32;
    asm!("cvt.rn.bf16x2.f32 {z},{b},{a};",a=in(reg32)a,b=in(reg32)b,z=out(reg32)z,options(nomem,nostack,pure));
    z
}
#[inline(always)]
pub(super) unsafe fn ex2(x: f32) -> f32 {
    let z: f32;
    let y = if x < -126.0 { x * 0.5 } else { x };
    asm!("ex2.approx.ftz.f32 {v},{y};",v=out(reg32)z,y=in(reg32)y,options(nostack,nomem,pure));
    if x < -126.0 {
        z * z
    } else {
        z
    }
}
#[inline(always)]
pub(super) unsafe fn flip<const K: u32>(x: f32) -> f32 {
    let y: f32;
    asm!("shfl.sync.bfly.b32 {v},{x},{k},31,0xffffffff;",v=out(reg32)y,x=in(reg32)x,k=const K,options(nostack));
    y
}
#[inline(always)]
pub(super) unsafe fn peak(a: f32, b: f32) -> f32 {
    let v: f32;
    asm!("max.f32 {v},{a},{b};",a=in(reg32)a,b=in(reg32)b,v=out(reg32)v,options(nomem,nostack,pure));
    v
}
#[inline(always)]
unsafe fn inv(x: f32) -> f32 {
    let v: f32;
    asm!("div.rn.f32 {v},0f3f800000,{x};",x=in(reg32)if x==0.0{1.0}else{x},v=out(reg32)v,options(nomem,nostack,pure));
    v
}
#[inline(always)]
pub(super) unsafe fn mma8(a: u32, b: u32, c: u32, s: [f32; 4]) -> [f32; 4] {
    let x: f32;
    let y: f32;
    let z: f32;
    let w: f32;
    asm!("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {{{x},{y},{z},{w}}},{{{a},{b}}},{{{c}}},{{{l},{m},{n},{o}}};",
        x=out(reg32)x,y=out(reg32)y,z=out(reg32)z,w=out(reg32)w,a=in(reg32)a,b=in(reg32)b,c=in(reg32)c,l=in(reg32)s[0],m=in(reg32)s[1],n=in(reg32)s[2],o=in(reg32)s[3],options(nostack,nomem,pure));
    [x, y, z, w]
}
#[inline(always)]
unsafe fn mx4(sh: u32) -> f32 {
    let a = f32::from_bits(ld(sh));
    let b = f32::from_bits(ld(sh + 32));
    let c = f32::from_bits(ld(sh + 64));
    let d = f32::from_bits(ld(sh + 96));
    peak(peak(a, b), peak(c, d))
}
#[inline(always)]
unsafe fn sum4(sh: u32, x: f32) -> f32 {
    let a = f32::from_bits(ld(sh));
    let b = f32::from_bits(ld(sh + 32));
    let c = f32::from_bits(ld(sh + 64));
    let d = f32::from_bits(ld(sh + 96));
    (((x + a) + b) + c) + d
}
#[inline(always)]
unsafe fn update(old: f32, v: f32, mul: f32, a: f32, first: bool, last: bool) -> f32 {
    if last {
        if first {
            v * a
        } else {
            fma(v, a, old * (a * mul))
        }
    } else if first {
        v
    } else {
        fma(old, mul, v)
    }
}
// Complete unrolling keeps score, probability and accumulator fragments
// in registers. Each body has a separate scope for the index.
macro_rules! lanes {
    ($idx:ident,$body:block, $($value:expr),+) => {
        $({ let $idx:usize=$value; $body })+
    };
}
macro_rules! e2 {
    ($i:ident,$body:block) => {
        lanes!($i, $body, 0, 1)
    };
}
macro_rules! e4 {
    ($i:ident,$body:block) => {
        lanes!($i, $body, 0, 1, 2, 3)
    };
}
macro_rules! e8 {
    ($i:ident,$body:block) => {
        lanes!($i, $body, 0, 1, 2, 3, 4, 5, 6, 7)
    };
}

// Sm80 efficient attention in the pinned build advances both products in
// groups of eight. A K=16 instruction changes the BF16 output in real layers.
#[inline(always)]
unsafe fn dot(a: [u32; 4], b: [u32; 4], c: [u32; 4], mut s: [f32; 4]) -> [f32; 4] {
    e4!(i, {
        s = mma8(a[i], b[i], c[i], s);
    });
    s
}

#[inline(always)]
unsafe fn any_group(x: u32) -> bool {
    let bits: u32;
    asm!("{{.reg .pred p; setp.ne.u32 p,{x},0; vote.sync.ballot.b32 {v},p,0xffffffff;}}",x=in(reg32)x,v=out(reg32)bits,options(nostack));
    bits != 0
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn attend(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
) {
    compute::<false, false, 2, false>(query, key, value, mask, out, 0)
}

/// Same interface as attend. Stage a warp's four keys together and
/// traverse the reduction panels in the original order. Interleave the
/// four BF16 probability pairs used by each value load in shared memory.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attend_prefetch(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
) {
    compute::<true, false, 2, false>(query, key, value, mask, out, 0)
}

/// Full prefill with a shared 4-word map of selected value panels.
/// As with attend_prefetch, each of the 16 grid rows must be launched.
/// All inputs, particularly V, must pass the finite range check.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attend_sparse(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
) {
    compute::<true, true, 2, true>(query, key, value, mask, out, 0)
}

/// Run only the suffix. All memory addresses and the final rounding
/// condition must refer to the original padded length, not the suffix.
/// SAFETY: start is 128-aligned, strictly below N. The host allocates
/// output for the full prompt and launches (N-start)/32 x 16 CTAs.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attend_tail(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
    start: u64,
) {
    compute::<false, false, 2, false>(query, key, value, mask, out, start as u32)
}

/// Sparse suffix only. The same safety contract as attend_tail plus
/// checked, finite values. Warps retain their original query order.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attend_sparse_tail(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
    start: u64,
) {
    compute::<true, true, 2, false>(query, key, value, mask, out, start as u32)
}

/// Use two independent 16-query CTAs in place of each 32-query CTA.
/// SAFETY: launch (N-start)/16 x 16 blocks. Same checks as attend_sparse_tail.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn attend_short_tail(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
    start: u64,
) {
    compute::<true, true, 1, false>(query, key, value, mask, out, start as u32)
}

#[inline(always)]
unsafe fn compute<const PIPE: bool, const SPARSE: bool, const H: usize, const PAIR: bool>(
    query: *const u32,
    key: *const u32,
    value: *const u32,
    mask: *const u32,
    out: *mut u32,
    start: u32,
) {
    // Keep both tile heights fully unrolled. H is 1 or 2. Each
    // 16-query panel owns one BF16 MMA result per value fragment.
    macro_rules! panels {
        ($idx:ident,$body:block) => {{
            lanes!($idx, $body, 0);
            if H == 2 {
                lanes!($idx, $body, H - 1);
            }
        }};
    }
    let base: u32;
    if H == 1 {
        asm!("{{.shared .align 16 .b8 scratch[12816];mov.u32 {p},scratch;}}",p=out(reg32)base,options(nostack));
    } else if SPARSE {
        asm!("{{.shared .align 16 .b8 scratch[25616];mov.u32 {p},scratch;}}",p=out(reg32)base,options(nostack));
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
    // Adjacent blocks process two heads sharing the same mask and KV.
    // Flatten each pair of rows and unfold it in the opposite order.
    let (bx, h) = if PAIR {
        let id = bx + (h & 1) * _grid_dim_x();
        (id / 2, (h & !1) | (id & 1))
    } else {
        (bx, h)
    };
    let n = start + _grid_dim_x() * m;
    let row0 = start + bx * m;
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
            let offset = (h * 8 + pos / (m * 4)) * n * 16 + row0 * 16 + pos % (m * 4) * 4;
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
        // Each warp sees the same 32 complete mask words. Only the
        // byte used to select this warp's 32 keys is warp-specific.
        let mut whole = 0u32;
        let mut chosen = 0u32;
        let mut groups = [[0u32; 2]; H];
        if PIPE {
            panels!(a, {
                e2!(r, {
                    let row = row0 + (a as u32 * 2 + r as u32) * 8 + u;
                    let raw = *mask.add((i * n + row) as usize);
                    whole |= raw;
                    let word = raw >> (w * 8);
                    groups[a][r] = word;
                    chosen |= word;
                });
            });
        }
        // Uniform across the CTA even for partial query tiles. Skipping
        // both barriers is safe only for a completely empty tile. Keep
        // the first and last epilogues, and the intermediate FMA's +0.
        if SPARSE && i > 0 && i + 1 < n / 128 && !any_group(whole) {
            panels!(a, {
                e8!(j, {
                    e4!(c, {
                        prior[a][j][c] += 0.0;
                    });
                });
            });
            i += 1;
            continue;
        }
        let selected = PIPE && any_group(chosen & 255);
        if SPARSE && t == 0 {
            st(base + H as u32 * 12800 + w * 4, selected as u32);
        }
        if !PIPE {
            for step in 0..8 {
                let mut qv = [[[0u32; 4]; 2]; H];
                panels!(a, {
                    e2!(r, {
                        let slot = (a as u32 * 16 + r as u32 * 8) * 16 + t * 4;
                        qv[a][r] = lv(qb + 4 * (step * m * 16 + slot));
                    });
                });
                e4!(j, {
                    let kv = global(
                        key,
                        ((g * 8 + step) * n + i * 128 + w * 32 + j as u32 * 8) * 16 + t * 4,
                    );
                    panels!(a, {
                        z[a][j] = dot(qv[a][0], qv[a][1], kv, z[a][j]);
                    });
                });
            }
        } else if selected {
            // Each product still advances in K=8 steps. Reading the
            // four key fragments first exposes independent memory loads.
            e8!(panel, {
                let step = panel as u32;
                let mut keys = [[0u32; 4]; 4];
                e4!(j, {
                    keys[j] = global(
                        key,
                        ((g * 8 + step) * n + i * 128 + w * 32 + j as u32 * 8) * 16 + t * 4,
                    );
                });
                panels!(a, {
                    let mut qv = [[0u32; 4]; 2];
                    e2!(r, {
                        let slot = (a as u32 * 16 + r as u32 * 8) * 16 + t * 4;
                        qv[r] = lv(qb + 4 * (step * m * 16 + slot));
                    });
                    e4!(j, {
                        z[a][j] = dot(qv[0], qv[1], keys[j], z[a][j]);
                    });
                });
            });
        }
        panels!(a, {
            e2!(r, {
                let record = a as u32 * 2 + r as u32;
                let row = row0 + record * 8 + u;
                let bits = if PIPE {
                    groups[a][r] >> (l / 2)
                } else {
                    *mask.add((i * n + row) as usize) >> (w * 8 + l / 2)
                };
                let mut best = f32::NEG_INFINITY;
                e4!(j, {
                    let ok = bits & (1 << (2 * j)) != 0;
                    let offset = i * 128 + w * 32 + j as u32 * 8 + l * 2;
                    e2!(c, {
                        let val = if ok && ((PIPE && i < row0 / 128) || offset + c as u32 <= row) {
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
                    st(mx + record * 128 + w * 32 + u * 4, best.to_bits());
                }
            });
        });
        barrier();
        // Within each warp: eight probabilities per lane, then
        // neighboring lanes, then pairs of lanes. Reduce the four
        // warp contributions sequentially onto the previous mass.
        // The first barrier published the four flags. Load before the
        // second barrier so the next iteration can overwrite them.
        let active = if SPARSE {
            lv(base + H as u32 * 12800)
        } else {
            [1; 4]
        };
        let mut ratios = [[0.0f32; 2]; H];
        panels!(a, {
            e2!(r, {
                let record = a as u32 * 2 + r as u32;
                let old = peak_row[a][r];
                let best = peak(mx4(mx + record * 128 + u * 4), old);
                let ratio = if best > old { ex2(old - best) } else { 1.0 };
                let subtract = if best == f32::NEG_INFINITY { 0.0 } else { best };
                let mut sum = 0.0f32;
                let mut probs = [0u32; 4];
                e4!(j, {
                    let x = ex2(z[a][j][r * 2] - subtract);
                    let y = ex2(z[a][j][r * 2 + 1] - subtract);
                    sum = (sum + x) + y;
                    if PIPE {
                        probs[j] = pair(x, y);
                    } else {
                        st(
                            sb + ((w * 4 + j as u32) * m * 4 + record * 32 + t) * 4,
                            pair(x, y),
                        );
                    }
                });
                if PIPE {
                    store4(sb + (w * m * 4 + record * 32 + t) * 16, probs);
                }
                sum += flip::<1>(sum);
                sum += flip::<2>(sum);
                if l == 0 {
                    st(sm + record * 128 + w * 32 + u * 4, sum.to_bits());
                }
                peak_row[a][r] = best;
                ratios[a][r] = ratio;
            });
        });
        barrier();
        let last = i + 1 == n / 128;
        let mut alpha = [[0.0f32; 2]; H];
        panels!(a, {
            e2!(r, {
                let record = a as u32 * 2 + r as u32;
                norm[a][r] = sum4(sm + record * 128 + u * 4, norm[a][r] * ratios[a][r]);
                alpha[a][r] = if last { inv(norm[a][r]) } else { 1.0 };
            });
        });
        // Warps now own 64 output channels apiece. Probabilities
        // are rounded to BF16 before multiplying by V.
        let mut term = [[[0.0f32; 4]; 8]; H];
        macro_rules! accumulate {
            ($step:expr) => {{
                let step: u32 = $step;
                let mut p = [[[0u32; 4]; 2]; H];
                panels!(a, {
                    e2!(r, {
                        if PIPE {
                            let row = a as u32 * 2 + r as u32;
                            p[a][r] = lv(sb + (step * m * 4 + row * 32 + t) * 16);
                        } else {
                            e4!(s, {
                                p[a][r][s] = ld(sb
                                    + ((step * 4 + s as u32) * m * 4
                                        + (a as u32 * 2 + r as u32) * 32
                                        + t)
                                        * 4);
                            });
                        }
                    });
                });
                e8!(j, {
                    let v = global(
                        value,
                        (((g * (n / 32) + 4 * i + step) * 256 + w * 64 + j as u32 * 8) * 16)
                            + t * 4,
                    );
                    panels!(a, {
                        term[a][j] = dot(p[a][0], p[a][1], v, term[a][j]);
                    });
                });
            }};
        }
        if PIPE {
            e4!(panel, {
                if active[panel] != 0 {
                    accumulate!(panel as u32);
                } else {
                    // A zero product maps a -0 accumulator to +0 on GB10.
                    // A single empty MMA retains that transition. Repeating
                    // it for the other three K=8 slices is idempotent.
                    e8!(j, {
                        panels!(a, {
                            term[a][j] = mma8(0, 0, 0, term[a][j]);
                        });
                    });
                }
            });
        } else {
            for step in 0..4 {
                accumulate!(step);
            }
        }
        panels!(a, {
            e8!(j, {
                e4!(c, {
                    prior[a][j][c] = update(
                        prior[a][j][c],
                        term[a][j][c],
                        ratios[a][c / 2],
                        alpha[a][c / 2],
                        i == 0,
                        last,
                    );
                });
            });
        });
        i += 1;
    }
    panels!(a, {
        e2!(r, {
            let pos = row0 + (a as u32 * 2 + r as u32) * 8 + u;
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
                let off = ((pos * 16 + h) * 128 + w * 32 + j as u32 * 4 + l) as usize;
                *out.add(off) = pair(x, y);
            });
        });
    });
}

#[path = "attend_grouped.rs"]
mod grouped;
