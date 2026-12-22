//! Normalize, form two 64x64 products and solve for both right-hand
//! sides without materializing a global K-beta, V-beta or system array.
//! One CTA per (head,chunk) for a single Qwen4 prefill stream.
//!
//! Safety: launch 32 * ceil(tokens/64) blocks of 256 threads. Set
//! control=tokens in 256..=32768. The raw BF16 inputs have 8192
//! elements per token, with contiguous heads (16 Q/K, 32 V) of 128
//! elements. A batched launch uses grid.y rows, each with exactly 64 or 128 tokens.
//! Every listed shape then applies to one such row. Q and K start on 8-byte boundaries. Beta is [tokens,32].
//! All FP32 buffers below are per block, aligned to 16 bytes, and
//! independent of the four inputs. Each multiplier has 64 entries,
//! pair and intra have 64*64. The output Q/K each have 64*128,
//! solved keys/values each have 128*64 in transposed storage.
use super::solve::{columns, e8, lanes};
use super::tiles::*;
use core::arch::{asm, nvptx::*};

const PLANE: u32 = 64 * 32 * 4;
type Row = [[f32; 4]; 4];

#[inline(always)]
unsafe fn plus(a: f32, b: f32) -> f32 {
    let y: f32;
    asm!("add.rn.f32 {y},{a},{b};",y=out(reg32)y,a=in(reg32)a,b=in(reg32)b,options(nostack,nomem,pure));
    y
}
#[inline(always)]
unsafe fn times(a: f32, b: f32) -> f32 {
    let y: f32;
    asm!("mul.rn.f32 {y},{a},{b};",y=out(reg32)y,a=in(reg32)a,b=in(reg32)b,options(nostack,nomem,pure));
    y
}
#[inline(always)]
unsafe fn mul4(a: [f32; 4], b: f32) -> [f32; 4] {
    a.map(|x| times(x, b))
}

#[inline(always)]
unsafe fn read4(src: *const u16, i: u32) -> [f32; 4] {
    let a: u32;
    let b: u32;
    asm!("ld.global.v2.u32 {{{a},{b}}},[{p}];",p=in(reg64)src.add(i as usize),a=out(reg32)a,b=out(reg32)b,options(nostack,readonly,pure));
    [a << 16, a & 0xffff0000, b << 16, b & 0xffff0000].map(f32::from_bits)
}
#[inline(always)]
unsafe fn shuffle<const D: u32>(x: f32) -> f32 {
    let y: f32;
    asm!("shfl.sync.bfly.b32 {y},{x},{d},31,0xffffffff;",y=out(reg32)y,x=in(reg32)x,d=const D,options(nostack));
    y
}
#[inline(always)]
unsafe fn square(x: [f32; 4]) -> f32 {
    let a = x.map(|v| times(v, v));
    plus(plus(plus(a[0], a[1]), a[2]), a[3])
}
#[inline(always)]
unsafe fn scale(x: Row) -> f32 {
    let a = x.map(|v| square(v));
    let s = plus(plus(a[0], a[2]), plus(a[1], a[3]));
    let s = plus(s, shuffle::<4>(s));
    let s = plus(s, shuffle::<2>(s));
    let s = plus(s, shuffle::<1>(s));
    let inv: f32;
    asm!("rsqrt.approx.f32 {y},{x};",y=out(reg32)inv,x=in(reg32)plus(s,1.0e-6),options(nostack,nomem,pure));
    inv
}
#[inline(always)]
unsafe fn row4(x: *const u16, i: u32, live: bool) -> Row {
    if live {
        [
            read4(x, i),
            read4(x, i + 32),
            read4(x, i + 64),
            read4(x, i + 96),
        ]
    } else {
        [[0.0; 4]; 4]
    }
}

extern "C" {
    fn __nv_expf(x: f32) -> f32;
}
#[inline(always)]
unsafe fn minus(a: f32, b: f32) -> f32 {
    let y: f32;
    asm!("sub.rn.f32 {y},{a},{b};",y=out(reg32)y,a=in(reg32)a,b=in(reg32)b,options(nostack,nomem,pure));
    y
}

// Diagnostic entry only. Both FP32 buffers have grid.x * 256 elements.
// No activation data or model weights are used to check the exponential.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn delta_exp_bits(input: *const f32, output: *mut f32) {
    let i = (_thread_idx_x() + 256 * _block_idx_x()) as usize;
    *output.add(i) = __nv_expf(*input.add(i));
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn fused_delta_prepare(
    raw_q: *const u16,
    raw_k: *const u16,
    raw_v: *const u16,
    beta: *const u16,
    q: *mut u32,
    k: *mut u32,
    keys: *mut u32,
    values: *mut u32,
    mul_q: *const f32,
    mul_k: *const f32,
    pair: *const u32,
    intra: *mut u32,
    control: u64,
) {
    prepare::<false, false>(
        raw_q, raw_k, raw_v, beta, q, k, keys, values, mul_q, mul_k, pair, intra, control,
    );
}

// Like fused_delta_prepare but only one 64-element cumulative FP32
// row per block. Neither unused pointer is read or offset in this path.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn fused_delta_inline(
    raw_q: *const u16,
    raw_k: *const u16,
    raw_v: *const u16,
    beta: *const u16,
    q: *mut u32,
    k: *mut u32,
    keys: *mut u32,
    values: *mut u32,
    cum: *const f32,
    intra: *mut u32,
    control: u64,
) {
    prepare::<true, false>(
        raw_q,
        raw_k,
        raw_v,
        beta,
        q,
        k,
        keys,
        values,
        cum,
        core::ptr::null(),
        core::ptr::null(),
        intra,
        control,
    );
}

// Same inputs, alignment, five FP32 outputs and exponential chain as
// fused_delta_inline. Trade an extra Q/K read for fewer live registers
// and transpose 32 rows per scratch exchange instead of eight.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn fused_delta_panels(
    raw_q: *const u16,
    raw_k: *const u16,
    raw_v: *const u16,
    beta: *const u16,
    q: *mut u32,
    k: *mut u32,
    keys: *mut u32,
    values: *mut u32,
    cum: *const f32,
    intra: *mut u32,
    control: u64,
) {
    prepare::<true, true>(
        raw_q,
        raw_k,
        raw_v,
        beta,
        q,
        k,
        keys,
        values,
        cum,
        core::ptr::null(),
        core::ptr::null(),
        intra,
        control,
    );
}

#[inline(always)]
unsafe fn prepare<const INLINE: bool, const PANELS: bool>(
    raw_q: *const u16,
    raw_k: *const u16,
    raw_v: *const u16,
    beta: *const u16,
    q: *mut u32,
    k: *mut u32,
    keys: *mut u32,
    values: *mut u32,
    mul_q: *const f32,
    mul_k: *const f32,
    pair: *const u32,
    intra: *mut u32,
    control: u64,
) {
    // Existing single-sequence calls use grid.y=1, with no offset.
    // The short path uses a fully padded 64 or 128 tokens per row.
    let s = _block_idx_y() as usize;
    let offset = s * control as usize;
    let raw_q = raw_q.add(offset * 8192);
    let raw_k = raw_k.add(offset * 8192);
    let raw_v = raw_v.add(offset * 8192);
    let beta = beta.add(offset * 32);
    let q = q.add(offset * 4096);
    let k = k.add(offset * 4096);
    let keys = keys.add(offset * 4096);
    let values = values.add(offset * 4096);
    let mul_q = mul_q.add(offset * 32);
    let mul_k = if INLINE {
        mul_k
    } else {
        mul_k.add(offset * 32)
    };
    let pair = if INLINE {
        pair
    } else {
        pair.add(offset * 2048)
    };
    let intra = intra.add(offset * 2048);
    let sm: u32;
    asm!("{{.shared .align 16 .b8 tiles[49152];mov.u32 {p},tiles;}}",p=out(reg32)sm,options(nostack));
    let linear = _block_idx_x();
    let tid = _thread_idx_x();
    let row = tid / 8;
    let offset = (tid % 8) * 4;
    let rx = tid / 16 * 4;
    let cx = tid % 16 * 4;
    let n = control as u32;
    let chunks = 1 + n.saturating_sub(1) / 64;
    // Schedule the two heads sharing a raw Q/K side by side.
    let block = (linear / 2) % chunks + ((linear / (chunks * 2)) * 2 + linear % 2) * chunks;
    let head = block / chunks;
    let start = (block % chunks) * 64;
    let sums = mul_q.add((block * 64) as usize);
    let last = if INLINE { *sums.add(63) } else { 0.0 };
    // Each group of 8 lanes reduces two 128-wide rows, in the
    // same tree as _unit. Round each product and sum separately.
    let mut qa = [[[0f32; 4]; 4]; 2];
    let mut ka = qa;
    let mut qsc = [0f32; 2];
    let mut ksc = qsc;
    let mut tail = [[0f32; 4]; 2];
    let mut betas = [0f32; 2];
    let mut lq = betas;
    let mut lk = betas;
    lanes!(
        band,
        {
            let r = row + band as u32 * 32;
            let t = start + r;
            let src = t * 8192 + head / 2 * 128 + offset;

            let live = t < n;
            let beta = if live {
                f32::from_bits((*beta.add((t * 32 + head) as usize) as u32) << 16)
            } else {
                0f32
            };
            let x = row4(raw_q, src, live);
            let y = row4(raw_k, src, live);
            let a = scale(x);
            let b = scale(y);
            if PANELS {
                qsc[band] = a;
                ksc[band] = b;
            } else {
                lanes!(
                    i,
                    {
                        qa[band][i] = mul4(mul4(x[i], a), 0.08838834764831845);
                        ka[band][i] = mul4(y[i], b);
                    },
                    0,
                    1,
                    2,
                    3
                );
            }
            betas[band] = beta;
            if INLINE {
                let c = *sums.add(r as usize);
                lq[band] = __nv_expf(c);
                lk[band] = __nv_expf(minus(last, c));
            } else {
                lq[band] = *mul_q.add((block * 64 + r) as usize);
                lk[band] = *mul_k.add((block * 64 + r) as usize);
            }
        },
        0,
        1
    );
    // Reuse three shared 64x32 panels. One thread forms a 4x4
    // fragment of each product, visiting all 128 terms in order.
    let mut sys = [[0.0f32; 4]; 4];
    let mut out = [[0.0f32; 4]; 4];
    lanes!(
        panel,
        {
            lanes!(
                band,
                {
                    let r = row + band as u32 * 32;
                    let idx = (block * 64 + r) * 128 + panel as u32 * 32 + offset;
                    let (a, b) = if PANELS {
                        let t = start + r;
                        let src = t * 8192 + head / 2 * 128 + offset + panel as u32 * 32;
                        let x = if t < n { read4(raw_q, src) } else { [0.; 4] };
                        let y = if t < n { read4(raw_k, src) } else { [0.; 4] };
                        (
                            mul4(mul4(x, qsc[band]), 0.08838834764831845),
                            mul4(y, ksc[band]),
                        )
                    } else {
                        (qa[band][panel], ka[band][panel])
                    };
                    let c = mul4(b, betas[band]);
                    let p = sm + 4 * (offset * 64 + (r ^ offset));
                    for lane in 0..4 {
                        let at = p + lane as u32 * 256;
                        st(at, a[lane].to_bits());
                        st(at + PLANE, b[lane].to_bits());
                        st(at + 2 * PLANE, c[lane].to_bits());
                    }
                    save(q, idx, mul4(a, lq[band]));
                    save(k, idx, mul4(b, lk[band]));
                    // The three product planes occupy [0, 24 KiB).
                    // Stage keys 0..96 in the untouched upper half.
                    if PANELS && panel == 3 {
                        tail[band] = mul4(c, lq[band]);
                    } else if PANELS {
                        let addr = sm + 24576 + panel as u32 * PLANE + 4 * (r * 32 + offset);
                        store4(addr, mul4(c, lq[band]).map(f32::to_bits));
                    }
                },
                0,
                1
            );
            barrier();
            for stripe in 0..4 {
                lanes!(
                    j,
                    {
                        let u = stripe * 8 + j as u32;
                        let mask = u / 4 * 4;
                        let base = sm + u * 256;
                        let a = recv(base + 4 * (rx ^ mask));
                        let b = recv(base + PLANE + 4 * (cx ^ mask));
                        let c = recv(base + 2 * PLANE + 4 * (rx ^ mask));
                        for i in 0..4 {
                            for j in 0..4 {
                                out[i][j] = fma(a[i], b[j], out[i][j]);
                                sys[i][j] = fma(c[i], b[j], sys[i][j]);
                            }
                        }
                    },
                    0,
                    1,
                    2,
                    3,
                    4,
                    5,
                    6,
                    7
                );
            }
            barrier();
        },
        0,
        1,
        2,
        3
    );
    // Form exactly the 4x4 fragment owned by this thread. Keep
    // upper-triangle multiplication by +0 to preserve negative zeros.
    let u: [f32; 4] = if INLINE {
        core::array::from_fn(|i| *sums.add(rx as usize + i))
    } else {
        [0.0; 4]
    };
    let v: [f32; 4] = if INLINE {
        core::array::from_fn(|i| *sums.add(cx as usize + i))
    } else {
        [0.0; 4]
    };
    for i in 0..4 {
        let at = (block * 64 + rx + i as u32) * 64 + cx;
        let w = if INLINE { [0.0; 4] } else { get4(pair, at) };
        for j in 0..4 {
            let weight = if INLINE {
                __nv_expf(if rx + i as u32 >= cx + j as u32 {
                    minus(u[i], v[j])
                } else {
                    f32::NEG_INFINITY
                })
            } else {
                w[j]
            };
            sys[i][j] = times(sys[i][j], weight);
            out[i][j] = times(out[i][j], weight);
        }
        store4(
            sm + (if PANELS { 0 } else { 32768 }) + 4 * ((rx + i as u32) * 64 + cx),
            sys[i].map(f32::to_bits),
        );
        save(intra, at, out[i]);
    }
    barrier();
    lanes!(
        band,
        {
            let r = row + band as u32 * 32;
            lanes!(
                p,
                {
                    // The last 32 columns now fit between the
                    // shared system and the first three key panels.
                    if !PANELS || p == 3 {
                        let j = if PANELS {
                            sm + 16384 + 4 * (r * 32 + offset)
                        } else {
                            sm + 4 * (r * 128 + offset + p as u32 * 32)
                        };
                        let b = if PANELS {
                            tail[band]
                        } else {
                            mul4(mul4(ka[band][p], betas[band]), lq[band])
                        };
                        store4(j, b.map(f32::to_bits));
                    }
                },
                0,
                1,
                2,
                3
            );
        },
        0,
        1
    );
    barrier();
    // Split by RHS once, outside both loops. Each half CTA solves
    // one matrix, keeping all 64 entries of a column in registers.
    let col = tid % 128;
    let mut y = [0f32; 64];
    if tid < 128 {
        e8!(g, {
            e8!(r, {
                let i = g * 8 + r;
                let t = start + i as u32;
                y[i] = if t < n {
                    let v = f32::from_bits(
                        (*raw_v.add((t * 8192 + head * 128 + col) as usize) as u32) << 16,
                    );
                    let b = f32::from_bits((*beta.add((t * 32 + head) as usize) as u32) << 16);
                    times(v, b)
                } else {
                    0.0
                };
            });
        });
    } else {
        e8!(g, {
            e8!(r, {
                let i = g * 8 + r;
                y[i] = f32::from_bits(ld(if PANELS {
                    sm + 16384 + ((col / 32 + 1) % 4) * PLANE + 4 * (i as u32 * 32 + col % 32)
                } else {
                    sm + 4 * (i as u32 * 128 + col)
                }));
            });
        });
    }
    let tid = col;
    let out = if _thread_idx_x() < 128 { values } else { keys };

    // Both paths must finish all key reads before scratch is reused.
    barrier();
    let base = sm + if PANELS { 0 } else { 32768 };
    let scratch = if PANELS {
        sm + 16384 + (_thread_idx_x() / 128) * 16384
    } else {
        sm + (_thread_idx_x() / 128) * 4096
    };
    columns::<PANELS>(base, scratch, block, tid, y, out);
}
