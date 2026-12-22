//! Share one read of a lossless 12-bit, INT8 or 4-bit weight across
//! multiple positions. The final reductions use four XOR shuffles in order.
use super::{ld, vector};
use core::arch::{asm, nvptx::*};
#[inline(always)]
pub(super) unsafe fn bf(value: f32) -> u16 {
    let v: u16;
    asm!("cvt.rn.bf16.f32 {o}, {x};",o=out(reg16)v,x=in(reg32)value,options(nomem,nostack,pure));
    v
}
// One lane owns the retained output. The matching lane needs the
// other accumulator. The XOR distance and FP32 tree stay unchanged.
#[inline(always)]
pub(super) unsafe fn exchange<const MASK: u32>(a: f32, b: f32, lane: u32) -> f32 {
    let out: f32;
    asm!("{{ .reg .pred hi; .reg .b32 bits,stay,send,recv;",
        "and.b32 bits,{lane},{mask}; setp.ne.u32 hi,bits,0;",
        "selp.b32 stay,{b},{a},hi; selp.b32 send,{a},{b},hi;",
        "shfl.sync.bfly.b32 recv,send,{mask},31,0xffffffff;",
        "add.rn.f32 {z},stay,recv; }}",
        a=in(reg32)a,b=in(reg32)b,lane=in(reg32)lane,mask=const MASK,z=out(reg32)out,options(nostack));
    out
}
// Finish eight independent 16-lane dot products. The two lanes in
// pair i retain position i. Both lanes participate in the last XOR,
// after which the even lane has the value to store. Callers must keep
// the whole warp active. The add tree is 8, 4, 2, 1 for each position.
#[inline(always)]
pub(super) unsafe fn finish8(x: [f32; 8], lane: u32) -> u16 {
    let a = exchange::<8>(x[0], x[4], lane);
    let b = exchange::<8>(x[1], x[5], lane);
    let c = exchange::<8>(x[2], x[6], lane);
    let d = exchange::<8>(x[3], x[7], lane);
    let ab = exchange::<4>(a, c, lane);
    let cd = exchange::<4>(b, d, lane);
    bf(combine::<1>(exchange::<2>(ab, cd, lane)))
}
#[inline(always)]
pub(super) unsafe fn combine<const N: u32>(s: f32) -> f32 {
    let v: f32;
    asm!("shfl.sync.bfly.b32 {o}, {x}, {n}, 31, 0xffffffff;",o=out(reg32)v,x=in(reg32)s,n=const N,options(nostack));
    s + v
}
#[inline(always)]
pub(super) unsafe fn finish(s: f32) -> u16 {
    bf(combine::<1>(combine::<2>(combine::<4>(combine::<8>(s)))))
}
#[inline(always)]
unsafe fn cvt<const SHIFT: u32>(lo: u32, hi: u32) -> f32 {
    f32::from_bits((((lo >> SHIFT) & 255) << 16) | ((hi >> SHIFT) << 24))
}
#[inline(always)]
unsafe fn hi(h: u32, base: u32) -> u32 {
    let bytes = ((h & 0xff00) << 8) | (h & 255);
    let t = (bytes & 0xf000f0) << 4 | (bytes & 0xf000f);
    (base.wrapping_add(t & 0x07070707)) | ((t & 0x08080808) << 4)
}
#[inline(always)]
pub(super) unsafe fn mac2(a: f32, b: f32, w: f32, s: f32, t: f32) -> (f32, f32) {
    let c: f32;
    let d: f32;
    asm!("{{ .reg .b64 x, y, z, rs;",
            "mov.b64 x, {{{a},{b}}};",
            "mov.b64 y, {{{w},{w}}};",
            "mov.b64 z, {{{s},{t}}};",
            "fma.rn.f32x2 rs,x,y,z;",
            "mov.b64 {{{c},{d}}}, rs; }}",
            c=out(reg32)c,d=out(reg32)d,a=in(reg32)a,b=in(reg32)b,w=in(reg32)w,s=in(reg32)s,t=in(reg32)t,options(nomem,nostack,pure));
    (c, d)
}

macro_rules! each2 {
    ($reach:expr,$var:ident, $body:block) => {{
        if 0 < $reach {
            let $var: usize = 0;
            $body
        }
        if 1 < $reach {
            let $var: usize = 1;
            $body
        }
    }};
}
macro_rules! each4 {
    ($reach:expr,$var:ident, $body:block) => {{
        if 0 < $reach {
            let $var: usize = 0;
            $body
        }
        if 1 < $reach {
            let $var: usize = 1;
            $body
        }
        if 2 < $reach {
            let $var: usize = 2;
            $body
        }
        if 3 < $reach {
            let $var: usize = 3;
            $body
        }
    }};
}
macro_rules! each {
    ($reach:expr,$var:ident, $body:block) => {{
        if 0 < $reach {
            let $var: usize = 0;
            $body
        }
        if 1 < $reach {
            let $var: usize = 1;
            $body
        }
        if 2 < $reach {
            let $var: usize = 2;
            $body
        }
        if 3 < $reach {
            let $var: usize = 3;
            $body
        }
        if 4 < $reach {
            let $var: usize = 4;
            $body
        }
        if 5 < $reach {
            let $var: usize = 5;
            $body
        }
        if 6 < $reach {
            let $var: usize = 6;
            $body
        }
        if 7 < $reach {
            let $var: usize = 7;
            $body
        }
    }};
}

pub(super) use {each, each2, each4};

#[inline(always)]
pub(super) unsafe fn scale16(h: u16) -> f32 {
    let x: f32;
    asm!("cvt.f32.f16 {x},{h};",x=out(reg32)x,h=in(reg16)h,options(nomem,nostack,pure));
    x
}
#[inline(always)]
unsafe fn read_sq<const S: u32>(word: u32, scale: f32) -> f32 {
    let v = (word >> S) as i8;
    f32::from_bits((bf(v as f32 * scale) as u32) << 16)
}

// Each half warp owns one output channel. Lane t receives columns
// t, t + 16, ... in the same order as the single-row FP32 projection.
// Each component of f32x2 belongs to its own independent request.
#[inline(always)]
unsafe fn span<const D: usize, const K: u32, const B: u32>(
    x: *const u32,
    lo: *const u32,
    top: *const u32,
    tags: *const i32,
    side: *const u32,
    dst: *mut u16,
    rows: u32,
) {
    let lane = _thread_idx_x() & 15;
    let row = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) >> 4;
    let slot = row & 15;
    let mut sum = [0.0f32; D];
    let mut tile = 0;
    while tile < K / 128 {
        let block = row / 16 * (K / 128) + tile;
        let tag = if B == 12 {
            ld(tags, block * 16 + slot)
        } else {
            0
        };
        let packed = if B == 12 {
            ld(top, (block * 16 + slot) * 16 + lane)
        } else {
            0
        };
        let base = (tag as u32).wrapping_mul(0x01010101);
        let scale = if B == 8 {
            scale16(ld(tags as *const u16, block * 16 + slot))
        } else {
            0.0
        };
        each2!(2, half0, {
            let half = half0 as u32;
            let low = ld(lo, block * 512 + half * 256 + slot * 16 + lane);
            let high = if tag < 0 {
                ld(side, (!tag as u32) * 32 + half * 16 + lane)
            } else {
                hi(packed >> (half * 16), base)
            };
            let word = if B == 12 {
                [
                    cvt::<0>(low, high),
                    cvt::<8>(low, high),
                    cvt::<16>(low, high),
                    cvt::<24>(low, high),
                ]
            } else {
                [
                    read_sq::<0>(low, scale),
                    read_sq::<8>(low, scale),
                    read_sq::<16>(low, scale),
                    read_sq::<24>(low, scale),
                ]
            };
            each4!(4, j, {
                let origin = tile * 128 + half * 64 + j as u32 * 16 + lane;
                each2!((D + 7) / 8, stripe, {
                    // A full sixteen-row projection uses two aligned
                    // 128-bit loads. Shorter calls read pairs instead.
                    let v = if D == 16 {
                        vector(x, stripe as u32 * K * 4 + origin * 4)
                    } else {
                        [0u32; 4]
                    };
                    each4!(4, index, {
                        let b = stripe * 4 + index;
                        if b < D / 2 {
                            let pair = if D == 16 {
                                v[index]
                            } else {
                                ld(x, origin + b as u32 * K)
                            };
                            let left = f32::from_bits(pair << 16);
                            let right = f32::from_bits(pair & 0xffff0000);
                            (sum[b * 2], sum[b * 2 + 1]) =
                                mac2(left, right, word[j], sum[b * 2], sum[b * 2 + 1]);
                        }
                    });
                });
            });
        });
        tile += 1;
    }
    each!(D / 2, i, {
        let a = finish(sum[2 * i]);
        let b = finish(sum[2 * i + 1]);
        if lane == 0 {
            *dst.add((2 * i as u32 * rows + row) as usize) = a;
            *dst.add(((2 * i + 1) as u32 * rows + row) as usize) = b;
        }
    });
}
macro_rules! projection {
    ($name:ident,$b:literal,$k:literal,$d:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            tags: *const i32,
            side: *const u32,
            dst: *mut u16,
        ) {
            span::<$d, $k, $b>(
                x,
                low,
                high,
                tags,
                side,
                dst,
                _grid_dim_x() * _block_dim_x() / 16,
            );
        }
    };
}
projection!(project8_k2048_d6, 8, 2048, 6);
projection!(project8_k2048_d8, 8, 2048, 8);
projection!(project8_k2048_d10, 8, 2048, 10);
projection!(project8_k2048_d12, 8, 2048, 12);
projection!(project8_k2048_d16, 8, 2048, 16);
projection!(project8_k4096_d4, 8, 4096, 4);
projection!(project8_k4096_d6, 8, 4096, 6);
projection!(project8_k4096_d8, 8, 4096, 8);
projection!(project8_k4096_d10, 8, 4096, 10);
projection!(project8_k4096_d12, 8, 4096, 12);
projection!(project8_k4096_d16, 8, 4096, 16);
projection!(project12_k2048_d6, 12, 2048, 6);
projection!(project12_k2048_d8, 12, 2048, 8);
projection!(project12_k2048_d10, 12, 2048, 10);
projection!(project12_k2048_d12, 12, 2048, 12);
projection!(project12_k2048_d16, 12, 2048, 16);
projection!(project12_k4096_d4, 12, 4096, 4);
projection!(project12_k4096_d6, 12, 4096, 6);
projection!(project12_k4096_d8, 12, 4096, 8);
projection!(project12_k4096_d10, 12, 4096, 10);
projection!(project12_k4096_d12, 12, 4096, 12);
projection!(project12_k4096_d16, 12, 4096, 16);

// The affine path applies the FP16 column factor in FP32 and
// rounds the reconstructed weight to BF16 before the first multiply.
#[inline(always)]
unsafe fn weight2(q0: f32, q1: f32, scale: f32, bias: f32, m0: f32, m1: f32) -> [f32; 2] {
    let c: u32;
    asm!("{{ .reg .b64 x, y, z, m, f, t; .reg .b32 a,b;",
         "mov.b64 x, {{{q0},{q1}}};mov.b64 y, {{{s},{s}}}; mov.b64 z, {{{b},{b}}};",
         "mov.b64 m, {{{m0},{m1}}}; fma.rn.f32x2 f,x,y,z; mul.rn.f32x2 t,f,m;",
         "mov.b64 {{a,b}}, t; cvt.rn.bf16x2.f32 {c}, b,a; }}",
         c=out(reg32)c,q0=in(reg32)q0,q1=in(reg32)q1,s=in(reg32)scale,b=in(reg32)bias,m0=in(reg32)m0,m1=in(reg32)m1,options(nomem,nostack,pure));
    [f32::from_bits(c << 16), f32::from_bits(c & 0xffff0000)]
}

#[inline(always)]
unsafe fn span4<
    const D: usize,
    const K: u32,
    const R: usize,
    const VM: bool,
    const FM: bool,
    const LINKED: bool,
>(
    x: *const u32,
    low: *const u32,
    scales: *const u16,
    bias: *const u16,
    col: *const u16,
    dst: *mut u16,
) {
    let rows = if LINKED {
        2560
    } else {
        _grid_dim_x() * _block_dim_x() / 16 * R as u32
    };
    let tile = _block_idx_y();
    // The two half-warps own the even and odd channels in a 2R span.
    // R divides eight, so no span crosses a 16-channel weight group.
    let u = (_block_idx_x() * _block_dim_x() + _thread_idx_x()) / 16;
    let stride = rows * _grid_dim_y();
    // Each group of 64 warps covers 512 channels. Interleave four
    // 32-row input panels before advancing to the next channel group.
    // Keep input and result offsets in element indices up to each load
    // or store. In this grid 128 * 248320 values still fit in u32.
    let (r, panel) = if LINKED {
        let warp = u / 2;
        let group = (warp & 63) | ((warp / 4) & !63);
        (tile * rows + group * 8 + u % 2, (warp / 64) & 3)
    } else {
        (tile * rows + (u & !1) * R as u32 + u % 2, 0)
    };
    let slot = r % 16;
    let lane = _thread_idx_x() % 16;
    let mut sum = [[0.0f32; D]; R];
    let mut step = 0;
    while step < K / 128 {
        let group = (r / 16) * (K / 128) + step;
        let mut words = [0u32; R];
        each4!(R, s, {
            words[s] = ld(low, group * 256 + (slot + (s as u32) * 2) * 16 + lane);
        });
        each4!(4, j, {
            let entry = group * 64 + j as u32 * 16 + slot;
            let k0 = step * 128 + (j as u32) * 32 + lane;
            let m0 = scale16(ld(col, tile * K + k0));
            let m1 = scale16(ld(col, tile * K + k0 + 16));
            let mut w = [[0.0f32; 2]; R];
            each4!(R, s, {
                let scale = scale16(ld(scales, entry + s as u32 * 2));
                let z = scale16(ld(bias, entry + s as u32 * 2));
                let q = words[s] >> (j * 8);
                let q0 = (q & 15) as f32;
                let q1 = ((q >> 4) & 15) as f32;
                w[s] = if FM {
                    weight2(q0, q1, scale, z, m0, m1)
                } else {
                    [
                        f32::from_bits((bf((q0 * scale + z) * m0) as u32) << 16),
                        f32::from_bits((bf((q1 * scale + z) * m1) as u32) << 16),
                    ]
                };
            });
            each2!(2, t, {
                let k = k0 + t as u32 * 16;
                if D == 32 {
                    // Each wide load serves four vocabulary rows. Both
                    // halves still accumulate in the original column order.

                    each2!(D.div_ceil(16), stripe, {
                        let z =
                            super::int8_panel::wide(x, ((panel * 2 + stripe as u32) * K + k) * 8);
                        each!(8, index, {
                            let b = stripe * 8 + index;
                            let left = f32::from_bits(z[index] << 16);
                            let right = f32::from_bits(z[index] & 0xffff0000);
                            each4!(R, s, {
                                (sum[s][b * 2], sum[s][b * 2 + 1]) = if LINKED {
                                    super::paired_panel::mixed2(
                                        z[index],
                                        (w[s][t].to_bits() >> 16) as u16,
                                        sum[s][b * 2],
                                        sum[s][b * 2 + 1],
                                    )
                                } else {
                                    mac2(left, right, w[s][t], sum[s][b * 2], sum[s][b * 2 + 1])
                                };
                            });
                        });
                    });
                } else {
                    each2!((D + 7) / 8, stripe, {
                        // Reuse each activation and column factor across R channels.
                        // A channel's column order and reduction tree stay fixed.
                        let v = if VM {
                            vector(x, stripe as u32 * K * 4 + k * 4)
                        } else {
                            [0u32; 4]
                        };
                        each4!(4, index, {
                            let b = stripe * 4 + index;
                            if b < D / 2 {
                                let off = k + b as u32 * K;
                                let pair = if VM { v[index] } else { ld(x, off) };
                                let left = f32::from_bits(pair << 16);
                                let right = f32::from_bits(pair & 0xffff0000);
                                each4!(R, s, {
                                    (sum[s][b * 2], sum[s][b * 2 + 1]) = mac2(
                                        left,
                                        right,
                                        w[s][t],
                                        sum[s][b * 2],
                                        sum[s][b * 2 + 1],
                                    );
                                });
                            }
                        });
                    });
                }
            });
        });
        step += 1;
    }
    if D == 32 {
        // A half warp owns four vocabulary rows. Divide the 32 positions
        // into four independent sets of eight. Only one lane per pair
        // writes after the same four FP32 reduction stages as finish().
        each4!(R, s, {
            each4!(4, g, {
                let mut acc = [0.0f32; 8];
                each!(8, j, {
                    acc[j] = sum[s][g * 8 + j];
                });
                let value = finish8(acc, lane);
                let pos = (panel * 32 + 8 * g as u32 + lane / 2) * stride + r + s as u32 * 2;
                asm!(
                    "{{ .reg .pred write; setp.eq.u32 write,{odd},0;",
                    "@write st.global.b16 [{p}],{value}; }}",
                    odd=in(reg32)(lane&1),p=in(reg64)dst.add(pos as usize),
                    value=in(reg16)value,options(nostack)
                );
            });
        });
        return;
    }
    each4!(R, s, {
        each2!(D.div_ceil(16), stripe, {
            each!(8, j, {
                let i = stripe * 8 + j;
                if i < D / 2 {
                    let a = finish(sum[s][2 * i]);
                    let b = finish(sum[s][2 * i + 1]);
                    if lane == 0 {
                        *dst.add((2 * i as u32 * stride + r + s as u32 * 2) as usize) = a;
                        *dst.add(((2 * i + 1) as u32 * stride + r + s as u32 * 2) as usize) = b;
                    }
                }
            });
        });
    });
}
macro_rules! projection4 {
    ($name:ident,$k:literal,$d:literal,$vm:literal,$fm:literal,$r:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            scales: *const u16,
            bias: *const u16,
            col: *const u16,
            dst: *mut u16,
        ) {
            span4::<$d, $k, $r, $vm, $fm, false>(x, low, scales, bias, col, dst);
        }
    };
}
projection4!(project4_k2048_d6, 2048, 6, false, true, 1);
projection4!(project4_k2048_d8, 2048, 8, true, false, 1);
projection4!(project4_k2048_d10, 2048, 10, false, true, 1);
projection4!(project4_k2048_d12, 2048, 12, true, true, 1);
projection4!(project4_k2048_d16, 2048, 16, true, true, 1);
projection4!(project4_k4096_d6, 4096, 6, false, true, 1);
projection4!(project4_k4096_d8, 4096, 8, true, false, 1);
projection4!(project4_k4096_d10, 4096, 10, true, true, 1);
projection4!(project4_k4096_d12, 4096, 12, true, true, 1);
projection4!(project4_k4096_d16, 4096, 16, true, true, 1);

projection4!(project4_k2048_d6x4, 2048, 6, false, true, 4);
projection4!(project4_k2048_d8x2, 2048, 8, true, true, 2);
projection4!(project4_k2048_d10x2, 2048, 10, false, true, 2);
projection4!(project4_k2048_d12x4, 2048, 12, true, true, 4);
projection4!(project4_k2048_d16x4, 2048, 16, true, true, 4);
// One warp per block. Only the qualified W4 vocabulary path uses the
// [2,2048,16] BF16 layout aligned to 32 bytes and exactly 32 requests.
projection4!(vocab4_d32, 2048, 32, true, true, 4);

// SAFETY: K=2048, four adjacent 32-row panels, 2560 channels per
// vocabulary tile and the same aligned, lane-packed W4g32 buffers as
// vocab4_d32. The grid contains 4 * 2560 / 8 warps for each tile.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn vocab4_d128(
    x: *const u32,
    low: *const u32,
    scales: *const u16,
    bias: *const u16,
    col: *const u16,
    dst: *mut u16,
) {
    span4::<32, 2048, 4, true, true, true>(x, low, scales, bias, col, dst);
}
projection4!(project4_k4096_d8x2, 4096, 8, true, true, 2);

// The private shortlist is not ordered. Each half warp reconstructs the
// selected 2048-element row in the same 16 lanes as the full affine head.
// A pair of BF16 numbers multiplies exactly in normal FP32 range.
#[inline(always)]
unsafe fn head_row(
    x: *const u16,
    low: *const u32,
    scale: *const u16,
    bias: *const u16,
    column: *const u16,
    pos: u32,
    row: u32,
) -> u16 {
    let lane = _thread_idx_x() & 15;
    let mut total = 0.0f32;
    let tile = row / 2560;
    for t in 0..16 {
        let group = row / 16 * 16 + t;
        let word = ld(low, group * 256 + row % 16 * 16 + lane);
        each4!(4, j, {
            let entry = group * 64 + j as u32 * 16 + row % 16;
            let c = t * 128 + j as u32 * 32 + lane;
            let pair = word >> (j * 8);
            let m = tile * 2048 + c;
            let w = weight2(
                (pair & 15) as f32,
                ((pair >> 4) & 15) as f32,
                scale16(ld(scale, entry)),
                scale16(ld(bias, entry)),
                scale16(ld(column, m)),
                scale16(ld(column, m + 16)),
            );
            each2!(2, k, {
                let v = f32::from_bits((ld(x, pos * 2048 + c + k as u32 * 16) as u32) << 16);
                asm!("fma.rn.f32 {d}, {a}, {b}, {d};",
                    d=inout(reg32)total,a=in(reg32)v,b=in(reg32)w[k],options(pure,nomem,nostack));
            });
        });
    }
    finish(total)
}

// SAFETY: one 32-thread block per BF16 input (1..32), 2048 features.
// Read one i64 argmax per row and write one BF16 seed score. All weights
// are a lane-interleaved [97,2560,2048] affine W4 head with FP16 metadata.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn vocab4_seed(
    x: *const u16,
    ids: *const i64,
    low: *const u32,
    scales: *const u16,
    bias: *const u16,
    column: *const u16,
    out: *mut u16,
) {
    let pos = _block_idx_x();
    let row = ld(ids, pos).clamp(0, 248319) as u32;
    let score = head_row(x, low, scales, bias, column, pos, row);
    if _thread_idx_x() == 0 {
        *out.add(pos as usize) = score;
    }
}

// SAFETY: complete warps, 1..32 positions, same weights as vocab4_seed.
// The private i32 compact list has capacity positions*248320. Its first
// count entries are unique linear indices. The full output has that same
// capacity, prefilled with -inf. Invalid counts are clamped for addressing.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn vocab4_score(
    x: *const u16,
    ids: *const u32,
    count: *const i32,
    low: *const u32,
    scales: *const u16,
    bias: *const u16,
    column: *const u16,
    out: *mut u16,
    positions: u64,
) {
    let cap = positions.clamp(1, 32) as u32 * 248320;
    let n = ld(count, 0).clamp(0, cap as i32) as u32;
    let lane = _thread_idx_x();
    let mut pair = (_block_idx_x() * _block_dim_x() + lane) / 32 * 2;
    while pair < n {
        // Keep the whole warp live through every shuffle for an odd tail.
        let i = pair + (lane >> 4 & 1);
        let idx = ld(ids, i.min(n - 1));
        let safe = idx.min(cap - 1);
        let score = head_row(x, low, scales, bias, column, safe / 248320, safe % 248320);
        if i < n && idx < cap && lane % 16 == 0 {
            *out.add(idx as usize) = score;
        }
        pair += _grid_dim_x() * _block_dim_x() / 16;
    }
}

// Exact, complete vocabulary projection over 32 independent requests.
// The upper bytes of outlying 128-element groups live in a side table.
// Each half-warp computes two output channels, each lane visits columns
// lane, lane+16, ... in increasing order, just like project12_k2048_d16.
#[inline(always)]
unsafe fn bytes_pair<const N: usize>(lo: u32, high: u32) -> u32 {
    // Even output bytes come from lo, odd bytes come from high.
    let pair: u32;
    asm!("prmt.b32 {v},{a},{b},{s};",v=out(reg32)pair,a=in(reg32)lo,b=in(reg32)high,s=const (0x5140+0x2222*N),options(nomem,nostack,pure));
    pair
}

// SAFETY: all source matrices use lane order, K=2048. The grid covers
// grid.y tiles of m rows, m a multiple of 16. A block has two warps,
// one warp per 4 output channels. The host checks the tag range and
// reserves one output row of grid.y * m BF16 values for each request.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn vocab12_d32(
    x: *const u32,
    lo: *const u32,
    top: *const u32,
    tags: *const i32,
    side: *const u32,
    dst: *mut u16,
) {
    let index = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let m = _grid_dim_x() * (_block_dim_x() / 8);
    let row = _block_idx_y() * m + index / 32 * 4 + (index >> 4 & 1);
    head12::<2>(x, lo, top, tags, side, dst, row, m);
}

// SAFETY: exactly 128 adjacent verifier positions and 2560 vocabulary
// rows per tile, using the d32 buffers and tag bounds. A warp handles
// 8 channels in one of four 32-position panels. For every tile the
// channel count is divisible by 8 << 6, so no partial group is used.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn vocab12_d128(
    x: *const u32,
    lo: *const u32,
    top: *const u32,
    tags: *const i32,
    side: *const u32,
    dst: *mut u16,
) {
    let index = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let m = 2560u32;
    let warp = index / 32;
    let mask = (1u32 << 6) - 1;
    let u = (warp & mask) | ((warp / 4) & !mask);
    let panel = (warp >> 6) & 3;
    let row = _block_idx_y() * m + u * 8 + (index >> 4 & 1);
    head12::<4>(
        x.add((panel * 32 * 1024) as usize),
        lo,
        top,
        tags,
        side,
        dst.add((panel * 32 * m * _grid_dim_y()) as usize),
        row,
        m,
    );
}

#[inline(always)]
unsafe fn head12<const C: usize>(
    x: *const u32,
    lo: *const u32,
    top: *const u32,
    tags: *const i32,
    side: *const u32,
    dst: *mut u16,
    row: u32,
    m: u32,
) {
    let slot = row & 15;
    let lane = _thread_idx_x() & 15;
    let mut sum = [[[0f32; 2]; 16]; C];
    for tile in 0..16u32 {
        let block = row / 16 * 16 + tile;
        let mut tags2 = [0i32; C];
        let mut packed = [0u32; C];
        each4!(C, c, {
            let key = block * 16 + slot + 2 * c as u32;
            tags2[c] = ld(tags, key);
            packed[c] = ld(top, key * 16 + lane);
        });
        each2!(2, h, {
            let mut data = [[0u32; 2]; C];
            each4!(C, c, {
                let key = slot + 2 * c as u32;
                let id = block * 512 + (h as u32) * 256 + key * 16 + lane;
                let tag = tags2[c];
                let lower = ld(lo, id);
                let high = if tag < 0 {
                    ld(side, (!tag as u32) * 32 + 16 * (h as u32) + lane)
                } else {
                    hi(packed[c] >> (h * 16), (tag as u32).wrapping_mul(0x01010101))
                };
                data[c] = [bytes_pair::<0>(lower, high), bytes_pair::<1>(lower, high)];
            });
            each4!(4, i, {
                let pos = tile * 128 + (h * 4 + i) as u32 * 16 + lane;
                each2!(2, g, {
                    let z = super::int8_panel::wide(x, (g as u32 * 2048 + pos) * 8);
                    each!(8, j, {
                        let b = g * 8 + j;
                        each4!(C, c, {
                            let pair = data[c][i / 2];
                            let w = if i % 2 == 0 {
                                pair as u16
                            } else {
                                (pair >> 16) as u16
                            };
                            let (u, v) =
                                super::paired_panel::mixed2(z[j], w, sum[c][b][0], sum[c][b][1]);
                            sum[c][b] = [u, v];
                        });
                    });
                });
            });
        });
    }
    // Each lane retains one position for each parity and channel. No
    // branch or lane can skip a stage of the 8,4,2,1 reduction.
    each4!(C, c, {
        each2!(2, h, {
            let mut partial = [0f32; 8];
            each!(8, j, {
                partial[j] = exchange::<8>(sum[c][j][h], sum[c][j + 8][h], lane);
            });
            each4!(4, j, {
                partial[j] = exchange::<4>(partial[j], partial[j + 4], lane);
            });
            each2!(2, j, {
                partial[j] = exchange::<2>(partial[j], partial[j + 2], lane);
            });
            let value = bf(exchange::<1>(partial[0], partial[1], lane));
            let pos = (lane * 2 + h as u32) * (m * _grid_dim_y()) + row + c as u32 * 2;
            *dst.add(pos as usize) = value;
        });
    });
}
