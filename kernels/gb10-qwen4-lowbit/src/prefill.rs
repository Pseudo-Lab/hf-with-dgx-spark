//! Shared Qwen4 prefill accumulation and expert readers for the exact exponent, W3 and
//! P4 readers. Stage a dictionary only after rejecting unused jobs.
//!
//! SAFETY: internal, complete warps, 16 outputs each. K and M are
//! compile-time projection dimensions. Labels and inclusive offsets
//! come from the private model router. Never use untrusted job data.
//! A CTA processes one job, so all exits before the shared-memory
//! barrier are uniform. The sorted BF16 rows of X are read-only for
//! this launch and the BF16 result is disjoint. The caller checks
//! the shape and layout of each expert against the same readers as
//! the token projection. W3 uses low/high/scale/column/book. P4
//! reads only low and book. The other three pointers are unused.

use super::experts::{bf, combine, mma};
use super::{ld, microscale, vector, w3};
use core::arch::{asm, nvptx::*};

pub(super) trait Reader: Copy {
    #[inline(always)]
    unsafe fn prepare(self) -> u32 {
        0
    }

    // Visit eight m16n8k16 fragments, in K order. W=0 is the scalar path.
    unsafe fn visit<const K: u32, const M: u32, const W: usize, const MED: bool>(
        self,
        shared: u32,
        g: u32,
        lane: u32,
        issue: impl FnMut(u32, [u32; 4]),
    );
}

// Prefill X is a read-only compact copy in sorted expert order.
// The producer runs in a separate kernel on the same stream. No
// block writes these addresses while its read-only cache is in use.
#[inline(always)]
unsafe fn activation<const PAIRED: bool>(x: *const u32, at: u32) -> u32 {
    if !PAIRED {
        return ld(x, at);
    }
    let word: u32;
    asm!("ld.global.nc.u32 {v}, [{ptr}];",
        v = out(reg32) word, ptr = in(reg64) x.add(at as usize), options(nostack, readonly));
    word
}

// Prefill receives a sorted batch. The schedule uses 16, 32 or 64
// positions and two distinct FP32 accumulation patterns.
#[inline(always)]
pub(super) unsafe fn group<
    const ZIP: bool,
    const K: u32,
    const M: u32,
    const W: usize,
    const MED: bool,
>(
    x: *const u32,
    data: impl Reader,
    offs: *const u32,
    labels: *const u32,
    y: *mut u16,
) {
    group_impl::<ZIP, K, M, W, MED, false>(x, data, offs, labels, y)
}

// A long mixed-format job uses two sets of 32 rows to avoid spilling
// eight live fragments. Existing jobs keep their original grid.
#[inline(always)]
pub(super) unsafe fn group_impl<
    const ZIP: bool,
    const K: u32,
    const M: u32,
    const W: usize,
    const MED: bool,
    const SPLIT: bool,
>(
    x: *const u32,
    data: impl Reader,
    offs: *const u32,
    labels: *const u32,
    y: *mut u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let stripe = if SPLIT { t / 32 / (M / 16) } else { 0 };
    let r = if SPLIT { t / 32 % (M / 16) } else { t / 32 };
    let row = lane / 4;
    let l = lane % 4;
    let job = ld(labels, _block_idx_y());
    // A device-planned grid may extend beyond the compact job list.
    // The whole warp exits before using any data derived from the slot.
    if job == u32::MAX {
        return;
    }
    let e = job % 256;
    // Prompt-local jobs identify a private run, but read the same expert.
    // Prompt 1..16 occupies bits 16..20. Single 32K prompts can
    // have up to 512 tiles of 64 rows, using bit 21 for tile bit 8.
    let slot = e + ((job >> 16) & 31) * 256;
    let count = ld(offs, slot);
    let start = if slot == 0 { 0 } else { ld(offs, slot - 1) };
    let tile = (job >> 8) & 255;
    let tile = if W == 8 || SPLIT {
        tile | ((job >> 13) & 256)
    } else {
        tile
    };
    let offset = if SPLIT {
        tile * 64 + stripe * 32
    } else {
        tile * (W as u32 * 8)
    };
    let begin = start + offset;
    if begin >= count {
        return;
    }
    let mut a = [[0f32; 4]; W];
    let mut b = [[0f32; 4]; W];
    let mut c = [[0f32; 4]; W];
    let mut base = [0u32; W];
    for n in 0..W {
        base[n] = (begin + n as u32 * 8 + row).min(count - 1) * (K / 2);
    }
    let shared = data.prepare();
    for i in 0..K / 128 {
        let g = (e * (M / 16) + r) * (K / 128) + i;
        data.visit::<K, M, W, MED>(shared, g, lane, |j, w| {
            for n in 0..W {
                let f = base[n] + i * 64 + j * 8 + l;
                let lo = activation::<ZIP>(x, f);
                let hi = activation::<ZIP>(x, f + 4);
                if MED && j % 4 == 1 {
                    b[n] = mma(w, lo, hi, b[n]);
                } else if MED && j % 4 == 2 {
                    c[n] = mma(w, lo, hi, c[n]);
                } else {
                    a[n] = mma(w, lo, hi, a[n]);
                }
            }
        });
    }
    macro_rules! emit {
        ($j:literal) => {
            if W > $j {
                let j: usize = $j;
                for k in 0..2 {
                    let z = begin + j as u32 * 8 + l * 2 + k;
                    if z < count {
                        let off = (z * M + r * 16 + row) as usize;
                        for h in 0..2 {
                            let t = k as usize + 2 * h;
                            let v = if MED {
                                combine::<K>(
                                    a[j][t],
                                    b[j][t],
                                    c[j][t],
                                    count - start,
                                    offset / 8 + j as u32,
                                    r,
                                )
                            } else {
                                a[j][t]
                            };
                            *y.add(off + h * 8) = bf(v);
                        }
                    }
                }
            }
        };
    }
    emit!(0);
    emit!(1);
    emit!(2);
    emit!(3);
    emit!(4);
    emit!(5);
    emit!(6);
    emit!(7);
}

#[inline(always)]
pub(super) unsafe fn mac(a: u16, b: u16, sum: f32) -> f32 {
    // One rounding per term, including the FP32 subnormal range.
    let next: f32;
    asm!("fma.rn.f32.bf16 {z},{a},{b},{s};",
         z=out(reg32)next,a=in(reg16)a,b=in(reg16)b,s=in(reg32)sum,
         options(nomem,nostack,pure));
    next
}

#[inline(always)]
unsafe fn pair_at(x: u32, lane: u32) -> u32 {
    let y: u32;
    asm!("shfl.sync.idx.b32 {v},{x},{lane},31,0xffffffff;",v=out(reg32)y,x=in(reg32)x,lane=in(reg32)lane,options(nostack));
    y
}

#[inline(always)]
unsafe fn select(x: f32, lane: u32) -> f32 {
    let result: f32;
    asm!("shfl.sync.idx.b32 {v},{x},{lane},31,0xffffffff;",v=out(reg32)result,x=in(reg32)x,lane=in(reg32)lane,options(nostack));
    result
}

#[inline(always)]
unsafe fn reduce4(x: f32, lane: u32) -> f32 {
    let y = x + select(x, lane ^ 2);
    y + select(y, lane ^ 1)
}

// A prefill expert with exactly one token uses a different GB10 GEMV.
// Preserve its lane-wise FP32 products, serial order and halving tree.
#[inline(always)]
pub(super) unsafe fn singleton<const K: u32, const M: u32>(
    x: *const u32,
    data: impl Reader,
    offs: *const u32,
    labels: *const u32,
    y: *mut u16,
) {
    single::<K, M, false>(
        x,
        data,
        offs,
        labels,
        y,
        core::ptr::null(),
        core::ptr::null(),
    );
}

/// # Safety
/// One job per 64-thread block, 32 blocks across channels. The private
/// route order maps to n prompt rows (see staged_prefill). The two
/// warps produce the gate and value halves of the same 16 channels.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn w3_fused_one_up(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    scale: *const u16,
    column: *const u32,
    book: *const u32,
    offsets: *const u32,
    jobs: *const u32,
    y: *mut u16,
    perm: *const u64,
    silu: *const u16,
) {
    let data = Packed::<false, false> {
        low,
        high,
        scale,
        column,
        book,
    };
    single::<2048, 1024, true>(x, data, offsets, jobs, y, perm, silu)
}

#[inline(always)]
pub(super) unsafe fn single<const K: u32, const M: u32, const GATE: bool>(
    x: *const u32,
    data: impl Reader,
    offs: *const u32,
    labels: *const u32,
    y: *mut u16,
    perm: *const u64,
    silu: *const u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let warp = _thread_idx_x() / 32;
    let r = if GATE {
        _block_idx_x() + warp * 32
    } else {
        t / 32
    };
    let row = lane / 4;
    let l = lane % 4;
    let e = ld(labels, _block_idx_y());
    // See group(): the unused slots have no expert or output row.
    if e == u32::MAX {
        return;
    }
    let start = if e == 0 { 0 } else { ld(offs, e - 1) };
    let src = if GATE {
        ld(perm, start) as u32 / 8
    } else {
        start
    };
    let e = e % 256; // one independent run per (prompt, expert)
    let mut up = [[0f32; 4]; 2];
    let mut down = [[0f32; 8]; 2];
    let shared = data.prepare();
    for i in 0..K / 128 {
        let g = (e * (M / 16) + r) * (K / 128) + i;
        data.visit::<K, M, 0, false>(shared, g, lane, |j, w| {
            let f = src * (K / 2) + i * 64 + j * 8 + l;
            for h in 0..2 {
                let mut dot = 0f32;
                for z in 0..2 {
                    let a = w[h + 2 * z];
                    let b = ld(x, f + z as u32 * 4);
                    if K == 2048 {
                        up[h][z * 2] = mac(a as u16, b as u16, up[h][z * 2]);
                        up[h][z * 2 + 1] =
                            mac((a >> 16) as u16, (b >> 16) as u16, up[h][z * 2 + 1]);
                    } else {
                        // Moving a rounded product across lanes would discard
                        // information before the add. Move both operands.
                        for s in 0..4 {
                            let u = pair_at(a, row * 4 + s);
                            let v = pair_at(b, row * 4 + s);
                            dot = mac(u as u16, v as u16, dot);
                            dot = mac((u >> 16) as u16, (v >> 16) as u16, dot);
                        }
                    }
                }
                if K == 512 && j % 4 == l {
                    // Use explicit accumulator indexes so LLVM can keep
                    // the eight serial partials in registers.
                    macro_rules! assign {
                        ($p:literal) => {
                            if i * 2 + j / 4 == $p {
                                down[h][$p] = dot;
                            }
                        };
                    }
                    assign!(0);
                    assign!(1);
                    assign!(2);
                    assign!(3);
                    assign!(4);
                    assign!(5);
                    assign!(6);
                    assign!(7);
                }
            }
        });
    }
    let mut out = [0u16; 2];
    for h in 0..2 {
        let v = if K == 2048 {
            let a = reduce4(up[h][0] + up[h][2], lane);
            let b = reduce4(up[h][1] + up[h][3], lane);
            a + b
        } else {
            let p = down[h];
            let a = (p[0] + p[4]) + (p[2] + p[6]);
            let b = (p[1] + p[5]) + (p[3] + p[7]);
            reduce4(a + b, lane)
        };
        if GATE {
            out[h] = bf(v);
        } else if l == 0 {
            *y.add((start * M + r * 16 + row) as usize + h * 8) = bf(v);
        }
    }
    // The reader is finished with the W3 table. Reuse its first
    // eight words to share rounded values across the two warps.
    if GATE {
        asm!("bar.sync 0;", options(nostack));
        let ptr = shared + 4 * row;
        if warp == 1 && l == 0 {
            let val = out[0] as u32 | ((out[1] as u32) << 16);
            asm!("st.shared.b32 [{p}],{v};",p=in(reg32)ptr,v=in(reg32)val,options(nostack));
        }
        asm!("bar.sync 0;", options(nostack));
        if warp == 0 && l == 0 {
            let v: u32;
            asm!("ld.shared.b32 {v},[{p}];",p=in(reg32)ptr,v=out(reg32)v,options(nostack));
            let a = ld(silu, out[0] as u32) as u32 | (ld(silu, out[1] as u32) as u32) << 16;
            let p = super::product(a, v);
            let dst = y.add((start * 512 + r * 16 + row) as usize);
            *dst = p as u16;
            *dst.add(8) = (p >> 16) as u16;
        }
    }
}

#[derive(Copy, Clone)]
pub(super) struct Packed<const MICRO: bool, const TWO: bool, const PLANAR: bool = false> {
    pub(super) low: *const u32,
    pub(super) high: *const u32,
    pub(super) scale: *const u16,
    pub(super) column: *const u32,
    pub(super) book: *const u32,
}

impl<const MICRO: bool, const TWO: bool, const PLANAR: bool> Reader for Packed<MICRO, TWO, PLANAR> {
    #[inline(always)]
    unsafe fn prepare(self) -> u32 {
        if MICRO {
            microscale::load_book(self.book)
        } else {
            w3::stage::<TWO, PLANAR>(self.book)
        }
    }
    #[inline(always)]
    unsafe fn visit<const K: u32, const M: u32, const W: usize, const MED: bool>(
        self,
        shared: u32,
        g: u32,
        lane: u32,
        mut issue: impl FnMut(u32, [u32; 4]),
    ) {
        let pos = lane % 4;
        if MICRO {
            macro_rules! panel {
                ($i:literal) => {{
                    let raw = vector(self.low, (g * 2 + $i) * 128 + lane * 4);
                    macro_rules! advance {
                        ($k:literal) => {{
                            let a = microscale::values(raw[$k], lane & 28, shared);
                            let b = microscale::values(raw[$k + 1], lane & 28, shared);
                            issue($i * 4 + $k, [a[0], b[0], a[1], b[1]]);
                            issue($i * 4 + $k + 1, [a[2], b[2], a[3], b[3]]);
                        }};
                    }
                    advance!(0);
                    advance!(2);
                }};
            }
            panel!(0);
            panel!(1);
        } else {
            let tile = g % (K / 128);
            let expert = g / (M / 16 * (K / 128));
            let base = (g / (K / 128) * 16 + lane / 4) * (K / 128) + tile;
            let [u, v] = w3::Panel::<TWO, PLANAR>::load(
                self.low,
                self.high,
                self.scale,
                g,
                lane,
                base,
                8 * (K / 128),
            );
            let col = expert * (K / 2) + tile * 64 + pos;
            macro_rules! step {
                ($j:literal) => {{
                    let c0 = ld(self.column, col + 8 * $j);
                    let c1 = ld(self.column, col + 8 * $j + 4);
                    issue(
                        $j,
                        [
                            u.values(shared, $j * 2, c0),
                            v.values(shared, $j * 2, c0),
                            u.values(shared, $j * 2 + 1, c1),
                            v.values(shared, $j * 2 + 1, c1),
                        ],
                    );
                }};
            }
            step!(0);
            step!(1);
            step!(2);
            step!(3);
            step!(4);
            step!(5);
            step!(6);
            step!(7);
        }
    }
}

macro_rules! prefill {
    ($name:ident,$format:literal,$k:literal,$m:literal,$w:literal,$med:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            scale: *const u16,
            column: *const u32,
            book: *const u32,
            offs: *const u32,
            labels: *const u32,
            y: *mut u16,
        ) {
            let data = Packed::<{ $format == 4 }, false> {
                low,
                high,
                scale,
                column,
                book,
            };
            if $w == 0 {
                singleton::<$k, $m>(x, data, offs, labels, y)
            } else {
                group::<false, $k, $m, $w, $med>(x, data, offs, labels, y)
            }
        }
    };
}
prefill!(w3_one_up, 3, 2048, 1024, 0, false);
prefill!(w3_mid_up, 3, 2048, 1024, 4, true);
prefill!(w3_long_up, 3, 2048, 1024, 8, false);
prefill!(w3_mid_down, 3, 512, 2048, 4, true);
prefill!(w3_long_down, 3, 512, 2048, 8, false);
prefill!(p4_one_up, 4, 2048, 1024, 0, false);
prefill!(p4_short_up, 4, 2048, 1024, 2, false);
prefill!(p4_mid_up, 4, 2048, 1024, 4, true);
prefill!(p4_short_down, 4, 512, 2048, 2, false);
prefill!(p4_mid_down, 4, 512, 2048, 4, true);
