//! GB10 lossless expert layout. Each 16 x 128 tile has a warp mask and a
//! cumulative literal count. All low bytes survive verbatim. A lane with any
//! high magnitude byte outside 55..=62 also stores all 64 original high bytes.
//! There is no reserved BF16 value. The caller always verifies a round trip.
//!
//! SAFETY: private contiguous BF16 [1..256, M, K] allocations only, M x K
//! is 1024x2048 or 2048x512. One warp per 16 x 128 in conversion, a thread
//! block uses a multiple of 32 threads. Low and high planes contain 512 and
//! 256 u32 per tile. Counts and masks hold one u32 per tile. The second
//! pass reads counts after an inclusive scan, writes 16 u32 per literal lane.
//! The two inputs and all output buffers are disjoint.
use super::{
    experts::{bf, mma},
    ld, vector,
};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn perm<const N: u32>(x: u32, y: u32) -> u32 {
    let v;
    asm!("prmt.b32 {v},{x},{y},{p};",v=out(reg32)v,x=in(reg32)x,y=in(reg32)y,p=const N,options(nomem,nostack,pure));
    v
}

#[inline(always)]
unsafe fn pos() -> (u32, u32, u32, u32) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let k = _grid_dim_y() * 128;
    let lane = t % 32;
    let g = (t / 32) * _grid_dim_y() + _block_idx_y();
    let origin = (t / 32 * 16 + lane / 4) * (k / 2) + _block_idx_y() * 64 + lane % 4;
    (g, lane, origin, k)
}

#[inline(always)]
unsafe fn raw_word(raw: *const u32, p: u32) -> (u32, u32) {
    let a = ld(raw, p);
    let b = ld(raw, p + 4);
    (perm::<0x6420>(a, b), perm::<0x7531>(a, b))
}

#[inline(always)]
fn code(high: u32) -> (u32, bool) {
    // Subtract without a borrow crossing a byte, even for NaNs and signed zero.
    let off = (high | 0x80808080) - 0x37373737;
    let c = (off & 0x07070707) | ((high >> 4) & 0x08080808);
    (c, off & 0xf8f8f8f8 != 0x80808080)
}

#[inline(always)]
fn lo_pos<const V: bool>(g: u32, lane: u32, i: u32) -> u32 {
    g * 512
        + if V {
            (i / 4) * 128 + lane * 4 + i % 4
        } else {
            i * 32 + lane
        }
}

#[inline(always)]
fn hi_pos<const V: bool>(g: u32, lane: u32, j: u32) -> u32 {
    g * 256
        + if V {
            (j / 4) * 128 + lane * 4 + j % 4
        } else {
            j * 32 + lane
        }
}

#[inline(always)]
unsafe fn pack<const V: bool>(
    raw: *const u32,
    low: *mut u32,
    high: *mut u32,
    mask: *mut u32,
    count: *mut u32,
) {
    let (g, lane, origin, k) = pos();
    let mut exception = false;
    for j in 0..8 {
        let (l0, h0) = raw_word(raw, origin + j * 8);
        let (l1, h1) = raw_word(raw, origin + j * 8 + k * 4);
        let (u, a) = code(h0);
        let (v, b) = code(h1);
        exception |= a | b;
        *low.add(lo_pos::<V>(g, lane, 2 * j) as usize) = l0;
        *low.add(lo_pos::<V>(g, lane, 2 * j + 1) as usize) = l1;
        *high.add(hi_pos::<V>(g, lane, j) as usize) = u | (v << 4);
    }
    let flags: u32;
    asm!("{{.reg .pred p; setp.ne.u32 p,{x},0; vote.sync.ballot.b32 {v},p,0xffffffff;}}",x=in(reg32)exception as u32,v=out(reg32)flags,options(nomem,nostack));
    if lane == 0 {
        *mask.add(g as usize) = flags;
        *count.add(g as usize) = flags.count_ones();
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn crest_side(
    raw: *const u32,
    mask: *const u32,
    end: *const u32,
    lit: *mut u32,
) {
    let (g, lane, origin, k) = pos();
    let shifted = ld(mask, g) >> lane;
    if shifted & 1 != 0 {
        let base = (ld(end, g) - shifted.count_ones()) * 16;
        for i in 0..16 {
            let p = origin + i / 2 * 8 + i % 2 * (k * 4);
            *lit.add((base + i) as usize) = raw_word(raw, p).1;
        }
    }
}

#[derive(Clone, Copy)]
struct Data {
    low: *const u32,
    high: *const u32,
    mask: *const u32,
    end: *const u32,
    lit: *const u32,
}

#[inline(always)]
fn exponent<const UPPER: bool>(z: u32) -> u32 {
    let (m, s) = if UPPER { (z >> 4, z) } else { (z, z << 4) };
    ((m & 0x07070707) | (s & 0x80808080)) + 0x37373737
}

impl Data {
    #[inline(always)]
    unsafe fn visit<const V: bool, const W: bool, const FAST: bool>(
        self,
        g: u32,
        lane: u32,
        mut body: impl FnMut(u32, [u32; 4]),
    ) {
        let shift = ld(self.mask, g) >> lane;
        let literal = shift & 1 != 0;
        let base = (ld(self.end, g) - shift.count_ones()) * 16;
        let mut side = [[0u32; 4]; 4];
        if FAST && literal {
            for a in 0..4 {
                side[a] = vector(self.lit, base + a as u32 * 4);
            }
        }
        macro_rules! half {
            ($h:expr) => {{
                let h: u32 = $h;
                let hi = if V {
                    vector(self.high, hi_pos::<V>(g, lane, h * 4))
                } else {
                    [0; 4]
                };
                let mut lows = [[0u32; 4]; 2];
                if V {
                    for i in 0..2 {
                        lows[i] = vector(self.low, lo_pos::<V>(g, lane, h * 8 + i as u32 * 4));
                    }
                }
                if !FAST && literal {
                    side[0] = vector(self.lit, base + h * 8);
                    side[1] = vector(self.lit, base + h * 8 + 4);
                }
                macro_rules! emit {
                    ($n:literal) => {{
                        let n: u32 = $n;
                        let j = h * 4 + n;
                        let z = if V {
                            hi[n as usize]
                        } else {
                            ld(self.high, hi_pos::<V>(g, lane, j))
                        };
                        let mut w = [0; 4];
                        for i in 0..2 {
                            let idx = n * 2 + i;
                            let low = if V {
                                lows[(idx / 4) as usize][(idx % 4) as usize]
                            } else {
                                ld(self.low, lo_pos::<V>(g, lane, 2 * j + i))
                            };
                            let high = if literal {
                                side[(idx / 4 + if FAST { 2 * h } else { 0 }) as usize]
                                    [(idx % 4) as usize]
                            } else if i == 0 {
                                exponent::<false>(z)
                            } else {
                                exponent::<true>(z)
                            };
                            w[i as usize] = perm::<0x5140>(low, high);
                            w[i as usize + 2] = perm::<0x7362>(low, high);
                        }
                        body(j, w);
                    }};
                }
                emit!(0);
                emit!(1);
                emit!(2);
                emit!(3);
            }};
        }
        if W {
            half!(0);
            half!(1);
        } else {
            for h in 0..2 {
                half!(h);
            }
        }
    }
}

macro_rules! convert {
    ($pack:ident,$restore:ident,$v:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $pack(
            raw: *const u32,
            low: *mut u32,
            high: *mut u32,
            mask: *mut u32,
            count: *mut u32,
        ) {
            pack::<$v>(raw, low, high, mask, count)
        }
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $restore(
            low: *const u32,
            high: *const u32,
            mask: *const u32,
            end: *const u32,
            lit: *const u32,
            out: *mut u32,
        ) {
            let (g, lane, origin, k) = pos();
            let data = Data {
                low,
                high,
                mask,
                end,
                lit,
            };
            data.visit::<$v, false, false>(g, lane, |j, w| {
                let p = origin + j * 8;
                for i in 0..2 {
                    let q = (p + i * k * 4) as usize;
                    *out.add(q) = w[i as usize];
                    *out.add(q + 4) = w[i as usize + 2];
                }
            });
        }
    };
}
convert!(crest_pack, crest_restore, false);
convert!(crest_pack4, crest_restore4, true);

#[inline(always)]
unsafe fn tile<
    const K: u32,
    const M: u32,
    const F: usize,
    const V: bool,
    const W: bool,
    const FAST: bool,
    const SINGLE: bool,
>(
    x: *const u32,
    data: Data,
    e: u32,
    meta: *const i32,
    y: *mut u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let r = t / 32;
    let row = lane / 4;
    let l = lane % 4;
    let mut at = [0u32; F];
    let mut acc = [[0.0f32; 4]; F];
    for u in 0..F {
        let slot = if SINGLE {
            _block_idx_y()
        } else {
            ld(meta, 1 + row + 8 * u as u32).max(0) as u32
        };
        at[u] = (if K == 2048 { slot / 8 } else { slot }) * (K / 2);
    }
    for i in 0..K / 128 {
        let g = (e * (M / 16) + r) * (K / 128) + i;
        data.visit::<V, W, FAST>(g, lane, |j, w| {
            for u in 0..F {
                let p = at[u] + i * 64 + j * 8 + l;
                acc[u] = mma(w, ld(x, p), ld(x, p + 4), acc[u]);
            }
        });
    }
    if SINGLE {
        if l == 0 {
            let base = (_block_idx_y() * M + r * 16 + row) as usize;
            *y.add(base) = bf(acc[0][0]);
            *y.add(base + 8) = bf(acc[0][2]);
        }
    } else {
        for u in 0..F {
            for k in 0..2 {
                let s = ld(meta, 1 + 8 * u as u32 + l * 2 + k);
                if s >= 0 {
                    let base = (s as u32 * M + r * 16 + row) as usize;
                    *y.add(base) = bf(acc[u][k as usize]);
                    *y.add(base + 8) = bf(acc[u][k as usize + 2]);
                }
            }
        }
    }
}

macro_rules! test_entry {
    ($name:ident,$k:literal,$m:literal,$v:literal,$w:literal,$fast:literal,$med:literal,$broad:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            mask: *const u32,
            end: *const u32,
            lit: *const u32,
            keys: *const i32,
            y: *mut u16,
        ) {
            let stride = if $broad {
                65
            } else if _grid_dim_y() == 8 {
                2
            } else {
                9
            };
            let meta = keys.add((stride * _block_idx_y()) as usize);
            let e = ld(meta, 0) as u32;
            if e >= 256 {
                return;
            }
            let data = Data {
                low,
                high,
                mask,
                end,
                lit,
            };
            if $broad && ld(meta, 33) >= 0 {
                if $med && ld(meta, 49) < 0 {
                    tile::<$k, $m, 6, $v, false, $fast, false>(x, data, e, meta, y);
                } else {
                    tile::<$k, $m, 8, $v, $w, $fast, false>(x, data, e, meta, y);
                }
            } else if $broad && ld(meta, 17) >= 0 {
                tile::<$k, $m, 4, $v, $w, $fast, false>(x, data, e, meta, y);
            } else if $broad && ld(meta, 9) >= 0 {
                tile::<$k, $m, 2, $v, $w, $fast, false>(x, data, e, meta, y);
            } else if !$broad && stride == 2 {
                tile::<$k, $m, 1, $v, $w, $fast, true>(x, data, e, meta, y);
            } else {
                tile::<$k, $m, 1, $v, $w, $fast, false>(x, data, e, meta, y);
            }
        }
    };
}
test_entry!(crest_2048_0, 2048, 1024, false, false, false, false, false);
test_entry!(crest_512_0, 512, 2048, false, false, false, false, false);
test_entry!(crest_2048_1, 2048, 1024, false, false, true, false, false);
test_entry!(crest_512_1, 512, 2048, false, false, true, false, false);
test_entry!(crest_2048_2, 2048, 1024, false, true, false, false, false);
test_entry!(crest_512_2, 512, 2048, false, true, false, false, false);
test_entry!(crest_2048_3, 2048, 1024, false, true, true, false, false);
test_entry!(crest_512_3, 512, 2048, false, true, true, false, false);
test_entry!(crest_2048_4, 2048, 1024, true, false, false, false, false);
test_entry!(crest_512_4, 512, 2048, true, false, false, false, false);
test_entry!(crest_2048_5, 2048, 1024, true, false, true, false, false);
test_entry!(crest_512_5, 512, 2048, true, false, true, false, false);
test_entry!(crest_2048_6, 2048, 1024, true, true, false, false, false);
test_entry!(crest_512_6, 512, 2048, true, true, false, false, false);
test_entry!(crest_2048_7, 2048, 1024, true, true, true, false, false);
test_entry!(crest_512_7, 512, 2048, true, true, true, false, false);
test_entry!(crest_2048_8, 2048, 1024, false, false, false, false, true);
test_entry!(crest_512_8, 512, 2048, false, false, false, false, true);
test_entry!(crest_2048_9, 2048, 1024, false, false, false, true, true);
test_entry!(crest_512_9, 512, 2048, false, false, false, true, true);
test_entry!(crest_2048_10, 2048, 1024, false, false, true, false, true);
test_entry!(crest_512_10, 512, 2048, false, false, true, false, true);
test_entry!(crest_2048_11, 2048, 1024, false, false, true, true, true);
test_entry!(crest_512_11, 512, 2048, false, false, true, true, true);
test_entry!(crest_2048_12, 2048, 1024, false, true, false, false, true);
test_entry!(crest_512_12, 512, 2048, false, true, false, false, true);
test_entry!(crest_2048_13, 2048, 1024, false, true, true, false, true);
test_entry!(crest_512_13, 512, 2048, false, true, true, false, true);
test_entry!(crest_2048_14, 2048, 1024, true, false, false, false, true);
test_entry!(crest_512_14, 512, 2048, true, false, false, false, true);
test_entry!(crest_2048_15, 2048, 1024, true, false, false, true, true);
test_entry!(crest_512_15, 512, 2048, true, false, false, true, true);
test_entry!(crest_2048_16, 2048, 1024, true, false, true, false, true);
test_entry!(crest_512_16, 512, 2048, true, false, true, false, true);
test_entry!(crest_2048_17, 2048, 1024, true, false, true, true, true);
test_entry!(crest_512_17, 512, 2048, true, false, true, true, true);
test_entry!(crest_2048_18, 2048, 1024, true, true, false, false, true);
test_entry!(crest_512_18, 512, 2048, true, true, false, false, true);
test_entry!(crest_2048_19, 2048, 1024, true, true, true, false, true);
test_entry!(crest_512_19, 512, 2048, true, true, true, false, true);
