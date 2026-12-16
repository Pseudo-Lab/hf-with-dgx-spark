//! Store sign and mantissa verbatim. Every lane owns 64 BF16 weights
//! in m16n8k16 order, with 3-bit exponents and a 32-bit escape word.
//! A tagged index selects 64 explicit exponent bytes when that would
//! lose information. The representation covers all BF16 bit patterns.
//!
//! SAFETY: internal launches from exponent.py on contiguous, disjoint
//! GB10 buffers. One warp per 16 x 128 tile when packing or restoring.
//! raw is BF16[E,M,K], E=1..256. Each 64 weights need 16 low words,
//! 7 high words, and one temporary flag. The side buffer holds exactly
//! 16 words per flagged lane, using an inclusive sum of those flags.
//! Never modify packed data or expose an untrusted route plan. Decode
//! launches one warp per 16 outputs per job, using the private top-8
//! route or coalesced slots. Prefill jobs and inclusive offsets come from
//! kernels.schedule for 1..65536 sorted expert assignments only.
use super::{
    experts::{bf, combine, mma},
    ld,
};
use core::arch::{asm, nvptx::*};

const LITERAL: u32 = 0xff000000;
#[inline(always)]
unsafe fn shuffle(x: u32, y: u32, k: u32) -> u32 {
    let r: u32;
    asm!("prmt.b32 {r},{x},{y},{k};",r=out(reg32)r,x=in(reg32)x,y=in(reg32)y,k=in(reg32)k,options(nomem,nostack,pure));
    r
}

#[inline(always)]
fn expand_four(mut a: u32) -> u32 {
    a = (a & 255) | ((a & 0xff00) << 8);
    a = (a & 0x000f000f) | ((a & 0x00f000f0) << 4);
    (a + 0x69696969) + ((((a + 0x04040404) >> 4) & 0x01010101) * 7)
}

#[inline(always)]
unsafe fn expand<const NIBBLES: bool>(v: u32, extra: [u32; 2], start: &mut u32) -> u32 {
    let bad = (v + 0x01010101) & 0x08080808;
    let base = v + 0x75757575;
    if NIBBLES {
        // A marker in bit 3 of each byte becomes bit 0 of nibbles 1..4.
        // Multiplying by five ones gives the entering escape index for
        // each byte and the next count. At most eight escapes occur in
        // an inline group, so no carry crosses the nibble boundaries.
        // Literal records ignore all selectors and reconstructed bytes.
        let s = shuffle(bad, 0, 0x3120);
        let flags = ((s & 0x0808) << 1) | ((s & 0x08080000) >> 11);
        let ptr = (flags | *start).wrapping_mul(0x11111);
        *start = (ptr >> 16) & 15;
        let mapped = shuffle(extra[0], extra[1], ptr);
        let mask = (bad >> 3) * 255;
        return (mapped & mask) | (base & !mask);
    }
    // PRMT selects the next escaped exponent for each marked byte.
    // A selector for a non-escape may run past the end and is masked away.
    // Each marked byte contributes 8. Multiplication by 0x01010101
    // forms byte-wise prefix sums, including the current byte. An
    // inline group has at most eight marks so no carry crosses a byte.
    // Literal groups ignore these dummy results. Preserve low bits on
    // overflow even when Rust overflow checks are enabled.
    let total = bad
        .wrapping_mul(0x01010101)
        .wrapping_add(start.wrapping_mul(0x08080808));
    let ptr = *start | ((total & 0x38) << 1) | ((total & 0x3800) >> 3) | ((total & 0x380000) >> 7);
    *start = total >> 27;
    let mapped = shuffle(extra[0], extra[1], ptr);
    let mask = (bad >> 3) * 255;
    (mapped & mask) | (base & !mask)
}
#[inline(always)]
unsafe fn interleave(lo: u32, exp: u32) -> [u32; 2] {
    let a = (lo & 0x7f7f7f7f) | ((exp & 0x01010101) << 7);
    let b = (lo & 0x80808080) | ((exp >> 1) & 0x7f7f7f7f);
    [shuffle(a, b, 0x5140), shuffle(a, b, 0x7362)]
}
#[inline(always)]
fn codes4(code: [u32; 3], n: usize) -> u32 {
    let z = if n < 6 {
        code[n / 2] >> (3 * (n % 2))
    } else if n == 6 {
        ((code[0] >> 6) & 0x03030303) | ((code[1] >> 4) & 0x04040404)
    } else {
        ((code[1] >> 7) & 0x01010101) | ((code[2] >> 5) & 0x06060606)
    };
    z & 0x07070707
}

// One warp for each 16 x 128 tile. Only the storage conversion uses
// grid.y for the number of 128-column tiles of the source matrix.
#[inline(always)]
unsafe fn position() -> (u32, u32, u32, u32) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let k = _grid_dim_y() * 128;
    let g = (t / 32) * _grid_dim_y() + _block_idx_y();
    let offset = (t / 32 * 16 + lane / 4) * (k / 2) + _block_idx_y() * 64 + lane % 4;
    (g, lane, offset, k)
}

#[inline(always)]
unsafe fn extract(raw: *const u32, p: u32) -> (u32, u32) {
    let a = ld(raw, p);
    let b = ld(raw, p + 4);
    let l = shuffle(a, b, 0x6420);
    let h = shuffle(a, b, 0x7531);
    (
        (l & 0x7f7f7f7f) | (h & 0x80808080),
        ((h & 0x7f7f7f7f) << 1) | ((l >> 7) & 0x01010101),
    )
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn exp_pack(
    raw: *const u32,
    low: *mut u32,
    high: *mut u32,
    flags: *mut u32,
) {
    let (g, lane, origin, k) = position();
    let mut exceptions = 0u32;
    let mut extra = 0u32;
    let mut invalid = false;
    for h in 0..2 {
        let mut q = [0u32; 8];
        for n in 0..8 {
            let i = h * 8 + n;
            let (lo, ex) = extract(raw, origin + i / 2 * 8 + (i % 2) * (k * 4));
            *low.add((g * 512 + i * 32 + lane) as usize) = lo;
            let mut code = 0;
            for j in 0..4 {
                let e = (ex >> (j * 8)) & 255;
                let symbol = if (117..=123).contains(&e) {
                    e - 117
                } else {
                    invalid |= !(105..=127).contains(&e);
                    let digit = if e < 117 {
                        e.wrapping_sub(105)
                    } else {
                        e - 112
                    };
                    extra |= (digit & 15) << ((exceptions % 8) * 4);
                    exceptions += 1;
                    7
                };
                code |= symbol << (j * 8);
            }
            q[n as usize] = code;
        }
        let addr = high.add((g * 224 + h * 96 + lane) as usize);
        *addr = q[0] | (q[1] << 3) | ((q[6] & 0x03030303) << 6);
        *addr.add(32) =
            q[2] | (q[3] << 3) | ((q[6] & 0x04040404) << 4) | ((q[7] & 0x01010101) << 7);
        *addr.add(64) = q[4] | (q[5] << 3) | ((q[7] & 0x06060606) << 5);
    }
    // The high byte 0xff is reserved. Send colliding valid payloads
    // through the literal path too, even when there are only eight escapes.
    let literal = invalid || exceptions > 8 || extra >= LITERAL;
    *high.add((g * 224 + 192 + lane) as usize) = if literal { LITERAL } else { extra };
    *flags.add((g * 32 + lane) as usize) = literal as u32;
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn exp_side(
    raw: *const u32,
    high: *mut u32,
    prefix: *const u32,
    side: *mut u32,
) {
    let (g, lane, origin, k) = position();
    let addr = high.add((g * 224 + 192 + lane) as usize);
    if *addr == LITERAL {
        let idx = ld(prefix, g * 32 + lane) - 1;
        *addr = LITERAL | idx;
        for i in 0..16 {
            let (_, ex) = extract(raw, origin + i / 2 * 8 + (i % 2) * (k * 4));
            *side.add((idx * 16 + i) as usize) = ex;
        }
    }
}

// Pack two adjacent 64-value lanes into one 32-bit escape word.
// Each lane reads from the low end. Odd lanes reverse all 32 bits.
// Count actual escapes, including digit zero. Unused nibbles are zero
// only before joining. Report a collision with the marker in either view.
#[inline(always)]
unsafe fn escapes(src: *const u32, origin: u32) -> u32 {
    let mut hits = 0;
    for h in 0..2 {
        let base = origin + h * 96;
        let c = [ld(src, base), ld(src, base + 32), ld(src, base + 64)];
        for n in 0..8 {
            hits += ((codes4(c, n) + 0x01010101) & 0x08080808).count_ones();
        }
    }
    hits
}

#[inline(always)]
fn tag_pos(i: u32) -> u32 {
    i / 32 * 416 + 384 + i % 32
}

// The grid covers exactly numel / 128 pairs, 16 per 16x128 tile.
// Store the code planes of two tiles back to back, then 32 tags.
// 416 words per two tiles keeps every plane 128-byte aligned.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn zip_plan(high: *const u32, paired: *mut u32, flags: *mut u32) {
    let i = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let src = i / 16 * 224 + (i % 16) * 2;
    let dst = i / 32 * 416 + (i / 16 % 2) * 192 + (i % 16) * 2;
    for plane in 0..6 {
        for off in 0..2 {
            *paired.add((dst + 32 * plane + off) as usize) = ld(high, src + 32 * plane + off);
        }
    }
    let a = ld(high, src + 192);
    let b = ld(high, src + 193);
    let tag = a | b.reverse_bits();
    let count = escapes(high, src) + escapes(high, src + 1);
    let spill = a >= LITERAL
        || b >= LITERAL
        || count > 8
        || tag >= LITERAL
        || tag.reverse_bits() >= LITERAL;
    *paired.add(tag_pos(i) as usize) = if spill { LITERAL } else { tag };
    *flags.add(i as usize) = spill as u32;
}

// Each overflow stores two *original* words in front of the literal
// table. Round this region up to whole 16-word literal records. At
// most 2^22 pairs and 2^23 original records exist. Even if every pair
// and every lane overflows, the two index spaces each fit in 24 bits.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn zip_side(
    high: *const u32,
    paired: *mut u32,
    prefix: *const u32,
    values: *mut u32,
) {
    let i = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let addr = paired.add(tag_pos(i) as usize);
    if *addr == LITERAL {
        let index = ld(prefix, i) - 1;
        let count = ld(prefix, _grid_dim_x() * _block_dim_x() - 1);
        let shift = count.div_ceil(8);
        let src = i / 16 * 224 + (i % 16) * 2 + 192;
        for lane in 0..2 {
            let v = ld(high, src + lane);
            *values.add((2 * index + lane) as usize) = if v >= LITERAL { v + shift } else { v };
        }
        *addr = LITERAL | index;
    }
}

// Sequence every escape in the same order as the encoder. Two groups
// of eight 4-byte codes use three u32 each. No BF16 arithmetic on storage.
#[derive(Copy, Clone)]
pub(super) struct Data {
    pub(super) low: *const u32,
    pub(super) high: *const u32,
    pub(super) side: *const u32,
}

// SAFETY: The vector layout interleaves the first two planes per
// lane. Both 96-word half tiles and both 224- and 416-word rows start on an
// 8-byte boundary. The last, scalar plane stays at word 64.
#[inline(always)]
unsafe fn code_pair(p: *const u32, off: u32) -> [u32; 2] {
    let x: u32;
    let y: u32;
    asm!("ld.global.v2.u32 {{{x},{y}}}, [{addr}];",
        addr = in(reg64) p.add(off as usize),
        x = out(reg32) x,
        y = out(reg32) y,
        options(readonly, nostack));
    [x, y]
}

impl Data {
    // Keep the four K16 steps explicit. The medium grouped path alternates
    // three accumulators and uses a loop over two half tiles to save registers.
    // Decode needs both halves in flight to hide the exponent load.
    #[inline(always)]
    pub(super) unsafe fn tile(
        self,
        g: u32,
        lane: u32,
        wide: bool,
        prefetch: bool,
        body: impl FnMut(u32, [u32; 4]),
    ) {
        self.read::<false, false, false>(g, lane, wide, prefetch, body)
    }

    #[inline(always)]
    pub(super) unsafe fn read<const ZIP: bool, const VECTOR: bool, const NIBBLES: bool>(
        self,
        g: u32,
        lane: u32,
        wide: bool,
        prefetch: bool,
        mut body: impl FnMut(u32, [u32; 4]),
    ) {
        let (ptr, raw) = if ZIP {
            let base = (g / 2) * 416;
            let code = base + (g % 2) * 192 + lane;
            let tag = ld(self.high, base + 384 + (g % 2) * 16 + lane / 2);
            let word = if tag >= LITERAL {
                ld(self.side, (tag & 0x00ffffff) * 2 + lane % 2)
            } else if lane % 2 == 0 {
                tag
            } else {
                tag.reverse_bits()
            };
            (code, word)
        } else {
            let p = g * 224 + lane;
            (p, ld(self.high, p + 192))
        };
        // Decode eight nibbles only once per 64 weights. Their byte
        // order is the order in which the two MMA subtiles consume them.
        let extra = [expand_four(raw), expand_four(raw >> 16)];
        let mut start = 0u32;
        macro_rules! half_tile {
            ($outer:expr) => {{
                let h: u32 = $outer;
                let p = ptr + h * 96;
                // Four consecutive sign/fraction words per lane, always
                // 16-byte aligned. Load a whole half tile before decoding.
                let low = g * 512 + h * 256 + lane * 4;
                let first = if VECTOR {
                    super::vector(self.low, low)
                } else {
                    [0; 4]
                };
                let second = if VECTOR {
                    super::vector(self.low, low + 128)
                } else {
                    [0; 4]
                };
                let head = if VECTOR {
                    code_pair(self.high, p + lane)
                } else {
                    [ld(self.high, p), ld(self.high, p + 32)]
                };
                let mut direct = [0u32; 8];
                if prefetch && raw >= LITERAL {
                    for i in 0..8 {
                        direct[i as usize] = ld(self.side, (raw & 0x00ffffff) * 16 + h * 8 + i);
                    }
                }
                let codes = [head[0], head[1], ld(self.high, p + 64)];
                macro_rules! step {
                    ($inner:literal) => {{
                        let s: u32 = $inner;
                        let j = h * 4 + s;
                        let mut w = [0u32; 4];
                        for half in 0..2 {
                            let i = j * 2 + half;
                            let q = codes4(codes, (s * 2 + half) as usize);
                            let reconstructed = expand::<NIBBLES>(q, extra, &mut start);
                            let ex = if raw < LITERAL {
                                reconstructed
                            } else if prefetch {
                                direct[(s * 2 + half) as usize]
                            } else {
                                ld(self.side, (raw & 0x00ffffff) * 16 + i)
                            };
                            let lo = if !VECTOR {
                                ld(self.low, g * 512 + i * 32 + lane)
                            } else if s < 2 {
                                first[((s * 2 + half) % 4) as usize]
                            } else {
                                second[((s * 2 + half) % 4) as usize]
                            };
                            let pair = interleave(lo, ex);
                            w[half as usize] = pair[0];
                            w[half as usize + 2] = pair[1];
                        }
                        body(j, w);
                    }};
                }
                step!(0);
                step!(1);
                step!(2);
                step!(3);
            }};
        }
        if wide {
            half_tile!(0);
            half_tile!(1);
        } else {
            for h in 0..2 {
                half_tile!(h);
            }
        }
    }
}

#[inline(always)]
unsafe fn unpack<const ZIP: bool, const VECTOR: bool>(
    low: *const u32,
    high: *const u32,
    side: *const u32,
    raw: *mut u32,
) {
    let (g, lane, origin, k) = position();
    let data = Data { low, high, side };
    data.read::<ZIP, VECTOR, false>(g, lane, false, false, |j, w| {
        for half in 0..2 {
            let addr = raw.add((origin + j * 8 + half * (k * 4)) as usize);
            *addr = w[half as usize];
            *addr.add(4) = w[half as usize + 2];
        }
    });
}

macro_rules! restore {
    ($name:ident,$zip:literal,$vector:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            low: *const u32,
            high: *const u32,
            side: *const u32,
            raw: *mut u32,
        ) {
            unpack::<$zip, $vector>(low, high, side, raw);
        }
    };
}
restore!(exp_restore, false, false);
restore!(vexp_restore, false, true);
restore!(zip_restore, true, false);
restore!(vzip_restore, true, true);

// A verification block can supply up to eight positions per expert.
// Unlike grouped prefill, even a single position uses the MMA reduction.
#[inline(always)]
unsafe fn project<const ZIP: bool, const VECTOR: bool, const K: u32, const M: u32>(
    x: *const u32,
    data: Data,
    labels: *const i32,
    y: *mut u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let r = t / 32;
    let row = lane / 4;
    let l = lane % 4;
    let slot = _block_idx_y();
    let single = _grid_dim_y() == 8;
    let meta = labels.add((slot * if single { 2 } else { 9 }) as usize);
    let id = ld(meta, 0);
    if !(0..256).contains(&id) {
        return;
    }
    let e = id as u32;
    let index = if single {
        slot
    } else {
        ld(meta, 1 + row).max(0) as u32
    };
    let input = if K == 2048 { index / 8 } else { index };
    let mut acc = [0f32; 4];
    for i in 0..K / 128 {
        let g = (e * (M / 16) + r) * (K / 128) + i;
        data.read::<ZIP, VECTOR, false>(g, lane, true, true, |j, w| {
            let f = input * (K / 2) + i * 64 + j * 8 + l;
            acc = mma(w, ld(x, f), ld(x, f + 4), acc);
        });
    }
    if single {
        if l == 0 {
            let off = (slot * M + r * 16 + row) as usize;
            *y.add(off) = bf(acc[0]);
            *y.add(off + 8) = bf(acc[2]);
        }
    } else {
        for k in 0..2 {
            let z = ld(meta, 1 + l * 2 + k);
            if z >= 0 {
                let off = (z as u32 * M + r * 16 + row) as usize;
                *y.add(off) = bf(acc[k as usize]);
                *y.add(off + 8) = bf(acc[k as usize + 2]);
            }
        }
    }
}

macro_rules! projection {
    ($name:ident,$zip:literal,$vector:literal,$k:literal,$m:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            labels: *const i32,
            y: *mut u16,
        ) {
            project::<$zip, $vector, $k, $m>(x, Data { low, high, side }, labels, y);
        }
    };
}
projection!(exp_up, false, false, 2048, 1024);
projection!(zip_up, true, false, 2048, 1024);
projection!(vzip_up, true, true, 2048, 1024);
projection!(exp_down, false, false, 512, 2048);
projection!(zip_down, true, false, 512, 2048);
projection!(vzip_down, true, true, 512, 2048);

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
unsafe fn group<
    const ZIP: bool,
    const VECTOR: bool,
    const K: u32,
    const M: u32,
    const W: usize,
    const MED: bool,
>(
    x: *const u32,
    data: Data,
    offs: *const u32,
    labels: *const u32,
    y: *mut u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let r = t / 32;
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
    // Ordinary jobs have a zero high field and at most 128 subtiles.
    let slot = e + (job >> 16) * 256;
    let count = ld(offs, slot);
    let start = if slot == 0 { 0 } else { ld(offs, slot - 1) };
    let offset = (job / 256 % 256) * (W as u32 * 8);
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
    for i in 0..K / 128 {
        let g = (e * (M / 16) + r) * (K / 128) + i;
        // Paired prefill unrolls both halves only for the largest jobs.
        // Prefetch literal words before the MMA loop except in short
        // up projections. Keep the original non-paired path identical.
        data.read::<ZIP, VECTOR, ZIP>(
            g,
            lane,
            if ZIP {
                W == 8
            } else {
                !MED && (K == 2048 || W == 8)
            },
            if ZIP {
                W != 2 || K == 512
            } else {
                !MED && (K == 512 || W == 2)
            },
            |j, w| {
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
            },
        );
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
unsafe fn read_f32(a: u32, index: u32) -> f32 {
    f32::from_bits(if index == 0 { a << 16 } else { a & 0xffff0000 })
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
unsafe fn singleton<const ZIP: bool, const VECTOR: bool, const K: u32, const M: u32>(
    x: *const u32,
    data: Data,
    offs: *const u32,
    labels: *const u32,
    y: *mut u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let r = t / 32;
    let row = lane / 4;
    let l = lane % 4;
    let e = ld(labels, _block_idx_y());
    // See group(): the unused slots have no expert or output row.
    if e == u32::MAX {
        return;
    }
    let start = if e == 0 { 0 } else { ld(offs, e - 1) };
    let e = e % 256; // one independent run per (prompt, expert)
    let mut up = [[0f32; 4]; 2];
    let mut down = [[0f32; 8]; 2];
    for i in 0..K / 128 {
        let g = (e * (M / 16) + r) * (K / 128) + i;
        data.read::<ZIP, VECTOR, false>(g, lane, false, false, |j, w| {
            let f = start * (K / 2) + i * 64 + j * 8 + l;
            for h in 0..2 {
                let mut dot = 0f32;
                for z in 0..2 {
                    let a = w[h + 2 * z];
                    let b = ld(x, f + z as u32 * 4);
                    let v0 = read_f32(a, 0) * read_f32(b, 0);
                    let v1 = read_f32(a, 1) * read_f32(b, 1);
                    if K == 2048 {
                        up[h][z * 2] += v0;
                        up[h][z * 2 + 1] += v1;
                    } else {
                        for s in 0..4 {
                            dot += select(v0, row * 4 + s);
                            dot += select(v1, row * 4 + s);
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
        if l == 0 {
            *y.add((start * M + r * 16 + row) as usize + h * 8) = bf(v);
        }
    }
}

macro_rules! prefill {
    ($name:ident,$zip:literal,$vector:literal,$k:literal,$m:literal,$w:literal,$med:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            offs: *const u32,
            labels: *const u32,
            y: *mut u16,
        ) {
            let data = Data { low, high, side };
            if $w == 0 {
                singleton::<$zip, $vector, $k, $m>(x, data, offs, labels, y);
            } else {
                group::<$zip, $vector, $k, $m, $w, $med>(x, data, offs, labels, y);
            }
        }
    };
}
prefill!(exp_one_up, false, false, 2048, 1024, 0, false);
prefill!(zip_one_up, true, false, 2048, 1024, 0, false);
prefill!(vzip_one_up, true, true, 2048, 1024, 0, false);
prefill!(exp_one_down, false, false, 512, 2048, 0, false);
prefill!(zip_one_down, true, false, 512, 2048, 0, false);
prefill!(vzip_one_down, true, true, 512, 2048, 0, false);
prefill!(exp_short_up, false, false, 2048, 1024, 2, false);
prefill!(zip_short_up, true, false, 2048, 1024, 2, false);
prefill!(vzip_short_up, true, true, 2048, 1024, 2, false);
prefill!(exp_short_down, false, false, 512, 2048, 2, false);
prefill!(zip_short_down, true, false, 512, 2048, 2, false);
prefill!(vzip_short_down, true, true, 512, 2048, 2, false);
prefill!(exp_mid_up, false, false, 2048, 1024, 4, true);
prefill!(zip_mid_up, true, false, 2048, 1024, 4, true);
prefill!(vzip_mid_up, true, true, 2048, 1024, 4, true);
prefill!(exp_mid_down, false, false, 512, 2048, 4, true);
prefill!(zip_mid_down, true, false, 512, 2048, 4, true);
prefill!(vzip_mid_down, true, true, 512, 2048, 4, true);
prefill!(exp_long_up, false, false, 2048, 1024, 8, false);
prefill!(zip_long_up, true, false, 2048, 1024, 8, false);
prefill!(vzip_long_up, true, true, 2048, 1024, 8, false);
prefill!(exp_long_down, false, false, 512, 2048, 8, false);
prefill!(zip_long_down, true, false, 512, 2048, 8, false);
prefill!(vzip_long_down, true, true, 512, 2048, 8, false);
