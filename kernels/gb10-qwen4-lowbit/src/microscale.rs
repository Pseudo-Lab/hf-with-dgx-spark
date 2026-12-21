//! Qwen4, 32 weights per 128-bit payload. Each quartet of lanes votes on
//! four check bits, selecting one of 16 fixed scales without side metadata.
//! Unsigned levels are BF16 products rounded once during table generation.
//! One packed word per lane supplies four m16n8k16 register pairs. Signs
//! land at bits 3/19, 7/23, 11/27, and 15/31 for the four output registers.
//!
//! SAFETY: all entry points run with complete warps. Pack one scale per
//! lane in each half warp (direct encoder), 128 threads and exactly E*M*K/256 blocks. Pass
//! E*M*K finite BF16 weights, 16*8 FP32 levels and E*M*K/8 writable words.
//! Restore consumes the packed words plus 256 bytes of level data, with
//! 128 threads, E*M/64 blocks by K/64, and E*M*K BF16 output elements.
//! Direct projection uses control=2*E+mapped, at most 1024 slots and
//! M/16 warps per slot. Grouped adaptive prompts use control=(slots<<9)|E,
//! 8..16384 slots, one grid row per private lane_jobs row, M/16 warps
//! per group and zero-initialized output for invalid labels.
//! Verification panels use the same control and 16..128 slots from
//! route.select. Each job covers at most eight slots. All slots are
//! written. Both inputs use a 4x4 transpose of BF16 pairs within K32,
//! aligned to 16 bytes, from gather_vectors or the gated activation.
//! Python guards the Qwen4 shapes and alignments. All maps are private
//! outputs from the validated router. Inputs and outputs are disjoint.

#[path = "lane_words.rs"]
mod lane_words;
#[path = "pair_words.rs"]
mod pair_words;
#[path = "sign_words.rs"]
mod sign_words;
use super::experts::{bf, mma};
use super::{ld, rows::each4, vector};
use core::arch::{asm, nvptx::*};
#[inline(always)]
unsafe fn lut(a: u32, b: u32, c: u32) -> u32 {
    let v: u32;
    asm!("prmt.b32 {v},{a},{b},{c};",a=in(reg32)a,b=in(reg32)b,c=in(reg32)c,v=out(reg32)v,options(pure,nomem,nostack));
    v
}
#[inline(always)]
unsafe fn lane_read(x: u32, which: u32) -> u32 {
    let v: u32;
    asm!("shfl.sync.idx.b32 {v},{x},{lane},31,0xffffffff;",x=in(reg32)x,lane=in(reg32)which,v=out(reg32)v,options(nomem,nostack));
    v
}

#[inline(always)]
pub(super) unsafe fn load_book(book: *const u32) -> u32 {
    let shared: u32;
    asm!("{{.shared .align 16 .b8 tablemem[256];mov.u32 {p},tablemem;}}",p=out(reg32)shared,options(nostack));
    if _thread_idx_x() < 32 {
        let i = _thread_idx_x();
        asm!("st.shared.b64 [{p}],{w};",p=in(reg32)shared+i*8,w=in(reg64)ld(book.cast::<u64>(),i),options(nostack));
    }
    asm!("bar.sync 0;", options(nostack));
    shared
}

#[inline(always)]
pub(super) unsafe fn values(w: u32, base: u32, smem: u32) -> [u32; 4] {
    decode::<false>(w, base, smem)
}

#[inline(always)]
unsafe fn decode<const SIGNED: bool>(w: u32, base: u32, smem: u32) -> [u32; 4] {
    let votes: u32;
    let parity = if SIGNED { 0x33333333 } else { 0x99999999 };
    let b = (w & parity).count_ones() & 1;
    asm!("{{.reg .pred test; setp.ne.u32 test,{bit},0; vote.sync.ballot.b32 {p},test,0xffffffff;}}",
       bit=in(reg32)b,p=out(reg32)votes,options(nomem,nostack));
    let i = (votes >> base) & 15;
    let [p, q, r, s] = {
        let a: u32;
        let d: u32;
        let c: u32;
        let b: u32;
        asm!("ld.shared.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",
               p=in(reg32)smem+i*16,a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,options(readonly,nostack));
        [a, b, c, d]
    };
    let ctr = w & 0x77777777;
    let a = lut(p, q, ctr);
    let b = lut(r, s, ctr);
    let c = lut(p, q, ctr >> 16);
    let d = lut(r, s, ctr >> 16);
    if SIGNED {
        // The third bit refines the magnitude. The sign is already
        // included in this eight-entry table and uses index bit one.
        return [
            lut(a, b, 0x6240),
            lut(a, b, 0x7351),
            lut(c, d, 0x6240),
            lut(c, d, 0x7351),
        ];
    }
    [
        lut(a, b, 0x5140) | ((w << 12) & 0x80008000),
        lut(a, b, 0x7362) | ((w << 8) & 0x80008000),
        lut(c, d, 0x5140) | ((w << 4) & 0x80008000),
        lut(c, d, 0x7362) | (w & 0x80008000),
    ]
}
// The nested two-bit word is [sign, coarse magnitude] per pair of
// bits. Adjacent columns become alternate nibbles, ordered 0,2,1,3,
// 4,6,5,7. This lets PRMT select a pair of signed BF16 values at once.
#[inline(always)]
unsafe fn decode2(w: u32, base: u32, pair: u32) -> [u32; 4] {
    let votes: u32;
    let b = w.count_ones() & 1;
    asm!("{{.reg .pred test; setp.ne.u32 test,{bit},0; vote.sync.ballot.b32 {p},test,0xffffffff;}}",
       bit=in(reg32)b,p=out(reg32)votes,options(nomem,nostack));
    let a = lane_read(pair, (votes >> base) & 15);
    let b = a ^ 0x80008000;
    // 0,1,2,3 become selectors 10,32,54,76 (hex). No byte can carry.
    let lo = (w & 0x03030303) * 0x22 + 0x10101010;
    let hi = ((w >> 4) & 0x03030303) * 0x22 + 0x10101010;
    [
        lut(a, b, lo),
        lut(a, b, hi),
        lut(a, b, lo >> 16),
        lut(a, b, hi >> 16),
    ]
}

#[inline(always)]
unsafe fn nested<const BITS: u32>(w: u32, base: u32, table: u32) -> [u32; 4] {
    if BITS == 4 {
        values(w, base, table)
    } else if BITS == 2 {
        decode2(w, base, table)
    } else {
        decode::<true>(w, base, table)
    }
}

#[inline(always)]
unsafe fn words<const BITS: u32, const STREAM: bool>(
    low: *const u32,
    ptr: u32,
    offset: u32,
) -> [u32; 4] {
    if BITS == 4 {
        return vector(low, ptr * 4);
    }
    let pair = if STREAM {
        let packed: u64;
        asm!("ld.global.cs.u64 {a},[{p}];",a=out(reg64)packed,p=in(reg64)low.add((ptr*2)as usize),options(readonly,nostack));
        packed
    } else {
        ld(low.cast::<u64>(), ptr)
    };
    let base = [pair as u32, (pair >> 32) as u32];
    let extra = if BITS != 3 {
        0
    } else if STREAM {
        let plane: u32;
        asm!("ld.global.cs.u32 {a},[{p}];",a=out(reg32)plane,p=in(reg64)low.add((offset+ptr)as usize),options(readonly,nostack));
        plane
    } else {
        ld(low, offset + ptr)
    };
    let mut result = [0u32; 4];
    each4!(4, j, {
        let front = (base[j / 2] >> (2 * (j % 2))) & 0x33333333;
        let back = ((extra >> j) & 0x11111111) << 2;
        result[j] = front | back;
    });
    result
}

// A reserved selector pattern names eight BF16 values in a side array.
// For capacity 320, selectors 1..7 are zero and selector 0 is below 4.
// For capacity 2048, selectors 2..7 are zero and selector 1 is below 2.
// The host relocates any coincidental marker before packing. Malformed
// words must still stay inside the selected expert's array.
#[inline(always)]
unsafe fn repaired<const LIMIT: u32, const LAYOUT: u32, const K: u32>(
    word: u32,
    tags: u32,
    sm: u32,
    low: *const u32,
    pairs: u32,
    expert: u32,
) -> [u32; 4] {
    if LIMIT != 0 && LAYOUT == 1 {
        // Choose a valid address even for ordinary selectors. A cleared
        // predicate never issues the global load. Using the same two table
        // reads for every lane avoids branching around them on rare hits.
        let cap = if LIMIT == 320 { 4 } else { 32 };
        let idx = if LIMIT == 320 {
            ((tags & 127) * 4 + (word & 3)).min(319)
        } else {
            (tags & 127) * 16 + (word & 7) + ((word >> 1) & 8)
        };
        let ptr = low.add(((pairs / 8) * 31 + (expert * LIMIT + idx) * 4) as usize);
        let [mut a, mut b, mut c, mut d] = sign_words::decode::<LAYOUT>(word, tags, sm);
        if LIMIT == 320 && K == 2048 {
            // The rarer gate/up markers do better with the compiler's select.
            if word < cap {
                return vector(ptr, 0);
            }
        } else {
            asm!("{{ .reg .pred take; setp.lt.u32 take,{w},{cap};",
                "@take ld.global.v4.u32 {{{a},{b},{c},{d}}},[{ptr}]; }}",
                a=inout(reg32)a,b=inout(reg32)b,c=inout(reg32)c,d=inout(reg32)d,
                w=in(reg32)word,cap=in(reg32)cap,ptr=in(reg64)ptr,options(readonly,nostack));
        }
        return [a, b, c, d];
    }
    if LIMIT != 0 && word < (if LIMIT == 320 { 4 } else { 32 }) {
        let i = if LIMIT == 320 {
            ((tags & 127) * 4 + word).min(319)
        } else {
            (tags & 127) * 16 + (word & 7) + ((word >> 1) & 8)
        };
        // For width 31 there are 31 u32s per 256 original weights,
        // followed by LIMIT four-word records per expert.
        return vector(low, (pairs / 8) * 31 + (expert * LIMIT + i) * 4);
    }
    sign_words::decode::<LAYOUT>(word, tags, sm)
}

// SAFETY: for BITS=2 or 3 the plane buffer is u64 aligned, with
// E*M*K/32 u64s and (only at 3 bits) E*M*K/32 additional u32s.
// Two-bit books have 16 BF16 pairs, three-bit books have 16 signed
// eight-level records. Control stores twice the number of experts.
#[inline(always)]
unsafe fn apply<
    const K: u32,
    const M: u32,
    const BITS: u32,
    const STREAM: bool,
    const PAIRS: bool,
    const VECTORS: bool,
    const WALSH: bool,
    const LAYOUT: u32,
    const LIMIT: u32,
>(
    x: *const u32,
    low: *const u32,
    book: *const u32,
    labels: *const i32,
    y: *mut u16,
    control: u64,
    slots: u32,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t & 31;
    let row = t / 32 * 16 + lane / 4;
    let l = lane % 4;
    let slot = _block_idx_y();
    // STREAM selects cache policy. Only the old scalar streaming kernels
    // also imply a direct route. Vector panels always consume gather's
    // nine-word descriptor, including its -1 sentinels for unused lanes.
    let mapped = if VECTORS {
        true
    } else {
        !STREAM && control & 1 != 0
    };
    let cap = control >> 1;
    let meta = labels.add((slot * if mapped { 9 } else { 2 }) as usize);
    let id = if mapped {
        ld(meta, 0) as i64
    } else {
        ld(meta.cast::<i64>(), 0)
    };
    if (id as u64) >= cap {
        if !mapped && l == 0 {
            let out = (slot * M + row) as usize;
            *y.add(out) = 0;
            *y.add(out + 8) = 0;
        }
        return;
    }
    let shared = if matches!(LAYOUT, 10 | 12) {
        sign_words::stage_dual::<false, 16>(book, (id as u32 * M + row) / 128)
    } else if matches!(LAYOUT, 11 | 13) {
        sign_words::stage_dual::<false, 8>(book, (id as u32 * M + row) / 128)
    } else if matches!(LAYOUT, 6 | 7) {
        sign_words::stage_dual::<true, 0>(book, (id as u32 * M + row) / 128)
    } else if matches!(LAYOUT, 4 | 5 | 8 | 9) {
        sign_words::stage_dual::<false, 0>(book, (id as u32 * M + row) / 128)
    } else if LAYOUT == 3 {
        sign_words::stage_scaled(book, (id as u32 * M + row) / 128)
    } else if const { matches!(BITS, 23 | 31 | 32 | 84) } {
        sign_words::stage::<LAYOUT>(book)
    } else if PAIRS {
        pair_words::load::<BITS>(book)
    } else if BITS == 2 {
        ld(book, lane & 15)
    } else if STREAM && BITS == 25 && !WALSH {
        lane_words::load_pairs(book)
    } else {
        load_book(book)
    };
    let e = id as u32;
    let ix = if mapped {
        ld(meta, 1 + lane / 4) as u32
    } else {
        slot
    };
    let index = if (STREAM && !VECTORS) || ix < slots {
        ix
    } else {
        0
    };
    let input = if K == 2048 { index / 8 } else { index };
    let mut acc = [0f32; 4];

    // A single position consumes each weight once. Avoid allocating it
    // for a long lifetime and unroll all eight panels on the down path.
    // Verifier panels have more independent work per job. Limit the
    // unrolling to two K64 tiles to keep multiple jobs in flight.
    let step = if const { VECTORS && matches!(BITS, 23 | 31 | 84) } {
        // Schedule the packed sign table separately from the single-token kernels.
        match (BITS, K) {
            (23, 2048) => 4,
            (31, 2048) => 8,
            (84, 2048) => 8,
            (23, 512) => 8,
            (31, 512) => 8,
            (84, 512) => 8,
            _ => 2,
        }
    } else if LAYOUT == 1 && LIMIT != 0 {
        // Eight independent K64 panels. Split the levels and signs in
        // shared memory for these aligned single-route projections.
        8
    } else if LAYOUT != 0 {
        // Keep four panels live for gate/up. Unroll the shorter down axis.
        if K == 2048 {
            4
        } else {
            8
        }
    } else if VECTORS {
        2
    } else if STREAM && (const { BITS == 25 || BITS == 23 } || K == 512) {
        8
    } else {
        4
    };
    macro_rules! panel {
        ($pos:expr,$packet:expr) => {
            panel!($pos, $packet, [0u32; 4])
        };
        ($pos:expr,$packet:expr,$digits:expr) => {{
            let separate = $digits;
            let p = $pos;
            let ptr = ((e * M + row) / 16 * (K / 64) + p) * 32 + lane;
            let ix = input * (K / 2) + p * 32 + l;
            // One u64 per lane in the coarse plane. The refinement
            // reader indexes u32s, so skip both halves of every pair.
            let pair_count = cap as u32 * (M * (K / 32));
            let (raw, tags) = if matches!(LAYOUT, 5 | 6 | 8..=13) {
                (words::<2, STREAM>(low, ptr, 0), $packet)
            } else if const { matches!(BITS, 23 | 31 | 32 | 84) } {
                sign_words::fetch::<BITS, STREAM>(low, ptr, pair_count)
            } else if PAIRS {
                (pair_words::fetch::<BITS>(low, ptr, pair_count), 0)
            } else if BITS >= 25 {
                lane_words::fetch::<BITS, STREAM>(low, ptr, pair_count)
            } else {
                (words::<BITS, false>(low, ptr, 2 * pair_count), 0)
            };
            let base = lane & 28;
            macro_rules! advance {
                ($k:literal) => {{
                    let (a, b) = if const { matches!(BITS, 23 | 31 | 32 | 84) } {
                        (
                            repaired::<LIMIT, LAYOUT, K>(
                                raw[$k],
                                if const { matches!(LAYOUT, 8 | 9 | 12 | 13) } {
                                    separate[$k]
                                } else {
                                    tags >> (7 * $k)
                                },
                                shared,
                                low,
                                pair_count,
                                e,
                            ),
                            repaired::<LIMIT, LAYOUT, K>(
                                raw[$k + 1],
                                if const { matches!(LAYOUT, 8 | 9 | 12 | 13) } {
                                    separate[$k + 1]
                                } else {
                                    tags >> (7 * ($k + 1))
                                },
                                shared,
                                low,
                                pair_count,
                                e,
                            ),
                        )
                    } else if PAIRS {
                        (
                            pair_words::values::<BITS>(raw[$k], shared),
                            pair_words::values::<BITS>(raw[$k + 1], shared),
                        )
                    } else if BITS >= 25 {
                        (
                            lane_words::values::<BITS, STREAM, WALSH>(
                                raw[$k],
                                tags >> (4 * $k),
                                shared,
                            ),
                            lane_words::values::<BITS, STREAM, WALSH>(
                                raw[$k + 1],
                                tags >> (4 * ($k + 1)),
                                shared,
                            ),
                        )
                    } else {
                        (
                            nested::<BITS>(raw[$k], base, shared),
                            nested::<BITS>(raw[$k + 1], base, shared),
                        )
                    };
                    let x0 = ix + 8 * $k;
                    if VECTORS {
                        // Move the low two lane bits from a stride of
                        // one pair to four pairs. Keep the MMA order.
                        let [r, s, t, u] = vector(x, x0 + 3 * l);
                        acc = mma([a[0], b[0], a[1], b[1]], r, s, acc);
                        acc = mma([a[2], b[2], a[3], b[3]], t, u, acc);
                    } else {
                        acc = mma([a[0], b[0], a[1], b[1]], ld(x, x0), ld(x, x0 + 4), acc);
                        acc = mma([a[2], b[2], a[3], b[3]], ld(x, x0 + 8), ld(x, x0 + 12), acc);
                    }
                }};
            }
            advance!(0);
            advance!(2);
        }};
    }
    if matches!(LAYOUT, 5 | 6 | 8..=13) {
        let width = K / 64;
        let groups = width / 5;
        let tail = width % 5;
        let base = (e * M + row) / 16;
        let planes = cap as u32 * (M * (K / 32));
        let bulk_packets = planes / width * groups;
        for g in 0..groups {
            let mut packet = vector(low, 2 * planes + 4 * ((base * groups + g) * 32 + lane));
            macro_rules! bulk {
                ($n:literal) => {{
                    if const { matches!(LAYOUT, 8 | 9 | 12 | 13) } {
                        panel!(
                            g * 5 + $n,
                            0u32,
                            if const { LAYOUT == 9 && $n != 0 } {
                                sign_words::digits::<true>(&mut packet)
                            } else {
                                sign_words::digits::<false>(&mut packet)
                            }
                        );
                    } else {
                        panel!(g * 5 + $n, sign_words::peel(&mut packet));
                    }
                }};
            }
            bulk!(0);
            bulk!(1);
            bulk!(2);
            bulk!(3);
            bulk!(4);
        }
        let ptr = base * tail * 32 + lane;
        // Reuse the generic reader on the compacted tail. Its last
        // parameter is half the word offset of the first tag packet.
        let start = planes + 2 * bulk_packets;
        macro_rules! leftover {
            ($n:literal) => {{
                if const { matches!(LAYOUT, 8 | 9 | 12 | 13) } {
                    panel!(
                        groups * 5 + $n,
                        0u32,
                        sign_words::unpack_digits(low, ptr + $n * 32, start)
                    );
                } else {
                    panel!(
                        groups * 5 + $n,
                        sign_words::unpack84(low, ptr + $n * 32, start)
                    );
                }
            }};
        }
        leftover!(0);
        leftover!(1);
        if tail == 3 {
            leftover!(2);
        }
    } else {
        for chunk in 0..K / (64 * step) {
            panel!(chunk * step, 0);
            panel!(chunk * step + 1, 0);
            if step >= 4 {
                panel!(chunk * step + 2, 0);
                panel!(chunk * step + 3, 0);
            }
            if step == 8 {
                panel!(chunk * step + 4, 0);
                panel!(chunk * step + 5, 0);
                panel!(chunk * step + 6, 0);
                panel!(chunk * step + 7, 0);
            }
        }
    }

    if mapped {
        for i in 0..2 {
            let z = ld(meta, 1 + l * 2 + i) as u32;
            if z < slots {
                let off = (z * M + row) as usize;
                *y.add(off) = bf(acc[i as usize]);
                *y.add(off + 8) = bf(acc[2 + i as usize]);
            }
        }
    } else if l == 0 {
        let off = (slot * M + row) as usize;
        *y.add(off) = bf(acc[0]);
        *y.add(off + 8) = bf(acc[2]);
    }
}
macro_rules! entry {
    ($name:ident,$k:literal,$m:literal,$bits:literal) => {
        entry!($name, $k, $m, $bits, false);
    };
    ($name:ident,$k:literal,$m:literal,$bits:literal,$batch:literal) => {
        entry!($name, $k, $m, $bits, $batch, false);
    };
    ($name:ident,$k:literal,$m:literal,$bits:literal,$batch:literal,$stream:literal) => {
        entry!($name, $k, $m, $bits, $batch, $stream, false);
    };
    ($name:ident,$k:literal,$m:literal,$bits:literal,$batch:literal,$stream:literal,$pair:literal) => {
        entry!($name, $k, $m, $bits, $batch, $stream, $pair, false);
    };
    ($name:ident,$k:literal,$m:literal,$bits:literal,$batch:literal,$stream:literal,$pair:literal,$vectors:literal) => {
        entry!($name, $k, $m, $bits, $batch, $stream, $pair, $vectors, false);
    };
    ($name:ident,$k:literal,$m:literal,$bits:literal,$batch:literal,$stream:literal,$pair:literal,$vectors:literal,$walsh:literal) => {
        entry!($name, $k, $m, $bits, $batch, $stream, $pair, $vectors, $walsh, 0);
    };
    ($name:ident,$k:literal,$m:literal,$bits:literal,$batch:literal,$stream:literal,$pair:literal,$vectors:literal,$walsh:literal,$layout:literal) => {
        entry!($name, $k, $m, $bits, $batch, $stream, $pair, $vectors, $walsh, $layout, 0);
    };
    ($name:ident,$k:literal,$m:literal,$bits:literal,$batch:literal,$stream:literal,$pair:literal,$vectors:literal,$walsh:literal,$layout:literal,$limit:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            book: *const u32,
            labels: *const i32,
            y: *mut u16,
            control: u64,
        ) {
            let (route, slots) = if $batch {
                ((control & 511) * 2 + 1, (control >> 9) as u32)
            } else {
                (control, _grid_dim_y())
            };
            apply::<$k, $m, $bits, $stream, $pair, $vectors, $walsh, $layout, $limit>(
                x, low, book, labels, y, route, slots,
            )
        }
    };
}

// Signed verifier blocks use 16-byte-aligned tables. Layout 1 or 2
// also needs at least four warps. All warps share one 9-word job.
entry!(
    radix84_vector_up,
    2048,
    1024,
    84,
    true,
    true,
    false,
    true,
    false,
    2
);
entry!(
    radix84_vector_down,
    512,
    2048,
    84,
    true,
    true,
    false,
    true,
    false,
    2
);

// Token dispatch requires 16-byte-aligned sign tables, eight warps,
// direct int64 routes, plus the same bounded records as the batch path.
entry!(
    sign128_31_fix320_token_up,
    2048,
    1024,
    31,
    false,
    false,
    false,
    false,
    false,
    1,
    320
);
entry!(
    sign128_31_fix320_token_down,
    512,
    2048,
    31,
    false,
    false,
    false,
    false,
    false,
    1,
    320
);
entry!(
    sign128_31_fix2048_token_up,
    2048,
    1024,
    31,
    false,
    false,
    false,
    false,
    false,
    1,
    2048
);
entry!(
    sign128_31_fix2048_token_down,
    512,
    2048,
    31,
    false,
    false,
    false,
    false,
    false,
    1,
    2048
);

// Both formats use the canonical 31-bit planes plus a bounded array
// of eight BF16 values per marker. Both retain the same MMA order.
entry!(
    sign128_31_fix320_up,
    2048,
    1024,
    31,
    false,
    false,
    false,
    false,
    false,
    0,
    320
);
entry!(
    sign128_31_fix320_down,
    512,
    2048,
    31,
    false,
    false,
    false,
    false,
    false,
    0,
    320
);
entry!(
    sign128_31_fix320_batch_up,
    2048,
    1024,
    31,
    true,
    false,
    false,
    false,
    false,
    0,
    320
);
entry!(
    sign128_31_fix320_batch_down,
    512,
    2048,
    31,
    true,
    false,
    false,
    false,
    false,
    0,
    320
);
entry!(
    sign128_31_fix2048_up,
    2048,
    1024,
    31,
    false,
    false,
    false,
    false,
    false,
    0,
    2048
);
entry!(
    sign128_31_fix2048_down,
    512,
    2048,
    31,
    false,
    false,
    false,
    false,
    false,
    0,
    2048
);
entry!(
    sign128_31_fix2048_batch_up,
    2048,
    1024,
    31,
    true,
    false,
    false,
    false,
    false,
    0,
    2048
);
entry!(
    sign128_31_fix2048_batch_down,
    512,
    2048,
    31,
    true,
    false,
    false,
    false,
    false,
    0,
    2048
);

// Layout 3 stores a scale per 128 output rows. Launch only with 4
// or 8 warps, so the entire block can share the same scaled table.
entry!(
    stripe84_up,
    2048,
    1024,
    84,
    false,
    false,
    false,
    false,
    false,
    3
);
entry!(
    stripe84_down,
    512,
    2048,
    84,
    false,
    false,
    false,
    false,
    false,
    3
);
entry!(
    stripe84_batch_up,
    2048,
    1024,
    84,
    true,
    false,
    false,
    false,
    false,
    3
);
entry!(
    stripe84_batch_down,
    512,
    2048,
    84,
    true,
    false,
    false,
    false,
    false,
    3
);
entry!(
    stripe84_token_up,
    2048,
    1024,
    84,
    false,
    true,
    false,
    false,
    false,
    3
);
entry!(
    stripe84_token_down,
    512,
    2048,
    84,
    false,
    true,
    false,
    false,
    false,
    3
);
entry!(
    stripe84_vector_up,
    2048,
    1024,
    84,
    true,
    true,
    false,
    true,
    false,
    3
);
entry!(
    stripe84_vector_down,
    512,
    2048,
    84,
    true,
    true,
    false,
    true,
    false,
    3
);

// Layout 4 splits each eight-value group into two fixed banks of
// four. Every tag returned by unpack84 is in [0,84), including the
// unused encodings of a partial packet. Use 4 or 8 warps per CTA.
entry!(dual84_up, 2048, 1024, 84, false, false, false, false, false, 4);
entry!(
    dual84_down,
    512,
    2048,
    84,
    false,
    false,
    false,
    false,
    false,
    4
);
entry!(
    dual84_batch_up,
    2048,
    1024,
    84,
    true,
    false,
    false,
    false,
    false,
    4
);
entry!(
    dual84_batch_down,
    512,
    2048,
    84,
    true,
    false,
    false,
    false,
    false,
    4
);
entry!(
    dual84_token_up,
    2048,
    1024,
    84,
    false,
    true,
    false,
    false,
    false,
    4
);
entry!(
    dual84_token_down,
    512,
    2048,
    84,
    false,
    true,
    false,
    false,
    false,
    4
);
entry!(
    dual84_vector_up,
    2048,
    1024,
    84,
    true,
    true,
    false,
    true,
    false,
    4
);
entry!(
    dual84_vector_down,
    512,
    2048,
    84,
    true,
    true,
    false,
    true,
    false,
    4
);

// Layout 5 retains the same 42 pairs and 128-row scales. Its packet
// traversal follows K, without changing MMA order or stripe alignment.
entry!(quint84_up, 2048, 1024, 84, false, false, false, false, false, 5);
entry!(
    quint84_down,
    512,
    2048,
    84,
    false,
    false,
    false,
    false,
    false,
    5
);
entry!(
    quint84_batch_up,
    2048,
    1024,
    84,
    true,
    false,
    false,
    false,
    false,
    5
);
entry!(
    quint84_batch_down,
    512,
    2048,
    84,
    true,
    false,
    false,
    false,
    false,
    5
);
entry!(
    quint84_token_up,
    2048,
    1024,
    84,
    false,
    true,
    false,
    false,
    false,
    5
);
entry!(
    quint84_token_down,
    512,
    2048,
    84,
    false,
    true,
    false,
    false,
    false,
    5
);
entry!(
    quint84_vector_up,
    2048,
    1024,
    84,
    true,
    true,
    false,
    true,
    false,
    5
);
entry!(
    quint84_vector_down,
    512,
    2048,
    84,
    true,
    true,
    false,
    true,
    false,
    5
);

// Match the layout-5 token kernels and weight buffers exactly.
// Layouts 10/11 read whole BF16 pairs with 16/8-byte sign records.
// Layouts 12/13 also retain four independent tag indices.
entry!(
    quint84_pair16_up,
    2048,
    1024,
    84,
    false,
    true,
    false,
    false,
    false,
    10
);
entry!(
    quint84_pair16_down,
    512,
    2048,
    84,
    false,
    true,
    false,
    false,
    false,
    10
);
entry!(
    quint84_pair8_up,
    2048,
    1024,
    84,
    false,
    true,
    false,
    false,
    false,
    11
);
entry!(
    quint84_pair8_down,
    512,
    2048,
    84,
    false,
    true,
    false,
    false,
    false,
    11
);
entry!(
    quint84_pair16d_up,
    2048,
    1024,
    84,
    false,
    true,
    false,
    false,
    false,
    12
);
entry!(
    quint84_pair16d_down,
    512,
    2048,
    84,
    false,
    true,
    false,
    false,
    false,
    12
);
entry!(
    quint84_pair8d_up,
    2048,
    1024,
    84,
    false,
    true,
    false,
    false,
    false,
    13
);
entry!(
    quint84_pair8d_down,
    512,
    2048,
    84,
    false,
    true,
    false,
    false,
    false,
    13
);

// Layout 8 keeps all digits separate. Layout 9 also specializes
// the four remaining quotients following the first extraction.
entry!(
    quint84_digits_up,
    2048,
    1024,
    84,
    false,
    true,
    false,
    false,
    false,
    8
);
entry!(
    quint84_digits_down,
    512,
    2048,
    84,
    false,
    true,
    false,
    false,
    false,
    8
);
entry!(
    quint84_mul_up,
    2048,
    1024,
    84,
    false,
    true,
    false,
    false,
    false,
    9
);
entry!(
    quint84_mul_down,
    512,
    2048,
    84,
    false,
    true,
    false,
    false,
    false,
    9
);

// Two matched single-token paths. Layouts 6 and 7 read exactly the
// packet streams of layouts 5 and 4, respectively. They share levels
// across the CTA but compute the 16 sign masks in warp registers.
entry!(
    quint84_warp_up,
    2048,
    1024,
    84,
    false,
    true,
    false,
    false,
    false,
    6
);
entry!(
    quint84_warp_down,
    512,
    2048,
    84,
    false,
    true,
    false,
    false,
    false,
    6
);
entry!(
    dual84_warp_up,
    2048,
    1024,
    84,
    false,
    true,
    false,
    false,
    false,
    7
);
entry!(
    dual84_warp_down,
    512,
    2048,
    84,
    false,
    true,
    false,
    false,
    false,
    7
);

// 84 selects the bounded five-digit tag layout (not a bit count).
// Integer expand precedes the same eight BF16 products as sign128_23.
// Only the token path reads an aligned table with at least four warps.
entry!(
    radix84_token_up,
    2048,
    1024,
    84,
    false,
    true,
    false,
    false,
    false,
    1
);
entry!(
    radix84_token_down,
    512,
    2048,
    84,
    false,
    true,
    false,
    false,
    false,
    2
);
entry!(radix84_up, 2048, 1024, 84, false, false, false, false, false);
entry!(
    radix84_down,
    512,
    2048,
    84,
    false,
    false,
    false,
    false,
    false
);
entry!(
    radix84_batch_up,
    2048,
    1024,
    84,
    true,
    false,
    false,
    false,
    false
);
entry!(
    radix84_batch_down,
    512,
    2048,
    84,
    true,
    false,
    false,
    false,
    false
);

// One prompt row, eight int64 routes, aligned book, 4..16 warps.
// These direct reads have no batch descriptor or vector input.
// Layout 2 packs four levels and both masks, layout 1 splits the
// level and sign planes, layout 0 keeps canonical shared memory.
entry!(
    sign128_23_token_up,
    2048,
    1024,
    23,
    false,
    true,
    false,
    false,
    false,
    1
);
entry!(
    sign128_23_token_down,
    512,
    2048,
    23,
    false,
    true,
    false,
    false,
    false,
    2
);
entry!(
    sign128_31_token_up,
    2048,
    1024,
    31,
    false,
    true,
    false,
    false,
    false,
    0
);
entry!(
    sign128_31_token_down,
    512,
    2048,
    31,
    false,
    true,
    false,
    false,
    false,
    1
);

// Seven-bit selectors. Width is in bits per group of eight. Both
// projections have a 2048-byte lookup table and a separate tag plane
// unless the padded carrier is selected. See sign_words for bounds.
entry!(
    sign128_23_up,
    2048,
    1024,
    23,
    false,
    false,
    false,
    false,
    false
);
entry!(
    sign128_23_down,
    512,
    2048,
    23,
    false,
    false,
    false,
    false,
    false
);
entry!(
    sign128_23_batch_up,
    2048,
    1024,
    23,
    true,
    false,
    false,
    false,
    false
);
entry!(
    sign128_23_batch_down,
    512,
    2048,
    23,
    true,
    false,
    false,
    false,
    false
);
entry!(
    sign128_23_stream_up,
    2048,
    1024,
    23,
    false,
    true,
    false,
    false,
    false
);
entry!(
    sign128_23_stream_down,
    512,
    2048,
    23,
    false,
    true,
    false,
    false,
    false
);
entry!(
    sign128_23_vector_up,
    2048,
    1024,
    23,
    true,
    true,
    false,
    true,
    false,
    2
);
entry!(
    sign128_23_vector_down,
    512,
    2048,
    23,
    true,
    true,
    false,
    true,
    false,
    2
);
entry!(
    sign128_31_up,
    2048,
    1024,
    31,
    false,
    false,
    false,
    false,
    false
);
entry!(
    sign128_31_down,
    512,
    2048,
    31,
    false,
    false,
    false,
    false,
    false
);
entry!(
    sign128_31_batch_up,
    2048,
    1024,
    31,
    true,
    false,
    false,
    false,
    false
);
entry!(
    sign128_31_batch_down,
    512,
    2048,
    31,
    true,
    false,
    false,
    false,
    false
);
entry!(
    sign128_31_stream_up,
    2048,
    1024,
    31,
    false,
    true,
    false,
    false,
    false
);
entry!(
    sign128_31_stream_down,
    512,
    2048,
    31,
    false,
    true,
    false,
    false,
    false
);
entry!(
    sign128_31_vector_up,
    2048,
    1024,
    31,
    true,
    true,
    false,
    true,
    false,
    1
);
entry!(
    sign128_31_vector_down,
    512,
    2048,
    31,
    true,
    true,
    false,
    true,
    false,
    1
);
entry!(
    sign128_32_up,
    2048,
    1024,
    32,
    false,
    false,
    false,
    false,
    false
);
entry!(
    sign128_32_down,
    512,
    2048,
    32,
    false,
    false,
    false,
    false,
    false
);
entry!(
    sign128_32_batch_up,
    2048,
    1024,
    32,
    true,
    false,
    false,
    false,
    false
);
entry!(
    sign128_32_batch_down,
    512,
    2048,
    32,
    true,
    false,
    false,
    false,
    false
);

// Tenths of a bit per weight for the adaptive tables. These three
// formats use 16 signed table rows, no route remapping, and a cap of 256.
entry!(lane25_up, 2048, 1024, 25);
entry!(lane25_down, 512, 2048, 25);
entry!(lane35_up, 2048, 1024, 35);
entry!(lane35_down, 512, 2048, 35);
entry!(lane40_up, 2048, 1024, 40);
entry!(lane40_down, 512, 2048, 40);
// STREAM has the ordinary 2*E control word and one int64 expert per
// launch row. No external job descriptors, no padded representation.
entry!(lane25_stream_up, 2048, 1024, 25, false, true);
entry!(lane25_stream_down, 512, 2048, 25, false, true);
entry!(lane35_stream_up, 2048, 1024, 35, false, true);
entry!(lane35_stream_down, 512, 2048, 35, false, true);
// BATCH takes the exclusive jobs produced by lane_jobs. The low nine
// bits store E and the remaining bits store the original route count.
// Each job can consume 1..8 positions of a single expert without moving
// the actual activations or changing the MMA sequence for any route.
entry!(lane25_vector_up, 2048, 1024, 25, true, true, false, true);
entry!(lane25_vector_down, 512, 2048, 25, true, true, false, true);
entry!(lane35_vector_up, 2048, 1024, 35, true, true, false, true);
entry!(lane35_vector_down, 512, 2048, 35, true, true, false, true);
entry!(lane25_batch_up, 2048, 1024, 25, true);
entry!(lane25_batch_down, 512, 2048, 25, true);
entry!(lane35_batch_up, 2048, 1024, 35, true);
entry!(lane35_batch_down, 512, 2048, 35, true);
entry!(lane40_batch_up, 2048, 1024, 40, true);
entry!(lane40_batch_down, 512, 2048, 40, true);

// These symbols accept a different dictionary ABI. The underlying
// packed word format and the MMA reduction sequence are unchanged.
entry!(walsh25_up, 2048, 1024, 25, false, false, false, false, true);
entry!(
    walsh25_down,
    512,
    2048,
    25,
    false,
    false,
    false,
    false,
    true
);
entry!(walsh35_up, 2048, 1024, 35, false, false, false, false, true);
entry!(
    walsh35_down,
    512,
    2048,
    35,
    false,
    false,
    false,
    false,
    true
);
entry!(walsh40_up, 2048, 1024, 40, false, false, false, false, true);
entry!(
    walsh40_down,
    512,
    2048,
    40,
    false,
    false,
    false,
    false,
    true
);
entry!(
    walsh25_stream_up,
    2048,
    1024,
    25,
    false,
    true,
    false,
    false,
    true
);
entry!(
    walsh25_stream_down,
    512,
    2048,
    25,
    false,
    true,
    false,
    false,
    true
);
entry!(
    walsh35_stream_up,
    2048,
    1024,
    35,
    false,
    true,
    false,
    false,
    true
);
entry!(
    walsh35_stream_down,
    512,
    2048,
    35,
    false,
    true,
    false,
    false,
    true
);
entry!(
    walsh25_vector_up,
    2048,
    1024,
    25,
    true,
    true,
    false,
    true,
    true
);
entry!(
    walsh25_vector_down,
    512,
    2048,
    25,
    true,
    true,
    false,
    true,
    true
);
entry!(
    walsh35_vector_up,
    2048,
    1024,
    35,
    true,
    true,
    false,
    true,
    true
);
entry!(
    walsh35_vector_down,
    512,
    2048,
    35,
    true,
    true,
    false,
    true,
    true
);
entry!(
    walsh25_batch_up,
    2048,
    1024,
    25,
    true,
    false,
    false,
    false,
    true
);
entry!(
    walsh25_batch_down,
    512,
    2048,
    25,
    true,
    false,
    false,
    false,
    true
);
entry!(
    walsh35_batch_up,
    2048,
    1024,
    35,
    true,
    false,
    false,
    false,
    true
);
entry!(
    walsh35_batch_down,
    512,
    2048,
    35,
    true,
    false,
    false,
    false,
    true
);
entry!(
    walsh40_batch_up,
    2048,
    1024,
    40,
    true,
    false,
    false,
    false,
    true
);
entry!(
    walsh40_batch_down,
    512,
    2048,
    40,
    true,
    false,
    false,
    false,
    true
);
// Adjacent BF16 pairs. Direct compact reads use streaming loads.
entry!(pair25_up, 2048, 1024, 25, false, true, true);
entry!(pair25_down, 512, 2048, 25, false, true, true);
entry!(pair25_batch_up, 2048, 1024, 25, true, false, true);
entry!(pair25_batch_down, 512, 2048, 25, true, false, true);
entry!(pair35_up, 2048, 1024, 35, false, true, true);
entry!(pair35_down, 512, 2048, 35, false, true, true);
entry!(pair35_batch_up, 2048, 1024, 35, true, false, true);
entry!(pair35_batch_down, 512, 2048, 35, true, false, true);
entry!(pair40_up, 2048, 1024, 40, false, false, true);
entry!(pair40_down, 512, 2048, 40, false, false, true);
entry!(pair40_batch_up, 2048, 1024, 40, true, false, true);
entry!(pair40_batch_down, 512, 2048, 40, true, false, true);
entry!(p4_up, 2048, 1024, 4);
entry!(p4_down, 512, 2048, 4);
entry!(prefix2_up, 2048, 1024, 2);
entry!(prefix2_down, 512, 2048, 2);
entry!(prefix3_up, 2048, 1024, 3);
entry!(prefix3_down, 512, 2048, 3);

#[no_mangle]
pub unsafe extern "ptx-kernel" fn p4_restore(weights: *const u32, book: *const u32, dst: *mut u32) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t & 31;
    let row = t / 32 * 16 + lane / 4;
    let panels = _grid_dim_y();
    let tile = _block_idx_y();
    let shared = load_book(book);
    let raw = vector(weights, (t / 32 * panels + tile) * 128 + lane * 4);
    for word in 0..4 {
        let z = values(raw[word as usize], lane & 28, shared);
        let start = ((row + 8 * (word % 2)) * panels + tile) * 32 + word / 2 * 16 + lane % 4;
        for i in 0..4 {
            *dst.add((start + i * 4) as usize) = z[i as usize];
        }
    }
}

// For one scale, take the nearest signed level in each parity class.
// If the cheaper choices violate a check bit, change only the symbol with
// the least extra cost. Changing any further pair cannot reduce this sum.
// Use the first tied symbol, accumulate in slot order and let the lowest
// scale index win ties. Both the scores and the cost increments are FP32.
#[inline(always)]
fn packed_code(i: u32, c: u32) -> u32 {
    ((c & 7) << (4 * i)) | ((c & 8) << (4 * (i / 2 + (i % 2) * 4)))
}

#[inline(always)]
unsafe fn neighbor(x: f32, l: [f32; 8]) -> (u32, u32, f32, f32) {
    // Compare against round-to-nearest even/odd magnitude subsets, taking the
    // opposite sign at the lowest magnitude as an additional odd option.
    let ax = x.abs();
    let sign = if x < 0. { 8 } else { 0 };
    let (even, a) = if ax * 2. <= l[2] + l[4] {
        if ax * 2. <= l[0] + l[2] {
            (0, l[0])
        } else {
            (2, l[2])
        }
    } else if ax * 2. <= l[4] + l[6] {
        (4, l[4])
    } else {
        (6, l[6])
    };
    let (odd, b) = if ax * 2. < l[1] - l[0] {
        (8, -l[0])
    } else if ax * 2. <= l[3] + l[5] {
        if ax * 2. <= l[1] + l[3] {
            (1, l[1])
        } else {
            (3, l[3])
        }
    } else if ax * 2. <= l[5] + l[7] {
        (5, l[5])
    } else {
        (7, l[7])
    };
    let start = ax - a;
    let other = ax - b;
    let de = start * start;
    let do_ = other * other;
    if de <= do_ {
        (even ^ sign, odd ^ sign, de, do_ - de)
    } else {
        (odd ^ sign, even ^ sign, do_, de - do_)
    }
}

#[inline(always)]
unsafe fn encode_word(w: [u32; 4], l: [f32; 8], check: u32) -> (u32, f32) {
    let mut sum = 0.;
    let mut best = f32::INFINITY;
    let mut fix = 0;
    let mut bits = 0;
    macro_rules! add {
        ($i:literal) => {{
            let raw = w[$i / 2];
            let val = f32::from_bits(if $i % 2 == 0 {
                raw << 16
            } else {
                raw & 0xffff0000
            });
            let (code, alt, err, diff) = neighbor(val, l);
            sum += err;
            bits |= packed_code($i, code);
            if diff < best {
                fix = packed_code($i, alt ^ code);
                best = diff;
            }
        }};
    }
    add!(0);
    add!(1);
    add!(2);
    add!(3);
    add!(4);
    add!(5);
    add!(6);
    add!(7);
    if (bits & 0x99999999).count_ones() & 1 != check {
        bits ^= fix;
        sum += best;
    }
    (bits, sum)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn p4_encode(
    weights: *const u32,
    positive: *const f32,
    packed: *mut u32,
    k: u64,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let n = t / 16;
    let sid = t % 16;
    let k = k as u32;
    let row = n / (k / 32);
    let col = n % (k / 32);
    let mut l = [0.; 8];
    for i in 0..8 {
        l[i] = ld(positive, sid * 8 + i as u32);
    }
    let mut group = [0; 4];
    let mut cost = 0.;
    for j in 0..4 {
        let input = [
            ld(weights, n * 16 + j),
            ld(weights, n * 16 + j + 4),
            ld(weights, n * 16 + j + 8),
            ld(weights, n * 16 + j + 12),
        ];
        let (word, err) = encode_word(input, l, (sid >> j) & 1);
        group[j as usize] = word;
        cost += err;
    }
    let mut best = sid;
    for d in [8, 4, 2, 1] {
        let i = (_thread_idx_x() & 31) ^ d;
        let other = f32::from_bits(lane_read(cost.to_bits(), i));
        let other_id = lane_read(best, i);
        if other < cost || (other == cost && other_id < best) {
            cost = other;
            best = other_id;
        }
    }
    if sid == best {
        let at = ((row / 16 * (k / 64) + col / 2) * 32 + (row % 8) * 4) * 4
            + (col % 2) * 2
            + (row % 16) / 8;
        for j in 0..4 {
            *packed.add((at + j * 4) as usize) = group[j as usize];
        }
    }
}

// SAFETY: launch ceil(16641*16/128) blocks of 128 threads with 16*8
// FP32 levels and 16641*16*2 writable u32s. Buffers must be disjoint.
// 16641 absolute BF16 bit patterns in [0, 8]. Use the same FP32
// neighbor comparisons and exact code tie order as the scalar encoder.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn p4_dictionary(levels: *const f32, book: *mut u32) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    if t >= 16641 * 16 {
        return;
    }
    let x = f32::from_bits((t / 16) << 16);
    let mut l = [0.; 8];
    for i in 0..8 {
        l[i] = ld(levels, (t % 16) * 8 + i as u32);
    }
    let (c, b, _, _) = neighbor(x, l);
    let ptr = book.add((2 * t) as usize);
    *ptr = l[(c & 7) as usize].to_bits() | (c >> 3) << 31 | c;
    *ptr.add(1) = l[(b & 7) as usize].to_bits() | (b >> 3) << 31 | (b ^ c);
}
#[inline(always)]
unsafe fn table_word(p: *const u32, book: *const u32, n: u32, sid: u32, j: u32) -> (u32, f32) {
    let mut sum = 0.;
    let mut best = f32::INFINITY;
    let mut fix = 0;
    let mut bits = 0;
    macro_rules! add {
        ($i:literal) => {{
            let raw = ld(p, n * 16 + j + 4 * ($i / 2));
            let h = if $i % 2 == 0 { raw & 65535 } else { raw >> 16 };
            let off = (h & 32767).min(0x4100) * 16 + sid;
            let sign = if f32::from_bits(h << 16) < 0. { 8 } else { 0 };
            let (code, delta, err, diff) = {
                let pair = ld(book.cast::<u64>(), off);
                let a = pair as u32;
                let b = (pair >> 32) as u32;
                let x = f32::from_bits((h & 32767) << 16);
                let x1 = x - f32::from_bits(a & 0xffff0000);
                let x2 = x - f32::from_bits(b & 0xffff0000);
                let e = x1 * x1;
                (a & 15, b & 15, e, x2 * x2 - e)
            };
            bits |= packed_code($i, code ^ sign);
            sum += err;
            if diff < best {
                fix = packed_code($i, delta);
                best = diff;
            }
        }};
    }
    add!(0);
    add!(1);
    add!(2);
    add!(3);
    add!(4);
    add!(5);
    add!(6);
    add!(7);
    if ((bits & 0x99999999).count_ones() ^ (sid >> j)) & 1 != 0 {
        bits ^= fix;
        sum += best;
    }
    (bits, sum)
}

// SAFETY: 64 threads, E*M*K/64 blocks, target shape checked in Python.
// The lookup only lives during conversion. Inputs and outputs are disjoint.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn p4_lookup(
    p: *const u32,
    book: *const u32,
    out: *mut u32,
    k: u64,
) {
    let k = k as u32;
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let n = t / 32;
    let sid = t % 16;
    let row = n / (k / 32);
    let col = n % (k / 32);
    // One warp per block of 32. Each half computes two of four
    // words. Exchange costs, preserving word order for the FP32 sum.
    let j = (t >> 4) & 1;
    let (a, x) = table_word(p, book, n, sid, j);
    let (c, z) = table_word(p, book, n, sid, j + 2);
    let mut cost = f32::from_bits(lane_read(x.to_bits(), sid))
        + f32::from_bits(lane_read(x.to_bits(), sid + 16))
        + f32::from_bits(lane_read(z.to_bits(), sid))
        + f32::from_bits(lane_read(z.to_bits(), sid + 16));
    let mut best = sid;
    for d in [8, 4, 2, 1] {
        let i = (_thread_idx_x() & 31) ^ d;
        let other = f32::from_bits(lane_read(cost.to_bits(), i));
        let v = lane_read(best, i);
        if other < cost || (other == cost && v < best) {
            best = v;
            cost = other;
        }
    }
    if sid == best {
        let at = ((row / 16 * (k / 64) + col / 2) * 32 + (row % 8) * 4) * 4
            + (col % 2) * 2
            + (row % 16) / 8;
        *out.add((at + j * 4) as usize) = a;
        *out.add((at + 8 + j * 4) as usize) = c;
    }
}

// Fixed relative weights of the three squared errors (mode joint in
// progressive.rs). The signed candidate is positive at code 0..7.
// SAFETY: launch ceil(16641*16/128) 128-thread blocks. Positive FP32
// levels have 32+64+128 elements. lut has 16641*16 records of 3 u32.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn prefix_dictionary(levels: *const f32, lut: *mut u32) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    if t >= 16641 * 16 {
        return;
    }
    let x = f32::from_bits((t / 16) << 16);
    let sid = t % 16;
    let mut losses = [f32::INFINITY; 2];
    let mut codes = [0u32; 2];
    for q in 0..16u32 {
        let side = ((q ^ (q >> 3)) & 1) as usize;
        let sign_x = if q & 8 == 0 { x } else { -x };
        let a = sign_x - ld(levels, 2 * sid + (q & 1));
        let b = sign_x - ld(levels, 32 + 4 * sid + (q & 3));
        let c = sign_x - ld(levels, 96 + 8 * sid + (q & 7));
        let cost = a * a + (b * b) * 4. + (c * c) * 16.;
        if cost < losses[side] {
            losses[side] = cost;
            codes[side] = q;
        }
    }
    let chosen = usize::from(losses[1] < losses[0]);
    let data = codes[chosen] | ((codes[0] ^ codes[1]) << 4);
    let p = lut.add((3 * t) as usize);
    *p = data;
    *p.add(1) = losses[chosen].to_bits();
    *p.add(2) = (losses[chosen ^ 1] - losses[chosen]).to_bits();
}

#[inline(always)]
unsafe fn prefix_word(x: *const u16, lut: *const u32, group: u32, sid: u32, j: u32) -> (u32, f32) {
    let mut sum = 0.;
    let mut delta = f32::INFINITY;
    let mut fix = 0;
    let mut bits = 0;
    for i in 0..8u32 {
        let v = ld(x, group * 32 + 2 * j + (i / 2) * 8 + i % 2) as u32;
        let p = 3 * ((v & 32767).min(0x4100) * 16 + sid);
        let word = ld(lut, p);
        let sign = if v > 32768 { 8 } else { 0 };
        bits |= ((word & 15) ^ sign) << (4 * i);
        sum += f32::from_bits(ld(lut, p + 1));
        let other = f32::from_bits(ld(lut, p + 2));
        if other < delta {
            delta = other;
            fix = (word >> 4) << (4 * i);
        }
    }
    if ((bits & 0x99999999).count_ones() ^ (sid >> j)) & 1 != 0 {
        bits ^= fix;
        sum += delta;
    }
    (bits, sum)
}

#[inline(always)]
unsafe fn ballot(v: u32) -> u32 {
    let result: u32;
    asm!("{{.reg .pred ok; setp.ne.u32 ok,{x},0; vote.sync.ballot.b32 {p},ok,0xffffffff;}}",
        p=out(reg32)result,x=in(reg32)v,options(nomem,nostack));
    result
}

// SAFETY: one complete warp for every 32 finite BF16s in [-8,8].
// The LUT is private, aligned and disjoint from the 16-byte output
// blocks. Source dimensions and group count are checked in Python.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn prefix_encode(x: *const u16, lut: *const u32, out: *mut u32) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let g = t / 32;
    let lane = t & 31;
    let sid = lane & 15;
    let j = lane >> 4;
    let (a, u) = prefix_word(x, lut, g, sid, j);
    let (b, v) = prefix_word(x, lut, g, sid, j + 2);
    let mut sum = f32::from_bits(lane_read(u.to_bits(), sid))
        + f32::from_bits(lane_read(u.to_bits(), sid + 16))
        + f32::from_bits(lane_read(v.to_bits(), sid))
        + f32::from_bits(lane_read(v.to_bits(), sid + 16));
    let mut best = sid;
    for d in [8, 4, 2, 1] {
        let other = f32::from_bits(lane_read(sum.to_bits(), lane ^ d));
        let s = lane_read(best, lane ^ d);
        if other < sum || (other == sum && s < best) {
            sum = other;
            best = s;
        }
    }
    // Reassign one code per lane before packing. Two ballots interleave
    // base magnitude and sign. Each extra plane is one more ballot.
    let owner = best + ((lane >> 1) & 1) * 16;
    let first = lane_read(a, owner);
    let second = lane_read(b, owner);
    let word = if lane & 4 == 0 { first } else { second };
    let code = (word >> (4 * (2 * (lane / 8) + (lane & 1)))) & 15;
    let mask = if lane & 1 == 0 { 1 } else { 8 };
    let p = ballot(lane_read(code, lane / 2) & mask);
    let q = ballot(lane_read(code, lane / 2 + 16) & mask);
    let r = ballot(code & 2);
    let s = ballot(code & 4);
    if lane == 0 {
        let dst = out.add((4 * g) as usize);
        *dst = p;
        *dst.add(1) = q;
        *dst.add(2) = r;
        *dst.add(3) = s;
    }
}

// Convert 32-weight prefix blocks into the interleaving for the MMA.
// SAFETY: 128 threads per CTA, exactly E*M*K/(32*128) CTAs. The
// source has stored words for each group of 32. The destination
// has BITS words per group. 2 <= BITS <= stored <= 4. Only bit 0
// of control selects K (0 means 512, 1 means 2048), the rest hold
// stored. Both pointers are u32 aligned and disjoint.
#[inline(always)]
unsafe fn rearrange<const BITS: u32>(src: *const u32, dst: *mut u32, control: u64) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t & 31;
    let tile = t >> 5;
    let stored = (control >> 1) as u32;
    let columns = if control & 1 != 0 { 64u32 } else { 16u32 };
    let pairs = columns >> 1;
    let start = (tile / pairs * 16 + lane / 4) * columns + (tile % pairs) * 2;
    let mut words = [0u32; 4];
    let mut extra = 0;
    each4!(4, j, {
        let at = (start + ((j % 2) as u32) * 8 * columns + (j / 2) as u32) * stored;
        let a = ld(src, at);
        let b = ld(src, at + 1);
        let c = if BITS >= 3 { ld(src, at + 2) } else { 0 };
        let d = if BITS == 4 { ld(src, at + 3) } else { 0 };
        let mut word = 0;
        for i in 0..8u32 {
            let col = 2 * (lane % 4) + 8 * (i / 2) + i % 2;
            let coarse = ((if i < 4 { a } else { b }) >> (2 * (col % 16))) & 3;
            let middle = (c >> col) & 1;
            if BITS == 4 {
                let high = (d >> col) & 1;
                let rank = (coarse & 1) | (middle << 1) | (high << 2);
                word |= rank << (4 * i);
                word |= (coarse >> 1) << (3 + 4 * (i / 2 + 4 * (i % 2)));
            } else {
                let shift = 4 * ((i & 4) | ((i & 1) << 1) | ((i & 2) >> 1));
                word |= coarse << shift;
                extra |= middle << (shift + j as u32);
            }
        }
        words[j] = word;
    });
    if BITS == 4 {
        for j in 0..4 {
            *dst.add((4 * t + j) as usize) = words[j as usize];
        }
    } else {
        *dst.add((2 * t) as usize) = words[0] | (words[1] << 2);
        *dst.add((2 * t + 1) as usize) = words[2] | (words[3] << 2);
        if BITS == 3 {
            *dst.add((2 * _grid_dim_x() * _block_dim_x() + t) as usize) = extra;
        }
    }
}
macro_rules! tile {
    ($entry:ident,$bits:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $entry(src: *const u32, dst: *mut u32, control: u64) {
            rearrange::<$bits>(src, dst, control);
        }
    };
}
tile!(prefix_tile2, 2);
tile!(prefix_tile3, 3);
tile!(prefix_tile4, 4);
