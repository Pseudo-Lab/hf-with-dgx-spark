//! Eight signed scalar selectors and a seven-bit table index per lane.
//! The 128 rows use either all even-parity patterns or Walsh signs. All
//! signs are applied to BF16 bits, preserving both signs of zero.
//! Widths are in bits per eight values. Keep the same BF16 MMA operands
//! and reduction order as the independent four-bit-per-weight carrier.
use super::{each4, lane_words::add, ld, lut, vector, words};
use core::arch::{asm, nvptx::*};

// SAFETY: 128x8 BF16 grid of finite levels (repeat four twice at two
// bits), 65536x128 u64 results. Exactly 65536 blocks of 128 threads.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn sign_dictionary(levels: *const u16, entries: *mut u64) {
    let index = _block_idx_x();
    let t = _thread_idx_x();
    let x = f32::from_bits(index << 16);
    let mut best = f32::INFINITY;
    let mut symbol = 0u64;
    for j in 0..8 {
        let level = f32::from_bits((ld(levels, t * 8 + j) as u32) << 16);
        let dx = add(x, -level);
        let e = dx * dx;
        if e < best {
            best = e;
            symbol = j as u64;
        }
    }
    *entries.add((index * 128 + t) as usize) = ((best.to_bits() as u64) << 32) | symbol;
}

#[inline(always)]
unsafe fn minimum(x: u32) -> u32 {
    let v;
    asm!("redux.sync.min.u32 {v},{x},0xffffffff;",v=out(reg32)v,x=in(reg32)x,options(nomem,nostack));
    v
}

// SAFETY: 128 threads per block, N/32 blocks for N BF16 weights
// in [-8,8]. Disjoint 65536x128 u64 dictionary and N/8 u32 outputs.
// Assign all 128 rows in one warp per group. Never reorder the eight
// FP32 error terms. Smaller indices win ties at both levels.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn sign_assign(x: *const u16, entries: *const u64, dst: *mut u32) {
    assign::<false>(x, entries, dst)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn sign_walsh_assign(
    x: *const u16,
    entries: *const u64,
    dst: *mut u32,
) {
    assign::<true>(x, entries, dst)
}

#[inline(always)]
unsafe fn assign<const WALSH: bool>(x: *const u16, entries: *const u64, dst: *mut u32) {
    let t = _thread_idx_x();
    let lane = t % 32;
    let group = _block_idx_x() * 4 + t / 32;
    let start = group / 4 * 32 + group % 4 * 2;
    let mut score = f32::INFINITY;
    let mut winner = 0;
    let mut word = 0;
    for p in 0..4 {
        let id = p * 32 + lane;
        let mut error = 0f32;
        let mut encoded = 0;
        for j in 0..8u32 {
            let flip = if WALSH {
                ((id >> 1) & j).count_ones() & 1
            } else if j == 0 {
                0
            } else if j < 7 {
                (id >> j) & 1
            } else {
                (id >> 1).count_ones() & 1
            };
            let raw = ld(x, start + (j / 2) * 8 + j % 2);
            let e = ld(entries, raw as u32 * 128 + (id ^ flip));
            error = add(error, f32::from_bits((e >> 32) as u32));
            encoded |= (e as u32 & 7) << (4 * j);
        }
        if error < score {
            score = error;
            winner = id;
            word = encoded;
        }
    }
    // Finite sums of squares are non-negative, so raw unsigned order
    // agrees with numeric order. The last high nibble bit is always zero.
    let best = minimum(score.to_bits());
    let selected = minimum(if score.to_bits() == best { winner } else { 128 });
    if selected == winner {
        for i in 0..7 {
            word |= ((winner >> i) & 1) << (4 * i + 3);
        }
        *dst.add(group as usize) = word;
    }
}

#[inline(always)]
fn tag(word: u32) -> u32 {
    let mut id = 0;
    for i in 0..7 {
        id |= (word >> (3 + 3 * i)) & (1 << i);
    }
    id
}

// SAFETY: 128 threads, P/128 blocks for P=N/32. Source is N/8 u32
// canonical words, output is P*4, P*23/8 or P*31/8 u32 words. As in
// lane_pack, control bit zero selects K=2048 or 512. The other bits
// contain 4 for padded output or the 2/3-bit symbol width.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn sign_pack(src: *const u32, dst: *mut u32, control: u64) {
    let t = _block_idx_x() * 128 + _thread_idx_x();
    let p = _grid_dim_x() * 128;
    let lane = t % 32;
    let cols = if control & 1 == 0 { 16u32 } else { 64u32 };
    let bits = (control >> 1) as u32;
    let tile = t / 32;
    let start = (tile / (cols / 2) * 16 + lane / 4) * cols + tile % (cols / 2) * 2;
    let mut low = [0u32; 2];
    let mut high = 0;
    let mut tags = 0;
    each4!(4, j, {
        let row = start + (j % 2) as u32 * 8 * cols + (j / 2) as u32;
        let w = ld(src, row * 4 + lane % 4);
        if bits == 4 {
            *dst.add((4 * t + j as u32) as usize) = w;
        }
        low[j / 2] |= (w & 0x33333333) << (2 * (j % 2));
        high |= ((w >> 2) & 0x11111111) << j;
        tags |= tag(w) << (7 * j);
    });
    if bits == 4 {
        return;
    }
    *dst.add((2 * t) as usize) = low[0];
    *dst.add((2 * t + 1) as usize) = low[1];
    if bits == 3 {
        *dst.add((2 * p + t) as usize) = high;
    }
    // Eight lanes contribute 224 bits to seven adjacent words.
    let next: u32;
    asm!("shfl.sync.down.b32 {y},{x},1,31,0xffffffff;",y=out(reg32)next,x=in(reg32)tags,options(nomem,nostack));
    let j = t % 8;
    if j < 7 {
        let z = (tags >> (4 * j)) | (next << (28 - 4 * j));
        *dst.add((bits * p + t / 8 * 7 + j) as usize) = z;
    }
}

// Compute a canonical word address for one of four groups on a K64
// panel. P=N/32 lanes in the entire projection, including all experts.
#[inline(always)]
fn original(t: u32, cols: u32, j: u32) -> u32 {
    let tile = t / 32;
    let lane = t % 32;
    let row = tile / (cols / 2) * 16 + lane / 4 + (j % 2) * 8;
    (row * cols + tile % (cols / 2) * 2 + j / 2) * 4 + lane % 4
}

// SAFETY: same launch and source as sign_pack. The host verifies that
// every selector fits two bits and every tag is below 84. Allocate
// 2*P + 4*ceil(P/5) words. The last four words may cover a partial group.
// Avoid a fifth read when the source ends part way through a packet.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn radix84_pack(src: *const u32, dst: *mut u32, control: u64) {
    let t = _block_idx_x() * 128 + _thread_idx_x();
    let p = _grid_dim_x() * 128;
    let cols = if control & 1 == 0 { 16 } else { 64 };
    let mut words = [0u32; 2];
    each4!(4, j, {
        let w = ld(src, original(t, cols, j as u32));
        words[j / 2] |= (w & 0x33333333) << (2 * (j % 2));
    });
    *dst.add((2 * t) as usize) = words[0];
    *dst.add((2 * t + 1) as usize) = words[1];

    // The first 4*ceil(P/5) threads each own one output u32. The
    // interleave is [packet,selector group], padded only at the very end.
    let first = t / 4 * 5;
    if first < p {
        let mut value = 0u32;
        for pos in (0..5u32).rev() {
            let lane = first + pos;
            let digit = if lane < p {
                tag(ld(src, original(lane, cols, t % 4)))
            } else {
                0
            };
            value = value * 84 + digit;
        }
        *dst.add((2 * p + t) as usize) = value;
    }
}

// SAFETY: the same launch shape, input validation and exact allocation as
// radix84_pack. Leave the selector plane in place. Each full packet spans
// five consecutive K64 panels of a single lane. Collect the remaining two
// or three panels of every warp in one tail with only one final partial packet.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn quint84_pack(src: *const u32, dst: *mut u32, control: u64) {
    if control & 1 == 0 {
        quint_pack::<16>(src, dst);
    } else {
        quint_pack::<64>(src, dst);
    }
}

#[inline(always)]
unsafe fn quint_pack<const COLS: u32>(src: *const u32, dst: *mut u32) {
    let t = _block_idx_x() * 128 + _thread_idx_x();
    let p = _grid_dim_x() * 128;
    let cols = COLS;
    let mut selectors = [0u32; 2];
    each4!(4, j, {
        let w = ld(src, original(t, cols, j as u32));
        selectors[j / 2] |= (w & 0x33333333) << (2 * (j % 2));
    });
    *dst.add((2 * t) as usize) = selectors[0];
    *dst.add((2 * t + 1) as usize) = selectors[1];

    let packet = t / 4;
    let first = packet * 5;
    if first >= p {
        return;
    }
    let width = cols / 2;
    let groups = width / 5;
    let tail = width % 5;
    let bulk = p / width * (width - tail);
    let mut word = 0u32;
    for j in (0..5).rev() {
        let index = if first < bulk {
            let g = packet / 32;
            let panel = g / groups * width + (g % groups) * 5 + j;
            panel * 32 + packet % 32
        } else {
            let z = first - bulk + j;
            (z / (tail * 32) * width + width - tail) * 32 + z % (tail * 32)
        };
        let digit = if index < p {
            tag(ld(src, original(index, cols, t % 4)))
        } else {
            0
        };
        word = word * 84 + digit;
    }
    *dst.add((2 * p + t) as usize) = word;
}

// Every extracted digit is bounded even if the packed word was damaged.
#[inline(always)]
pub(super) fn peel(packet: &mut [u32; 4]) -> u32 {
    let mut tags = 0;
    each4!(4, j, {
        let v = packet[j];
        packet[j] = v / 84;
        tags |= (v % 84) << (7 * j);
    });
    tags
}

// Return independent indices instead of assembling one word only to
// shift the same fields back out for four lookup operations.
// After the full-width first division: v <= floor((2^32-1)/84).
// m = ceil(2^32/84), 84m - 2^32 = 80. Since 80*v < 2^32, the
// excess is less than 1/84 and cannot change floor(v/84), even
// for a damaged original packet. No approximation to a digit.
#[inline(always)]
pub(super) fn digits<const SMALL: bool>(packet: &mut [u32; 4]) -> [u32; 4] {
    let mut tags = [0u32; 4];
    each4!(4, j, {
        let v = packet[j];
        let q = if SMALL {
            // Keep the product high half in a single 32-bit register.
            // A widened Rust multiply leaves several 64-bit temporaries.
            let hi: u32;
            unsafe {
                asm!("mul.hi.u32 {d}, {v}, 51130564;",d=out(reg32)hi,
                     v=in(reg32)v,options(pure,nomem,nostack));
            }
            hi
        } else {
            v / 84
        };
        packet[j] = q;
        tags[j] = v.wrapping_sub(q.wrapping_mul(84));
    });
    tags
}

// Compute floor(x / 84^s) % 84 with integer operations. For s>0, first
// remove the 2^(2s) factor and call the result y. With d=21^s,
// e=floor(log2(d)), m=ceil(2^(32+e)/d), multiplication overestimates
// y/d by less than 2^(-2s-e) < 1/d. It cannot cross the next integer.
// This also bounds the tag for every possible damaged 32-bit packet.
#[inline(always)]
fn digit(x: u32, s: u32, m: u32, e: u32) -> u32 {
    let y = x >> (2 * s);
    let q = ((y as u64 * m as u64) >> 32) as u32;
    (if s == 0 { x } else { q >> e }) % 84
}

#[inline(always)]
unsafe fn unpack_parts(low: *const u32, ptr: u32, p: u32) -> ([u32; 4], u32, u32, u32) {
    // All lanes in a five-way packet share the same aligned 16 bytes.
    let packet = ptr / 5;
    let s = ptr - packet * 5;
    let v = vector(low, 2 * p + packet * 4);
    // Spell out the selection to keep the LLVM switch table out of
    // device global memory. The shift for 21^s is 4s + floor((s+1)/4).
    let m: u32;
    asm!("{{ .reg .pred first, second, third;",
        "setp.eq.u32 first,{s},1; setp.eq.u32 second,{s},2; setp.eq.u32 third,{s},3;",
        "selp.b32 {m},0xe27328f1,0xac8880b8,third;",
        "selp.b32 {m},0x949b92de,{m},second;",
        "selp.b32 {m},0xc30c30c4,{m},first; }}",
        s=in(reg32)s, m=out(reg32)m, options(nostack, nomem, pure));
    let e = 4 * s + (s + 1) / 4;
    (v, s, m, e)
}

#[inline(always)]
pub(super) unsafe fn unpack_digits(low: *const u32, ptr: u32, p: u32) -> [u32; 4] {
    let (v, s, m, e) = unpack_parts(low, ptr, p);
    let mut tags = [0u32; 4];
    each4!(4, j, {
        tags[j] = digit(v[j], s, m, e);
    });
    tags
}

#[inline(always)]
pub(super) unsafe fn unpack84(low: *const u32, ptr: u32, p: u32) -> u32 {
    let (v, s, m, e) = unpack_parts(low, ptr, p);
    let mut tags = 0;
    each4!(4, j, {
        tags |= digit(v[j], s, m, e) << (7 * j);
    });
    tags
}

#[inline(always)]
pub(super) unsafe fn fetch<const WIDTH: u32, const STREAM: bool>(
    low: *const u32,
    ptr: u32,
    p: u32,
) -> ([u32; 4], u32) {
    if WIDTH == 84 {
        return (words::<2, STREAM>(low, ptr, 0), unpack84(low, ptr, p));
    }
    if WIDTH == 32 {
        let v = vector(low, ptr * 4);
        return (
            v,
            tag(v[0]) | (tag(v[1]) << 7) | (tag(v[2]) << 14) | (tag(v[3]) << 21),
        );
    }
    let (v, offset) = if WIDTH == 23 {
        (words::<2, STREAM>(low, ptr, 0), 2 * p)
    } else {
        (words::<3, STREAM>(low, ptr, 2 * p), 3 * p)
    };
    let i = offset + ptr * 7 / 8;
    // The final lane uses bits 4..31 of the last word. Never issue an
    // extra load one past the end of the last expert, even speculatively.
    let a = ld(low, i);
    let b = ld(low, i + (ptr % 8 != 7) as u32);
    let tags;
    asm!("shf.r.wrap.b32 {z},{a},{b},{s};",z=out(reg32)tags,a=in(reg32)a,b=in(reg32)b,s=in(reg32)ptr*28,options(nomem,nostack,pure));
    (v, tags)
}

#[inline(always)]
pub(super) unsafe fn load(book: *const u32) -> u32 {
    let base: u32;
    asm!("{{.shared .align 16 .b8 signed_rows[2048];mov.u32 {p},signed_rows;}}",p=out(reg32)base,options(nostack));
    let mut i = _thread_idx_x();
    while i < 512 {
        asm!("st.shared.u32 [{a}],{x};",a=in(reg32)base+4*i,x=in(reg32)ld(book,i),options(nostack));
        i += _block_dim_x();
    }
    asm!("bar.sync 0;", options(nostack));
    base
}

#[inline(always)]
pub(super) unsafe fn values(word: u32, tags: u32, sm: u32) -> [u32; 4] {
    let (a, b, c, d, s0, s1): (u32, u32, u32, u32, u32, u32);
    let ptr = sm + (tags & 126) * 16;
    asm!("ld.shared.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,p=in(reg32)ptr,options(readonly,nostack));
    asm!("ld.shared.v2.u32 {{{a},{b}}}, [{p}];",a=out(reg32)s0,b=out(reg32)s1,p=in(reg32)ptr+16+(tags&1)*8,options(readonly,nostack));
    let q = word & 0x77777777;
    let x = lut(a, b, q);
    let y = lut(c, d, q) ^ s0;
    let z = lut(a, b, q >> 16);
    let w = lut(c, d, q >> 16) ^ s1;
    [
        lut(x, y, 0x5140),
        lut(x, y, 0x7362),
        lut(z, w, 0x5140),
        lut(z, w, 0x7362),
    ]
}

// The 2 KiB canonical table contains 64 records, each holding four
// words of levels and two pairs of sign masks. A single-row launch
// may change the layout in shared memory only. All copies preserve
// the original BF16 bit patterns, including negative zero.
#[inline(always)]
unsafe fn put(base: u32, a: u32, b: u32, c: u32, d: u32) {
    asm!("st.shared.v4.u32 [{p}], {{{a},{b},{c},{d}}};",p=in(reg32)base,a=in(reg32)a,b=in(reg32)b,c=in(reg32)c,d=in(reg32)d,options(nostack));
}

// SAFETY: all threads of a 4- or 8-warp CTA reach this point for one
// expert. Its 64 or 128 rows have a single scale, selected by stripe.
// book starts with 128 aligned records of {four BF16 levels, eight
// sign bytes}. The following E*M/128 bytes are the low bytes of the
// BF16 scales in [0.5,2). Each projection has a multiple of four stripes.
#[inline(always)]
pub(super) unsafe fn stage_scaled(book: *const u32, stripe: u32) -> u32 {
    let base: u32;
    asm!("{{.shared .align 16 .b8 scaled_rows[2048];mov.u32 {p},scaled_rows;}}",
        p=out(reg32)base,options(nostack));
    let t = _thread_idx_x();
    if t < 128 {
        let scales = ld(book, 512 + stripe / 4);
        let byte = (scales >> (8 * (stripe % 4))) & 255;
        let factor = (0x3f00 + byte) * 0x10001;
        let [a, b, s0, s1] = vector(book, 4 * t);
        // Round the four reconstruction levels exactly once per block.
        // Leave the two sign masks intact, including for signed zero.
        let x = super::super::product(a, factor);
        let y = super::super::product(b, factor);
        put(base + 16 * t, lut(x, y, 0x6420), lut(x, y, 0x7531), s0, s1);
    }
    asm!("bar.sync 0;", options(nostack));
    base
}

// SAFETY: same CTA contract as stage_scaled. The first 42 vector
// loads read two banks of four levels from each mirror pair. A byte
// per stripe immediately follows these 672 bytes. The Walsh signs
// only depend on the low four bits of a tag, so synthesize all 16
// masks locally instead of streaming the other 1,376 bytes per CTA.
#[inline(always)]
pub(super) unsafe fn stage_dual<const REGISTERS: bool, const PAIRS: u32>(
    book: *const u32,
    stripe: u32,
) -> u32 {
    let base: u32;
    if REGISTERS {
        asm!("{{.shared .align 16 .b8 warp_rows[672];mov.u32 {p},warp_rows;}}",
            p=out(reg32)base,options(nostack));
    } else if PAIRS == 16 {
        asm!("{{.shared .align 16 .b8 pair_rows[928];mov.u32 {p},pair_rows;}}",
            p=out(reg32)base,options(nostack));
    } else {
        asm!("{{.shared .align 16 .b8 dual_rows[800];mov.u32 {p},dual_rows;}}",
            p=out(reg32)base,options(nostack));
    }
    let t = _thread_idx_x();
    if t < 42 {
        let scales = ld(book, 168 + stripe / 4);
        let factor = (0x3f00 + ((scales >> (8 * (stripe % 4))) & 255)) * 0x10001;
        let [a, b, c, d] = vector(book, 4 * t);
        let x = super::super::product(a, factor);
        let y = super::super::product(b, factor);
        let z = super::super::product(c, factor);
        let w = super::super::product(d, factor);
        if PAIRS != 0 {
            put(base + 16 * t, x, y, z, w);
        } else {
            put(
                base + 16 * t,
                lut(x, y, 0x6420),
                lut(z, w, 0x6420),
                lut(x, y, 0x7531),
                lut(z, w, 0x7531),
            );
        }
    }
    if PAIRS != 0 && t < 16 {
        let first = (t & 1) * 0x80008000 ^ ((t >> 1) & 1) * 0x80000000;
        let next = first ^ ((t >> 2) & 1) * 0x80008000;
        let flip = ((t >> 3) & 1) * 0x80008000;
        let mask = base + 672 + PAIRS * t;
        if PAIRS == 16 {
            put(mask, first, next, first ^ flip, next ^ flip);
        } else {
            let a = first | (next >> 8);
            let b = (first ^ flip) | ((next ^ flip) >> 8);
            asm!("st.shared.v2.u32 [{p}],{{{a},{b}}};",p=in(reg32)mask,a=in(reg32)a,b=in(reg32)b,options(nostack));
        }
    }
    if PAIRS == 0 && !REGISTERS && t < 8 {
        // Column i uses the parity of (i & t). The odd tag is its
        // complement. Only bit seven in each high byte changes.
        let lo = (t & 1) * 0x80008000 ^ ((t >> 1) & 1) * 0x80800000;
        let hi = lo ^ ((t >> 2) & 1) * 0x80808080;
        put(
            base + 672 + 16 * t,
            lo,
            hi,
            lo ^ 0x80808080,
            hi ^ 0x80808080,
        );
    }
    asm!("bar.sync 0;", options(nostack));
    base
}

// SAFETY: a whole CTA reaches this call. The vector paths require a
// 16-byte aligned source and at least 128 threads (four full warps).
#[inline(always)]
pub(super) unsafe fn stage<const LAYOUT: u32>(book: *const u32) -> u32 {
    if LAYOUT == 0 {
        return load(book);
    }
    let base: u32;
    asm!("{{.shared .align 16 .b8 signed_rows[2048];mov.u32 {p},signed_rows;}}",p=out(reg32)base,options(nostack));
    let t = _thread_idx_x();
    if LAYOUT == 2 {
        // With two-bit selectors PRMT only addresses bytes 0..3. Drop
        // the two redundant words and keep both signs with each tag.
        if t < 128 {
            let src = 8 * (t >> 1);
            let a = ld(book, src);
            let c = ld(book, src + 2);
            let sign = ld(book.cast::<u64>(), src / 2 + 2 + (t & 1));
            put(base + 16 * t, a, c, sign as u32, (sign >> 32) as u32);
        }
    } else if LAYOUT == 1 {
        // The two neighboring tags still share eight levels. Separate
        // 64 rows of levels from the 128 pairs of masks.
        if t < 64 {
            let [a, b, c, d] = vector(book, 8 * t);
            let [s0, s1, s2, s3] = vector(book, 8 * t + 4);
            put(base + 16 * t, a, b, c, d);
            put(base + 1024 + 16 * t, s0, s1, s2, s3);
        }
    }
    asm!("bar.sync 0;", options(nostack));
    base
}

// Store the two already-scaled BF16 pairs of each half bank in
// increasing selector order. PRMT(0x76543210, ..., q) expands the
// four selectors 0..3 into byte pairs 10,32,54,76. A second PRMT
// then fetches two whole values with no per-value conversion.
// Sign bits still belong to the destination positions, never to
// the selected level. Both shared layouts have identical semantics.
#[inline(always)]
unsafe fn pair_values<const LAYOUT: u32>(word: u32, tags: u32, sm: u32) -> [u32; 4] {
    let ptr = sm + (tags & 126) * 8;
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!("ld.shared.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,p=in(reg32)ptr,options(readonly,nostack));
    let (s0, s1, s2, s3): (u32, u32, u32, u32);
    if matches!(LAYOUT, 10 | 12) {
        let mask = sm + 672 + (tags & 15) * 16;
        asm!("ld.shared.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",a=out(reg32)s0,b=out(reg32)s1,c=out(reg32)s2,d=out(reg32)s3,p=in(reg32)mask,options(readonly,nostack));
    } else {
        let mask = sm + 672 + (tags & 15) * 8;
        let (x, y): (u32, u32);
        asm!("ld.shared.v2.u32 {{{a},{b}}}, [{p}];",a=out(reg32)x,b=out(reg32)y,p=in(reg32)mask,options(readonly,nostack));
        s0 = x & 0x80008000;
        s1 = (x << 8) & 0x80008000;
        s2 = y & 0x80008000;
        s3 = (y << 8) & 0x80008000;
    }
    let q = word & 0x33333333;
    let x = lut(0x76543210, 0x76543210, q);
    let y = lut(0x76543210, 0x76543210, q >> 16);
    [
        lut(a, b, x) ^ s0,
        lut(a, b, x >> 16) ^ s1,
        lut(c, d, y) ^ s2,
        lut(c, d, y >> 16) ^ s3,
    ]
}

#[inline(always)]
pub(super) unsafe fn decode<const LAYOUT: u32>(word: u32, tags: u32, sm: u32) -> [u32; 4] {
    if matches!(LAYOUT, 10..=13) {
        return pair_values::<LAYOUT>(word, tags, sm);
    }
    if LAYOUT == 0 {
        return values(word, tags, sm);
    }
    let (a, b, c, d, s0, s1): (u32, u32, u32, u32, u32, u32);
    if LAYOUT == 2 || LAYOUT == 3 {
        let ptr = sm + (tags & 127) * 16;
        asm!("ld.shared.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",a=out(reg32)a,b=out(reg32)c,c=out(reg32)s0,d=out(reg32)s1,p=in(reg32)ptr,options(readonly,nostack));
        b = a;
        d = c;
    } else {
        let ptr = sm + (tags & 126) * 8;
        let mask = if matches!(LAYOUT, 4..=9) {
            sm + 672 + (tags & 15) * 8
        } else {
            sm + 1024 + (tags & 127) * 8
        };
        asm!("ld.shared.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,p=in(reg32)ptr,options(readonly,nostack));
        if const { matches!(LAYOUT, 6 | 7) } {
            // The direct route predicate is uniform for the whole CTA.
            // All 32 lanes reach both shuffles. Lane t owns the signs
            // for tag t modulo 16. Odd t mirrors both halves and bit
            // three mirrors just the last four columns.
            let lane = _thread_idx_x();
            let lo = (lane & 1) * 0x80808080
                ^ ((lane >> 1) & 1) * 0x80008000
                ^ ((lane >> 2) & 1) * 0x80800000;
            let hi = lo ^ ((lane >> 3) & 1) * 0x80808080;
            s0 = super::lane_read(lo, tags & 15);
            s1 = super::lane_read(hi, tags & 15);
        } else {
            asm!("ld.shared.v2.u32 {{{a},{b}}}, [{p}];",a=out(reg32)s0,b=out(reg32)s1,p=in(reg32)mask,options(readonly,nostack));
        }
    }
    // The tag's lower bank addresses positions 0..3, upper 4..7.
    // Clear both spare selector bits before PRMT. No tag-dependent
    // bank switch or extra condition on the matrix product path.
    let q = if matches!(LAYOUT, 4..=9) {
        (word & 0x33333333) | 0x44440000
    } else {
        word & 0x77777777
    };
    let x = lut(a, b, q);
    let y = lut(c, d, q) ^ s0;
    let z = lut(a, b, q >> 16);
    let w = lut(c, d, q >> 16) ^ s1;
    [
        lut(x, y, 0x5140),
        lut(x, y, 0x7362),
        lut(z, w, 0x5140),
        lut(z, w, 0x7362),
    ]
}
