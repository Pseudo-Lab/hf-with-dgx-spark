//! Adaptive signed levels for groups of eight values held by one MMA lane.
//! Each group uses one of 16 BF16 rows. The conversion words carry eight
//! nibbles with selector bits 0..2 and table bits 3, 7, 11 and 15.
//! Input natural order inside a 32-column span is 2*lane+8*(i/2)+i%2.
//! Reorder once for MMA. Compact formats use 10 or 14 bytes per 32 weights.
//! This path does not depend on a calibration input or execute a PyTorch
//! reference when projecting a token.
use super::{each4, ld, lut, vector, words};
use core::arch::{asm, nvptx::*};

#[inline(always)]
pub(super) unsafe fn add(a: f32, b: f32) -> f32 {
    let c: f32;
    asm!("add.rn.f32 {z},{x},{y};",z=out(reg32)c,x=in(reg32)a,y=in(reg32)b,options(nostack,pure,nomem));
    c
}

// SAFETY: one thread per signed BF16 bit pattern and table, grid
// 8192x128. A 16x8 read-only signed BF16 grid (repeat the four levels
// twice for the smaller format), 65536x16 aligned output u64s. Only
// finite weights of magnitude <=8 are used by the assignment kernel.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn lane_dictionary(levels: *const u16, out: *mut u64) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let x = f32::from_bits((t >> 4) << 16);
    let mut best = f32::INFINITY;
    let mut index = 0u64;
    for i in 0..8u32 {
        let y = f32::from_bits((ld(levels, (t & 15) * 8 + i) as u32) << 16);
        let diff = add(x, -y);
        let error = diff * diff;
        if error < best {
            best = error;
            index = i as u64;
        }
    }
    *out.add(t as usize) = ((best.to_bits() as u64) << 32) | index;
}

#[inline(always)]
pub(super) unsafe fn down<const J: u32>(x: u32) -> u32 {
    let y: u32;
    asm!("shfl.sync.down.b32 {y},{x},{j},0x100f,0xffffffff;",y=out(reg32)y,x=in(reg32)x,j=const J,options(nomem,nostack));
    y
}
// SAFETY: N finite BF16 values aligned to u16, N/8 output words,
// a dictionary as above. One 16-thread group per 8 weights. 128 threads,
// N/64 CTAs. Ties favor the lower table and the lower symbol.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn lane_assign(x: *const u16, book: *const u64, dst: *mut u32) {
    assign::<false>(x, book, dst)
}

// SAFETY: same sizes and alignment as lane_assign. Odd dictionary rows
// must be exact sign reflections of the preceding even row.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn walsh_assign(x: *const u16, book: *const u64, dst: *mut u32) {
    assign::<true>(x, book, dst)
}

#[inline(always)]
unsafe fn assign<const WALSH: bool>(x: *const u16, book: *const u64, dst: *mut u32) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let group = t / 16;
    let table = t & 15;
    let start = group / 4 * 32 + (group % 4) * 2;
    let mut encoded = 0u32;
    let mut sum = 0f32;
    for i in 0..8u32 {
        let v = ld(x, start + (i / 2) * 8 + i % 2);
        // Coordinate i chooses its sign by the parity of i & (table / 2).
        // Tags differing in bit zero still negate all eight entries.
        let pos = if WALSH {
            table ^ (((table >> 1) & i).count_ones() & 1)
        } else {
            table
        };
        let p = ld(book, (v as u32) * 16 + pos);
        encoded |= ((p as u32) & 7) << (4 * i);
        sum = add(sum, f32::from_bits((p >> 32) as u32));
    }
    for j in 0..4 {
        encoded |= ((table >> j) & 1) << (3 + 4 * j);
    }
    // At each shuffle distance the winner may already belong to either part.
    // Compare its encoded table ID on ties to match an ascending CPU scan.
    macro_rules! merge {
        ($offset:literal) => {{
            let right = f32::from_bits(down::<$offset>(sum.to_bits()));
            let word = down::<$offset>(encoded);
            if right < sum || (right == sum && tag(word) < tag(encoded)) {
                sum = right;
                encoded = word;
            }
        }};
    }
    merge!(8);
    merge!(4);
    merge!(2);
    merge!(1);
    let _ = sum;
    if table == 0 {
        *dst.add(group as usize) = encoded;
    }
}
#[inline(always)]
fn tag(x: u32) -> u32 {
    ((x >> 3) & 1) | ((x >> 6) & 2) | ((x >> 9) & 4) | ((x >> 12) & 8)
}

// SAFETY: 128 threads, P/128 CTAs, P=N/32. Four canonical inputs
// per thread. Write 4 u32s per lane (control) or 2 u32s, an optional
// third u32 and a u16 in three disjoint planes. No views may overlap.
// The last bit selects K=2048 or 512. Upper bits select 2, 3, or 4
// (4 means no compression, independent of the number of levels).
#[no_mangle]
pub unsafe extern "ptx-kernel" fn lane_pack(src: *const u32, dst: *mut u32, control: u64) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let p = _grid_dim_x() * _block_dim_x();
    let lane = t % 32;
    let cols = if control & 1 == 0 { 16u32 } else { 64u32 };
    let bits = (control >> 1) as u32;
    let tile = t / 32;
    let pairs = cols / 2;
    let start = (tile / pairs * 16 + lane / 4) * cols + (tile % pairs) * 2;
    let mut low = [0u32; 2];
    let mut extra = 0u32;
    let mut tags = 0u32;
    each4!(4, j, {
        let pos = start + (j % 2) as u32 * 8 * cols + (j / 2) as u32;
        let z = ld(src, pos * 4 + lane % 4);
        if bits == 4 {
            *dst.add((t * 4 + j as u32) as usize) = z;
        }
        low[j / 2] |= (z & 0x33333333) << (2 * (j % 2));
        extra |= ((z >> 2) & 0x11111111) << j;
        tags |= tag(z) << (4 * j);
    });
    if bits == 4 {
        return;
    }
    *dst.add((2 * t) as usize) = low[0];
    *dst.add((2 * t + 1) as usize) = low[1];
    if bits == 3 {
        *dst.add((2 * p + t) as usize) = extra;
    }
    *dst.add((bits * p) as usize).cast::<u16>().add(t as usize) = tags as u16;
}

#[inline(always)]
pub(super) unsafe fn fetch<const BITS: u32, const STREAM: bool>(
    low: *const u32,
    ptr: u32,
    p: u32,
) -> ([u32; 4], u32) {
    if BITS == 40 {
        let v = vector(low, ptr * 4);
        let tags = tag(v[0]) | (tag(v[1]) << 4) | (tag(v[2]) << 8) | (tag(v[3]) << 12);
        (v, tags)
    } else {
        let v = if BITS == 25 {
            words::<2, STREAM>(low, ptr, 0)
        } else {
            words::<3, STREAM>(low, ptr, 2 * p)
        };
        let meta = low.add(((BITS / 10) * p) as usize).cast::<u16>();
        let tag = if STREAM {
            let value: u16;
            asm!("ld.global.cs.u16 {a},[{p}];",a=out(reg16)value,p=in(reg64)meta.add(ptr as usize),options(readonly,nostack));
            value
        } else {
            ld(meta, ptr)
        };
        (v, tag as u32)
    }
}

#[inline(always)]
pub(super) unsafe fn load_pairs(book: *const u32) -> u32 {
    // A two-bit selector never reads indices 4..7. Each table row
    // contains two low-byte and two high-byte words. Keep one of each.
    let shared: u32;
    asm!("{{.shared .align 16 .b8 pairs[128];mov.u32 {p},pairs;}}",p=out(reg32)shared,options(nostack));
    let i = _thread_idx_x();
    if i < 16 {
        asm!("st.shared.v2.u32 [{p}],{{{a},{b}}};",p=in(reg32)shared+i*8,a=in(reg32)ld(book,4*i),b=in(reg32)ld(book,4*i+2),options(nostack));
    }
    asm!("bar.sync 0;", options(nostack));
    shared
}

#[inline(always)]
pub(super) unsafe fn values<const BITS: u32, const STREAM: bool, const WALSH: bool>(
    word: u32,
    tags: u32,
    sm: u32,
) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    let signs: (u32, u32);
    // An even row supplies the BF16 bytes. The following 16 bytes
    // store the two eight-byte sign masks for the pair of tags.
    if WALSH {
        let ptr = sm + (tags & 14) * 16;
        asm!("ld.shared.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",
        a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,p=in(reg32)ptr,options(readonly,nostack));
        let (s0, s1): (u32, u32);
        asm!("ld.shared.v2.u32 {{{a},{b}}}, [{p}];",a=out(reg32)s0,b=out(reg32)s1,p=in(reg32)ptr+16+(tags&1)*8,options(readonly,nostack));
        signs = (s0, s1);
    } else if BITS == 25 && STREAM {
        signs = (0, 0);
        asm!("ld.shared.v2.u32 {{{a},{c}}}, [{p}];",
            a=out(reg32)a,c=out(reg32)c,p=in(reg32)sm+(tags&15)*8,options(readonly,nostack));
        b = a;
        d = c;
    } else {
        signs = (0, 0);
        asm!("ld.shared.v4.u32 {{{a},{b},{c},{d}}}, [{p}];",
       a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,p=in(reg32)sm+(tags&15)*16,options(readonly,nostack));
    }
    let q = word & 0x77777777;
    let lo = lut(a, b, q);
    let hi = lut(c, d, q) ^ signs.0;
    let lo2 = lut(a, b, q >> 16);
    let hi2 = lut(c, d, q >> 16) ^ signs.1;
    [
        lut(lo, hi, 0x5140),
        lut(lo, hi, 0x7362),
        lut(lo2, hi2, 0x5140),
        lut(lo2, hi2, 0x7362),
    ]
}
