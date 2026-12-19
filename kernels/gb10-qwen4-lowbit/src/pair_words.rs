//! Two-dimensional vector quantization. Each group uses a 4-bit book
//! and four indices. Every index decodes directly to two BF16 weights.
//! For export, use the same 32-bit word defined in fit_pairs.rs.
//! Allocation and lookup are bounded even for arbitrary selector bits.
//! No floating-point arithmetic is needed to reconstruct a pair.
use super::{
    each4,
    lane_words::{add, down},
    ld, vector,
};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn read(sm: u32, i: u32) -> u32 {
    let v: u32;
    asm!("ld.shared.u32 {v},[{p}];",v=out(reg32)v,p=in(reg32)sm+i*4,options(readonly,nostack));
    v
}

// SAFETY: full CTA, identical mode and valid book in all threads. The
// input is 16*K aligned 32-bit words. Transpose only for assignment,
// so a group of threads can load 16 centers without bank conflicts.
#[inline(always)]
unsafe fn stage<const K: u32, const TRANSPOSE: bool>(book: *const u32) -> u32 {
    let base: u32;
    asm!("{{.shared .align 16 .b8 centers[4096];mov.u32 {p},centers;}}",p=out(reg32)base,options(nostack));
    let mut i = _thread_idx_x();
    while i < 16 * K {
        let j = if TRANSPOSE { (i % K) * 16 + i / K } else { i };
        asm!("st.shared.u32 [{p}],{w};",p=in(reg32)base+j*4,w=in(reg32)ld(book,i),options(nostack));
        i += _block_dim_x();
    }
    asm!("bar.sync 0;", options(nostack));
    base
}

#[inline(always)]
unsafe fn square(x: f32) -> f32 {
    let y: f32;
    asm!("mul.rn.f32 {y},{x},{x};",y=out(reg32)y,x=in(reg32)x,options(nomem,pure,nostack));
    y
}

// SAFETY: 128 threads, one CTA per 64 finite BF16 weights, N/8
// nonoverlapping output words and a book of 16*K BF16 pairs. Values
// are bounded by 8 on the host. No other index is read from the input.
#[inline(always)]
unsafe fn assign<const K: u32>(x: *const u16, book: *const u32, out: *mut u32) {
    let group = (_block_idx_x() * 128 + _thread_idx_x()) / 16;
    let tag = _thread_idx_x() & 15;
    let offset = group / 4 * 32 + group % 4 * 2;
    let sm = stage::<K, true>(book);
    let mut pairs = [[0f32; 2]; 4];
    each4!(4, j, {
        let i = offset + 8 * j as u32;
        pairs[j] = [
            f32::from_bits((ld(x, i) as u32) << 16),
            f32::from_bits((ld(x, i + 1) as u32) << 16),
        ];
    });
    let mut best = [f32::INFINITY; 4];
    let mut code = [0u32; 4];
    for c in 0..K {
        let pair = read(sm, tag + 16 * c);
        let a = f32::from_bits(pair << 16);
        let b = f32::from_bits(pair & 0xffff0000);
        each4!(4, j, {
            let dx = add(pairs[j][0], -a);
            let dy = add(pairs[j][1], -b);
            let e = add(square(dx), square(dy));
            if e < best[j] {
                best[j] = e;
                code[j] = c;
            }
        });
    }
    let mut total = 0.;
    let mut word = tag << 24;
    each4!(4, j, {
        total = add(total, best[j]);
        word |= ((code[j] & 15) << (4 * j)) | ((code[j] >> 4) << (16 + 2 * j));
    });
    // Preserve the smaller book index even if an earlier shuffle moved it.
    macro_rules! choose {
        ($n:literal) => {{
            let v = down::<$n>(word);
            let score = f32::from_bits(down::<$n>(total.to_bits()));
            if score < total || (score == total && (v >> 24) < (word >> 24)) {
                word = v;
                total = score;
            }
        }};
    }
    choose!(8);
    choose!(4);
    choose!(2);
    choose!(1);
    let _ = total;
    if tag == 0 {
        *out.add(group as usize) = word;
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn pair25_assign(x: *const u16, book: *const u32, out: *mut u32) {
    assign::<16>(x, book, out)
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn pair35_assign(x: *const u16, book: *const u32, out: *mut u32) {
    assign::<64>(x, book, out)
}

// SAFETY: same source and destination byte counts, tile counts and control
// layout as lane_pack. The packet holds four consecutive groups of eight.
// Compact planes are 8, 0 or 4, and 2 bytes, respectively. At 4 bits store
// the entire word so the verification carrier can skip bit extraction.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn pair_pack(src: *const u32, dst: *mut u32, control: u64) {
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
        low[j / 2] |= (z & 65535) << (16 * (j % 2));
        extra |= ((z >> 16) & 255) << (8 * j);
        tags |= ((z >> 24) & 15) << (4 * j);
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
pub(super) unsafe fn load<const BITS: u32>(book: *const u32) -> u32 {
    if BITS == 25 {
        stage::<16, false>(book)
    } else {
        stage::<64, false>(book)
    }
}

#[inline(always)]
pub(super) unsafe fn fetch<const BITS: u32>(low: *const u32, i: u32, p: u32) -> [u32; 4] {
    if BITS == 40 {
        return vector(low, i * 4);
    }
    let pair: u64;
    let tags: u16;
    asm!("ld.global.cs.u64 {v},[{p}];",v=out(reg64)pair,p=in(reg64)low.add((i*2)as usize),options(readonly,nostack));
    let ptr = low.add(((BITS / 10) * p) as usize).cast::<u16>();
    asm!("ld.global.cs.u16 {v},[{p}];",v=out(reg16)tags,p=in(reg64)ptr.add(i as usize),options(readonly,nostack));
    let high = if BITS == 35 {
        let val: u32;
        asm!("ld.global.cs.u32 {v},[{p}];",v=out(reg32)val,p=in(reg64)low.add((2*p+i)as usize),options(readonly,nostack));
        val
    } else {
        0
    };
    let mut out = [0; 4];
    each4!(4, j, {
        out[j] = ((pair >> (16 * j)) as u32 & 65535)
            | (((high >> (8 * j)) & 255) << 16)
            | ((((tags as u32) >> (4 * j)) & 15) << 24);
    });
    out
}

#[inline(always)]
pub(super) unsafe fn values<const BITS: u32>(word: u32, sm: u32) -> [u32; 4] {
    let first = ((word >> 24) & 15) * if BITS == 25 { 16 } else { 64 };
    let mut v = [0; 4];
    each4!(4, j, {
        let lo = (word >> (4 * j)) & 15;
        let hi = if BITS == 25 {
            0
        } else {
            (word >> (12 + 2 * j)) & 48
        };
        v[j] = read(sm, first + lo + hi);
    });
    v
}
