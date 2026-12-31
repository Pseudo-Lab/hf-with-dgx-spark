// Qwen 4 sparse attention, one CTA per query. No ordering of output
// indices is exposed. Only membership survives the top-512 selection.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch, stdarch_nvptx)]
use core::arch::{asm, nvptx::*};
mod attend;
mod checkpoint;
mod common;
mod equations;
mod fused;
mod index;
mod rates;
mod scan;
mod score;
mod solve;
mod suffix;
mod tiles;
mod verify;
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { trap() }
}

#[inline(always)]
unsafe fn sync() {
    asm!("bar.sync 0;", options(nostack));
}
#[inline(always)]
unsafe fn put(base: u32, i: u32, y: u32) {
    asm!("st.shared.u32 [{p}], {v};",p=in(reg32)base+4*i,v=in(reg32)y,options(nostack));
}
#[inline(always)]
unsafe fn get(base: u32, i: u32) -> u32 {
    let y: u32;
    asm!("ld.shared.u32 {v}, [{p}];",p=in(reg32)base+4*i,v=out(reg32)y,options(nostack));
    y
}
#[inline(always)]
unsafe fn inc(base: u32, i: u32, n: u32) {
    asm!("red.shared.add.u32 [{p}], {v};",p=in(reg32)base+4*i,v=in(reg32)n,options(nostack));
}
#[inline(always)]
unsafe fn up(v: u32, offset: u32) -> u32 {
    let x: u32;
    asm!("shfl.sync.up.b32 {x}, {v}, {d}, 0, 0xffffffff;",x=out(reg32)x,v=in(reg32)v,d=in(reg32)offset,options(nomem,nostack));
    x
}
#[inline(always)]
unsafe fn vote(b: bool) -> u32 {
    let v: u32;
    asm!("{{.reg .pred p; setp.ne.u32 p, {x}, 0; vote.sync.ballot.b32 {v}, p, 0xffffffff;}}",x=in(reg32)b as u32,v=out(reg32)v,options(nomem,nostack));
    v
}
// Warp zero visits the histogram in descending digit order. Its unique
// owner writes the digit, residual rank (one-based), and count beyond
// that rank into three reserved words. Bins 0..255 can be cleared while
// peers are still reading the result. The next histogram waits for all.
#[inline(always)]
unsafe fn pivot(base: u32, t: u32, k: u32) {
    if t < 32 {
        let mut counts = [0u32; 8];
        let mut total = 0;
        for i in 0..8 {
            let cnt = get(base, 255 - (t * 8 + i as u32));
            counts[i] = cnt;
            total += cnt;
        }
        let mut prefix = total;
        for j in 0..5 {
            let d = 1u32 << j;
            let less = up(prefix, d);
            if t >= d {
                prefix += less;
            }
        }
        if prefix >= k && prefix - total < k {
            let mut start = prefix - total;
            for i in 0..8 {
                let end = start + counts[i];
                if start < k && k <= end {
                    put(base, 256, 255 - (t * 8 + i as u32));
                    put(base, 257, k - start);
                    put(base, 258, end - k);
                }
                start = end;
            }
        }
    }
}
#[inline(always)]
unsafe fn rank<const R: usize, const T: u32, const PREFILL: bool, const MERGED: bool>(
    dots: *const f32,
    bits: *mut u32,
    positions: *const i64,
) {
    let row = _block_idx_x();
    let n = _grid_dim_x();
    let w = if PREFILL { (n + 3) / 4 } else { R as u32 * T };
    let valid = if PREFILL {
        (row + 1) / 4
    } else {
        ((*positions.add(row as usize) + 1) / 4).clamp(0, w as i64) as u32
    };
    let t = _thread_idx_x();
    let lane = t % 32;
    let words = (w + 31) / 32;
    let base: u32;
    asm!("{{.shared .align 16 .b8 hist[1040]; mov.u32 {p}, hist;}}",p=out(reg32)base,options(nostack));
    // Each lane owns R coalesced columns at offsets t + T*j.
    let mut codes = [0u32; R];
    let mut cutoff = 0;
    let mut last = u32::MAX;
    if valid > 512 {
        // Match the four ReLUs, FP32 adds and final scale before comparing.
        // Signed zeros share a code. Every NaN sorts above positive infinity.
        for j in 0..R {
            let x = t + T * j as u32;
            if x < valid {
                let v = if MERGED {
                    let padded = (w + 127) / 128 * 128;
                    *dots.add((row * padded + x) as usize)
                } else {
                    let mut value = 0.0f32;
                    for h in 0..4 {
                        let d = *dots.add(((4 * row + h) * w + x) as usize);
                        value += if d < 0.0 { 0.0 } else { d };
                    }
                    value * 0.08838834764831843f32
                };
                codes[j] = if v.is_nan() {
                    0x7fffffff
                } else {
                    v.to_bits() & 0x7fffffff
                };
            }
        }
        // The rank can land exactly on a bucket boundary. In that case
        // every member of this bucket qualifies, irrespective of lower bits.
        let mut k = 512u32;
        let mut done = false;
        for p in 0..4 {
            let r = 24 - 8 * p;
            let mask = !(u32::MAX >> (p * 8));
            if t < 256 {
                put(base, t, 0);
            }
            sync();
            for j in 0..R {
                let code = codes[j];
                let active = t + T * (j as u32) < valid && (code & mask) == cutoff;
                if active {
                    inc(base, (code >> r) & 255, 1);
                }
            }
            sync();
            pivot(base, t, k);
            sync();
            let d = get(base, 256);
            k = get(base, 257);
            done = get(base, 258) == 0;
            cutoff |= d << r;
            if done {
                break;
            }
        }
        // CUDA topk in the validated PyTorch build returns the lowest
        // group IDs on a cutoff tie. Resolve them with two more digits.
        if !done {
            let mut high = 0;
            for p in 0..2 {
                if t < 256 {
                    put(base, t, 0);
                }
                sync();
                for j in 0..R {
                    let x = t + T * j as u32;
                    if x < valid && codes[j] == cutoff && (p == 0 || x / 256 == high) {
                        inc(base, 255 - ((x >> (8 - 8 * p)) & 255), 1);
                    }
                }
                sync();
                pivot(base, t, k);
                sync();
                let v = 255 - get(base, 256);
                k = get(base, 257);
                if p == 0 {
                    high = v;
                } else {
                    last = high * 256 + v;
                }
            }
        }
    }
    for j in 0..R {
        let x = t + T * j as u32;
        let code = codes[j];
        // The partial group is always retained. The attention consumer
        // separately excludes individual keys after this query.
        let active = x == valid || x < valid && (code > cutoff || (code == cutoff && x <= last));
        if PREFILL {
            let v = vote(active);
            if lane == 0 && x < w {
                *bits.add((row * words + x / 32) as usize) = v;
            }
        } else {
            *bits.add((row * w + x) as usize) = if active { 0x01010101 } else { 0 };
        }
    }
}
macro_rules! select {
    ($name:ident,$r:literal,$t:literal,$merged:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(dots: *const f32, bits: *mut u32) {
            rank::<$r, $t, true, $merged>(dots, bits, core::ptr::null())
        }
    };
}
macro_rules! decode {
    ($name:ident,$r:literal,$t:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            dots: *const f32,
            bits: *mut u32,
            positions: *const i64,
        ) {
            rank::<$r, $t, false, false>(dots, bits, positions)
        }
    };
}
select!(prefill1024, 4, 256, false);
select!(merged1024, 4, 256, true);
select!(prefill2048, 4, 512, false);
select!(merged2048, 4, 512, true);
select!(prefill4096, 4, 1024, false);
select!(merged4096, 4, 1024, true);
select!(prefill8192, 8, 1024, false);
select!(merged8192, 8, 1024, true);
decode!(decode1024, 4, 256);
decode!(decode2048, 4, 512);
decode!(decode4096, 4, 1024);
decode!(decode8192, 8, 1024);
