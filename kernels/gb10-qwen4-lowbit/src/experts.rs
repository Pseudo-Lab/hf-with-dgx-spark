//! Lossless expert weights in 16-row MMA layout. No split-K reduction.
//! One warp handles sixteen output channels and 32 or 64 token slots.
use super::ld;
use core::arch::{asm, nvptx::*};

#[inline(always)]
pub(super) unsafe fn mma(w: [u32; 4], x: u32, y: u32, acc: [f32; 4]) -> [f32; 4] {
    let a: f32;
    let b: f32;
    let c: f32;
    let d: f32;
    asm!("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
           {{{a},{b},{c},{d}}}, {{{w0},{w1},{w2},{w3}}}, {{{x},{y}}}, {{{v0},{v1},{v2},{v3}}};",
         a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
         w0=in(reg32)w[0],w1=in(reg32)w[1],w2=in(reg32)w[2],w3=in(reg32)w[3],
         x=in(reg32)x, y=in(reg32)y, v0=in(reg32)acc[0],v1=in(reg32)acc[1],v2=in(reg32)acc[2],v3=in(reg32)acc[3],options(nomem,nostack));
    [a, b, c, d]
}
#[inline(always)]
pub(super) unsafe fn bf(y: f32) -> u16 {
    let b: u16;
    asm!("cvt.rn.bf16.f32 {b}, {y};",b=out(reg16)b,y=in(reg32)y,options(nomem,nostack));
    b
}
#[inline(always)]
pub(super) unsafe fn pair(lo: u32, high: u32, tag: i32, lit: *const u32, off: u32) -> [u32; 2] {
    // Negative tags store the complemented row in the literal table.
    // Every value keeps its eight low bits and restores its high byte.
    let hi = if tag < 0 {
        ld(lit, (!tag as u32) * 32 + off)
    } else {
        let mut h = high;

        h = ((h & 0xff00) << 8) | (h & 255);
        h = (h & 0x000f000f) | ((h & 0x00f000f0) << 4);
        h = (h & 0x07070707) | ((h & 0x08080808) << 4);

        (tag as u32) * 0x01010101 + h
    };
    let a: u32;
    let b: u32;
    asm!("prmt.b32 {a},{l},{h},0x5140;
       prmt.b32 {b},{l},{h},0x7362;",a=out(reg32)a,b=out(reg32)b,l=in(reg32)lo,h=in(reg32)hi,options(nomem,nostack));
    [a, b]
}

// Match the final two FP32 additions for each 8-by-16 output tile.
#[inline(always)]
pub(super) fn combine<const K: u32>(a: f32, b: f32, c: f32, count: u32, i: u32, j: u32) -> f32 {
    if K == 2048 && (20..=32).contains(&count) {
        return (a + b) + c;
    }
    if (K == 2048 && count >= 33 && count <= 64) || (K == 512 && count < 22) {
        return if i % 2 == j % 2 {
            (a + b) + c
        } else if i % 2 == 1 {
            (a + c) + b
        } else {
            (b + c) + a
        };
    }
    if i % 4 == 1 {
        (a + c) + b
    } else if i % 4 == 2 {
        (b + c) + a
    } else {
        (a + b) + c
    }
}

#[inline(always)]
unsafe fn grouped<
    const K: u32,
    const M: u32,
    const W: usize,
    const U: u32,
    const STEP: u32,
    const MED: bool,
>(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    tags: *const i32,
    side: *const u32,
    offs: *const u32,
    labels: *const u32,
    y: *mut u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let r = t / 32;
    let row = lane / 4;
    let l = lane % 4;
    // Jobs store the expert in the bottom byte and its token tile above it.
    let job = ld(labels, _block_idx_y());
    let e = job % 256;
    let count = ld(offs, e);
    let start = if e == 0 { 0 } else { ld(offs, e - 1) };
    let offset = (job / 256) * STEP;
    let begin = start + offset;
    if begin >= count {
        return;
    }
    let mut a = [[0f32; 4]; W];
    let mut b = [[0f32; 4]; W];
    let mut c = [[0f32; 4]; W];
    let mut base = [0u32; W];
    for j in 0..W {
        base[j] = (begin + j as u32 * 8 + row).min(count - 1) * (K / 2);
    }
    // The explicit one-step inner loop preserves register allocation and
    // load scheduling for the pinned Rust/LLVM toolchain.
    for i in 0..(K / 128 / U) {
        for u in 0..U {
            let block = i * U + u;
            let g = (e * (M / 16) + r) * (K / 128) + block;
            let tag = ld(tags, g * 16 + row);
            let tag1 = ld(tags, g * 16 + row + 8);
            // Consume high words in pairs. The 16-column product at position
            // 0, 1, 2 or 3 contributes to partial sum a, b, c or a respectively.
            macro_rules! steps {
                ($idx:literal) => {{
                    let entry = g * 256 + $idx * 64 + lane;
                    let h0 = ld(high, entry);
                    let h1 = ld(high, entry + 32);
                    macro_rules! go {
                        ($p:literal,$which:ident) => {{
                            let s = $idx * 2 + $p;
                            let o = g * 512 + s * 64 + lane;
                            let v = pair(ld(low, o), h0 >> ($p * 16), tag, side, s * 4 + l);
                            let z = pair(ld(low, o + 32), h1 >> ($p * 16), tag1, side, s * 4 + l);
                            for j in 0..W {
                                let f = base[j] + block * 64 + s * 8 + l;
                                if MED {
                                    $which[j] = mma(
                                        [v[0], z[0], v[1], z[1]],
                                        ld(x, f),
                                        ld(x, f + 4),
                                        $which[j],
                                    );
                                } else {
                                    a[j] =
                                        mma([v[0], z[0], v[1], z[1]], ld(x, f), ld(x, f + 4), a[j]);
                                }
                            }
                        }};
                    }
                    if $idx % 2 == 0 {
                        go!(0, a);
                        go!(1, b);
                    } else {
                        go!(0, c);
                        go!(1, a);
                    }
                }};
            }
            steps!(0);
            steps!(1);
            steps!(2);
            steps!(3);
        }
    }
    // Keep the three partial sums for each fragment in registers. A dynamic
    // epilogue loop moves these arrays to local memory on this toolchain.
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
macro_rules! kernel {
    ($name:ident,$k:literal,$m:literal,$w:literal,$u:literal,$step:literal,$med:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            tags: *const i32,
            side: *const u32,
            offs: *const u32,
            labels: *const u32,
            y: *mut u16,
        ) {
            grouped::<$k, $m, $w, $u, $step, $med>(x, low, high, tags, side, offs, labels, y);
        }
    };
}

kernel!(mid_up, 2048, 1024, 4, 1, 32, true);
kernel!(mid_down, 512, 2048, 4, 1, 32, true);
kernel!(wide_up, 2048, 1024, 8, 1, 64, false);
