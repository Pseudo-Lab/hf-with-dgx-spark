//! Prompt-only Qwen4 residual mixer, 64 rows per CTA. The 256-wide
//! projection produces four BF16 gates for each of 2048 output columns.
//! Each warp keeps those four rounded terms together and accumulates
//! them in channel order. No 8192-wide gate matrix is written to memory.
//!
//! SAFETY: all pointers are local to the private validated stream. Launch
//! (2048/N, ceil(n/64)) blocks of 256 threads. Read aligned row-major
//! BF16 X[n,256], W[8192,256] and normalized states[n,8192]. Look up
//! sigmoid and injection factors by all 65536 possible BF16 bit patterns.
//! Output Y[n,2048] must not alias a live input. With bit 32 set, also
//! read and write distinct aligned [n,4] BF16 tensors. Low 32 bits give
//! n in 256..=32768. Final rows staged speculatively repeat the last
//! input and never store. The last mixer has no injection weights.

// Resolve fragment indices at compile time. Dynamic indexing of the
// accumulator arrays can spill an entire tile to thread-local memory.
macro_rules! fold{
    ($idx:ident,$count:expr,$body:block,$($z:literal),+) => {
       $(if $z < $count{let $idx:usize=$z;$body})+
    }
}
macro_rules! cols {
    ($idx:ident,$count:expr,$body:block) => {
        fold!($idx, $count, $body, 0, 1);
    };
}
macro_rules! rows {
    ($idx:ident,$count:expr,$body:block) => {
        fold!($idx, $count, $body, 0, 1, 2, 3);
    };
}
use super::{experts::mma, ld, pack, product};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn load(p: u32) -> [u32; 4] {
    let x: u32;
    let y: u32;
    let z: u32;
    let w: u32;
    asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{x},{y},{z},{w}}},[{p}];",x=out(reg32)x,y=out(reg32)y,z=out(reg32)z,w=out(reg32)w,p=in(reg32)p,options(nostack));
    [x, y, z, w]
}
#[inline(always)]
fn addr(row: u32, step: u32) -> u32 {
    // XOR a complete 16-byte vector within each 64-byte row.
    ((row * 4) ^ ((row >> 1) & 3) ^ step) * 16
}
#[inline(always)]
unsafe fn stage<const M: u32, const N: u32, const T: u32>(
    x: *const u32,
    w: *const u32,
    off: u32,
    rows: u32,
    sm: u32,
) {
    let tid = _thread_idx_x();
    for i in 0..((M + 4 * N) * 4 / T) {
        let j = i * T + tid;
        let r = j / 4;
        let src = if r < M {
            x.add(((_block_idx_y() * M + r).min(rows - 1) * 128) as usize)
        } else {
            let p = r - M;
            w.add(((p / N * 2048 + _block_idx_x() * N + p % N) * 128) as usize)
        };
        asm!("cp.async.cg.shared.global [{dst}],[{src}],16;",
       dst=in(reg32)sm+addr(r,j%4),src=in(reg64)src.add((off*16+(j%4)*4)as usize),options(nostack));
    }
    asm!("cp.async.commit_group;", options(nostack));
}

#[inline(always)]
unsafe fn lookup(bits: u32, table: *const u16) -> u32 {
    ld(table, bits & 65535) as u32 | ((ld(table, bits >> 16) as u32) << 16)
}

#[inline(always)]
unsafe fn apply(x: u32, gate: u32, table: *const u16, s: [f32; 2]) -> [f32; 2] {
    let sig = lookup(gate, table);
    let p = product(x, sig);
    [
        s[0] + f32::from_bits(p << 16),
        s[1] + f32::from_bits(p & 0xffff0000),
    ]
}

#[inline(always)]
unsafe fn tile<const M: u32, const N: u32, const R: usize, const C: usize, const T: u32>(
    x: *const u32,
    w: *const u32,
    state: *const u32,
    table: *const u16,
    out: *mut u32,
    n: u64,
) {
    let rows = n as u32;
    let tid = _thread_idx_x();
    let warp = tid / 32;
    let lane = tid % 32;
    let nwarp = N / (8 * C as u32);
    let rr = warp / nwarp * 16 * R as u32;
    let cc = warp % nwarp * 8 * C as u32;
    let sm: u32;
    asm!("{{.shared .align 128 .b8 buf[{size}];mov.u32 {p},buf;}}",size=const ((M+4*N)*128),p=out(reg32)sm,options(nostack));
    let stride = (M + 4 * N) * 64;
    stage::<M, N, T>(x, w, 0, rows, sm);
    // acc[token fragment][column fragment][residual channel][mma lane value]
    let mut acc = [[[[0.0f32; 4]; 4]; C]; R];
    for i in 0..8 {
        if i < 7 {
            stage::<M, N, T>(x, w, i + 1, rows, sm + ((i & 1) ^ 1) * stride);
        }
        if i < 7 {
            asm!("cp.async.wait_group 1;bar.sync 0;", options(nostack));
        } else {
            asm!("cp.async.wait_group 0;bar.sync 0;", options(nostack));
        }
        let local = sm + (i & 1) * stride;
        cols!(k, 2, {
            let mut a = [[0u32; 4]; R];
            rows!(r, R, {
                a[r] = load(local + addr(rr + r as u32 * 16 + lane % 16, 2 * k as u32 + lane / 16));
            });
            rows!(j, 2 * C, {
                let p = M
                    + cc
                    + if C == 2 {
                        j as u32 * N + lane % 16
                    } else {
                        (2 * j as u32 + lane / 8 % 2) * N + lane % 8
                    };
                let b = load(local + addr(p, 2 * k as u32 + lane / 16));
                cols!(h, 2, {
                    let g = if C == 2 { j } else { 2 * j + h };
                    let c = if C == 2 { h } else { 0 };
                    rows!(r, R, {
                        acc[r][c][g] = mma(a[r], b[h], b[h + 2], acc[r][c][g]);
                    });
                });
            });
        });
        asm!("bar.sync 0;", options(nostack));
    }
    rows!(r, R, {
        cols!(h, 2, {
            let row = _block_idx_y() * M + rr + 16 * r as u32 + lane / 4 + 8 * h as u32;
            if row < rows {
                cols!(c, C, {
                    let col = (_block_idx_x() * N + cc) / 2 + c as u32 * 4 + lane % 4;
                    let mut s = [0f32; 2];
                    rows!(g, 4, {
                        let z = acc[r][c][g];
                        // Match the GEMM's BF16 output before looking up sigmoid.
                        let gate = pack(z[h * 2], z[h * 2 + 1]);
                        s = apply(
                            ld(state, row * 4096 + g as u32 * 1024 + col),
                            gate,
                            table,
                            s,
                        );
                    });
                    *out.add((row * 1024 + col) as usize) = pack(0.25 * s[0], 0.25 * s[1]);
                });
            }
        });
    });
}

// All barriers occur in tile, before the optional tail.
macro_rules! entry {
    ($name:ident,$n:literal,$c:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            w: *const u32,
            s: *const u32,
            sigmoid: *const u16,
            y: *mut u32,
            inject: *const u32,
            factor: *const u16,
            weights: *mut u32,
            control: u64,
        ) {
            tile::<64, $n, 2, $c, 256>(x, w, s, sigmoid, y, control);
            let tid = _thread_idx_x();
            let pair = _block_idx_y() * 128 + tid;
            if (control >> 32) != 0
                && _block_idx_x() == 0
                && tid < 128
                && pair < 2 * (control as u32)
            {
                *weights.add(pair as usize) = lookup(ld(inject, pair), factor);
            }
        }
    };
}
entry!(prompt_mix32, 32, 1);
entry!(prompt_mix64, 64, 2);
