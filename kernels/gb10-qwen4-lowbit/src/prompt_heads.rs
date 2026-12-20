//! Long Qwen4 prompts. Share a 32x64 activation panel between the
//! 256-output mixer projection and the four injection gates. The gate
//! projection uses the three partial BF16 reductions of the qualified
//! GB10 GEMM. The main projection uses a continuous FP32 accumulator.
use super::{
    experts::{bf, mma},
    ld, pack, product,
};
use core::arch::{asm, nvptx::*};

macro_rules! four {
    ($i:ident, $body:block) => {{
        {
            let $i: usize = 0;
            $body
        }
        {
            let $i: usize = 1;
            $body
        }
        {
            let $i: usize = 2;
            $body
        }
        {
            let $i: usize = 3;
            $body
        }
    }};
}

macro_rules! pair {
    ($i:ident, $body:block) => {{
        {
            let $i: usize = 0;
            $body
        }
        {
            let $i: usize = 1;
            $body
        }
    }};
}

#[inline(always)]
fn address(row: u32, vec: u32) -> u32 {
    (row * 8 + ((row & 7) ^ vec)) * 16
}

#[inline(always)]
unsafe fn load(p: u32) -> [u32; 4] {
    let a: u32;
    let b: u32;
    let c: u32;
    let d: u32;
    asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a},{b},{c},{d}}},[{sm}];",
         a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,sm=in(reg32)p,options(nostack));
    [a, b, c, d]
}

#[inline(always)]
unsafe fn stage(x: *const u32, w: *const u32, tile: u32, n: u32, sm: u32) {
    let t = _thread_idx_x();
    for i in 0..10 {
        let row = 16 * i + t / 8;
        let v = t % 8;
        // Pad only input rows in the final CTA. Suppress the output
        // stores for those rows. All lanes take the same barriers.
        let src = if row < 32 {
            x.add(((_block_idx_y() * 32 + row).min(n - 1) * 4096) as usize)
        } else {
            w.add(((_block_idx_x() * 128 + row - 32) * 4096) as usize)
        };
        asm!("cp.async.cg.shared.global [{dst}],[{src}],16;",
            dst=in(reg32)sm+address(row,v),src=in(reg64)src.add((tile*32+4*v)as usize),options(nostack));
    }
    asm!("cp.async.commit_group;", options(nostack));
}

/// # Safety
/// Grid (2,ceil(n/32)), 128 threads. Private contiguous BF16 buffers:
/// x[n,8192], w[256,8192], inject[4,8192], a bit-indexed SiLU table,
/// inner[n,256] and gates[n,4]. Distinct outputs. Aligned 16-byte loads.
/// Invoke only for a width qualified against the current BLAS backend.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn prompt_heads(
    x: *const u32,
    w: *const u32,
    inject: *const u32,
    table: *const u16,
    inner: *mut u32,
    gates: *mut u32,
    rows: u64,
) {
    let n = rows as u32;
    let t = _thread_idx_x();
    let lane = t % 32;
    let rr = t / 64 * 16;
    let cc = (t / 32 % 2) * 64;
    let col = _block_idx_x() * 128 + cc;
    let mut acc = [[[0f32; 4]; 2]; 4];
    let mut side = [0f32; 4];
    let mut totals = side;
    let sm: u32;
    asm!("{{.shared .align 128 .b8 projection[40960];mov.u32 {p},projection;}}",p=out(reg32)sm,options(nostack));
    stage(x, w, 0, n, sm);
    for i in 0..128 {
        if i < 127 {
            stage(x, w, i + 1, n, sm + (1 - i % 2) * 20480);
            asm!("cp.async.wait_group 1;bar.sync 0;", options(nostack));
        } else {
            asm!("cp.async.wait_group 0;bar.sync 0;", options(nostack));
        }
        let local = sm + i % 2 * 20480;
        four!(k, {
            let v = 2 * k as u32 + lane / 16;
            let a = load(local + address(rr + lane % 16, v));
            four!(c, {
                let b = load(local + address(32 + cc + 16 * c as u32 + lane % 16, v));
                acc[c][0] = mma(a, b[0], b[2], acc[c][0]);
                acc[c][1] = mma(a, b[1], b[3], acc[c][1]);
            });
            if col == 0 {
                let p = (lane / 4 % 4) * 4096 + i * 32 + k as u32 * 8 + lane % 4;
                side = mma(a, ld(inject, p), ld(inject, p + 4), side);
            }
        });
        // 43, 43 and 42 panels of 64. Each slice starts at +0
        // and adds the previous BF16 total only at its end.
        if col == 0 && (i == 42 || i == 85 || i == 127) {
            four!(j, {
                totals[j] = f32::from_bits((bf(side[j] + totals[j]) as u32) << 16);
            });
            side = [0.; 4];
        }
        asm!("bar.sync 0;", options(nostack));
    }
    pair!(s, {
        let row = _block_idx_y() * 32 + rr + lane / 4 + s as u32 * 8;
        if row < n {
            four!(c, {
                pair!(h, {
                    let z = acc[c][h];
                    let p = product(pack(z[s * 2], z[s * 2 + 1]), 0x3e803e80);
                    let a = ld(table, p & 65535) as u32;
                    let b = ld(table, p >> 16) as u32;
                    let j = row * 128 + col / 2 + c as u32 * 8 + h as u32 * 4 + lane % 4;
                    *inner.add(j as usize) = a | b << 16;
                });
            });
            if col == 0 && lane % 4 < 2 {
                *gates.add((row * 2 + lane % 4) as usize) = pack(totals[s * 2], totals[s * 2 + 1]);
            }
        }
    });
}
