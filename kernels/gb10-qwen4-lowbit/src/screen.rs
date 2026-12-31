//! Share each W4 screen tile across two or four 8-position MMA fragments.
//! The projection is an index, not a replacement for BF16 scoring. Keep both
//! FP32 reductions in ascending group order, with separately rounded
//! multiplies and adds. Contracting them can change a rejection decision.
use super::{ld, rows::each4};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn mma(w: [u32; 4], x: u32, y: u32, acc: [i32; 4]) -> [i32; 4] {
    let a: i32;
    let b: i32;
    let c: i32;
    let d: i32;
    asm!("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
           {{{a},{b},{c},{d}}}, {{{w0},{w1},{w2},{w3}}}, {{{x},{y}}}, {{{v0},{v1},{v2},{v3}}};",
         a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
         w0=in(reg32)w[0],w1=in(reg32)w[1],w2=in(reg32)w[2],w3=in(reg32)w[3],
         x=in(reg32)x, y=in(reg32)y, v0=in(reg32)acc[0],v1=in(reg32)acc[1],v2=in(reg32)acc[2],v3=in(reg32)acc[3],options(nomem,nostack));
    [a, b, c, d]
}

#[inline(always)]
unsafe fn mul(a: f32, b: f32) -> f32 {
    let c: f32;
    asm!("mul.rn.f32 {c}, {a}, {b};",c=out(reg32)c,a=in(reg32)a,b=in(reg32)b,options(nostack,nomem,pure));
    c
}

#[inline(always)]
unsafe fn add(a: f32, b: f32) -> f32 {
    let c: f32;
    asm!("add.rn.f32 {c}, {a}, {b};",c=out(reg32)c,a=in(reg32)a,b=in(reg32)b,options(nostack,nomem,pure));
    c
}

const V: u32 = 248320;
#[inline(always)]
unsafe fn shared<const N: usize>(
    w: *const u32,
    s: *const u32,
    x: *const u32,
    t: *const f32,
    norm: *const f32,
    bounds: *const f32,
    out: *mut f32,
    bound: *mut f32,
) {
    let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let tile = tid / 32;
    let lane = tid % 32;
    let col = lane % 4;
    let r = lane / 4;
    let row = tile * 16 + r;
    let mut values = [[0.0f32; 4]; N];
    let mut errors = [[0.0f32; 4]; N];
    for j in 0..16 {
        let mut acc = [[0i32; 4]; N];
        macro_rules! apply {
            ($k:literal) => {{
                let pos = 4 * j + $k;
                let p = (tile * 64 + pos) * 64 + lane;
                let lo = ld(w, p);
                let hi = ld(w, p + 32);
                let mask = 0xf0f0f0f0;
                // Move the low nibble up four bits. Both signed INT8
                // products include a factor of 16, cancelled by the scale.
                let weight = [(lo << 4) & mask, (hi << 4) & mask, lo & mask, hi & mask];
                each4!(N, u, {
                    let addr = (u as u32 * 8 + r) * 512 + pos * 8 + col;
                    acc[u] = mma(weight, ld(x, addr), ld(x, addr + 4), acc[u]);
                });
            }};
        }
        apply!(0);
        apply!(1);
        apply!(2);
        apply!(3);
        let p = (tile * 16 + j) * 16 + r;
        let h0 = ld(s, p);
        let h1 = ld(s, p + 8);
        // The lower BF16 stores the padded residual norm, the
        // upper BF16 stores the signed dequantization scale.
        let w0 = f32::from_bits(h0 & 0xffff0000);
        let w1 = f32::from_bits(h1 & 0xffff0000);
        let b0 = f32::from_bits(h0 << 16);
        let b1 = f32::from_bits(h1 << 16);
        each4!(N, u, {
            each4!(2, k, {
                let loc = (u as u32 * 8 + col * 2 + k as u32) * 32 + j * 2;
                let sx = ld(t, loc);
                let nx = ld(t, loc + 1);
                errors[u][k] = add(errors[u][k], mul(nx, b0));
                errors[u][k + 2] = add(errors[u][k + 2], mul(nx, b1));
                values[u][k] = add(values[u][k], mul(acc[u][k] as f32, mul(w0, sx)));
                values[u][k + 2] = add(values[u][k + 2], mul(acc[u][k + 2] as f32, mul(w1, sx)));
            });
        });
    }
    each4!(N, u, {
        each4!(4, k, {
            let slot = u as u32 * 8 + col * 2 + (k % 2) as u32;
            let y = row + 8 * (k / 2) as u32;
            let e = add(
                add(errors[u][k], mul(ld(norm, 2 * slot + 1), ld(bounds, y))),
                1.0e-10,
            );
            let offset = (slot * V + y) as usize;
            *out.add(offset) = values[u][k];
            *bound.add(offset) = e;
        });
    });
}

macro_rules! projection {
    ($name:ident,$n:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            w: *const u32,
            s: *const u32,
            x: *const u32,
            t: *const f32,
            norm: *const f32,
            bounds: *const f32,
            out: *mut f32,
            bound: *mut f32,
        ) {
            shared::<$n>(w, s, x, t, norm, bounds, out, bound);
        }
    };
}

projection!(screen16, 2);
projection!(screen32, 4);
