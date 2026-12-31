//! Candidate bounds for a lane-interleaved affine W4g32 head. The integer
//! tensor core reads the target's actual nibbles. No second codebook.
//! The grouped column products and the two norm bounds are computed by
//! native_head.py. All survivors are still recomputed by vocab4_score.
//!
//! SAFETY: use 15520 warps. The head [97,2560,2048] has FP16 scales/bias
//! per 32 and aligned u32 words. For a panel of D=2,4,8 input rows, i has
//! 97*64*D*8 words and t has 97*64*D*2 floats. One pair of FP32 norms
//! per input per tile, one per target row. The two D*248320 outputs must
//! be disjoint. Python pads inactive rows before calling these entries.

use super::{
    ld,
    rows::{each2, scale16},
    vector,
};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn mma(w: [u32; 4], x: u32, y: u32) -> [i32; 4] {
    let a: i32;
    let b: i32;
    let c: i32;
    let d: i32;
    asm!("{{.reg .b32 z;mov.b32 z,0;",
         "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32",
         "{{{a},{b},{c},{d}}},{{{p},{q},{r},{s}}},{{{x},{y}}},{{z,z,z,z}};}}",
         a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
         p=in(reg32)w[0],q=in(reg32)w[1],r=in(reg32)w[2],s=in(reg32)w[3],
         x=in(reg32)x,y=in(reg32)y,options(nomem,nostack));
    [a, b, c, d]
}

#[inline(always)]
unsafe fn bytes(a: u32, b: u32, mask: u32) -> u32 {
    let result: u32;
    asm!("prmt.b32 {p},{a},{b},{m};",p=out(reg32)result,a=in(reg32)a,b=in(reg32)b,m=in(reg32)mask,options(pure,nomem,nostack));
    result
}

// Transpose four lanes of packed W4 to two 32-column MMA subgroups.
// A byte contains codes at k and k+16. The low byte plane of the
// transposed array corresponds to the first of those columns.
#[inline(always)]
unsafe fn slices(v: [u32; 4], mask: u32) -> [u32; 2] {
    let p = bytes(v[0], v[1], mask);
    let q = bytes(v[2], v[3], mask);
    [bytes(p, q, 0x5410), bytes(p, q, 0x7632)]
}

#[inline(always)]
unsafe fn fma(a: f32, b: f32, c: f32) -> f32 {
    let d: f32;
    asm!("fma.rn.f32 {d},{a},{b},{c};",d=out(reg32)d,a=in(reg32)a,b=in(reg32)b,c=in(reg32)c,options(pure,nomem,nostack));
    d
}

#[inline(always)]
unsafe fn project<const D: u32>(
    w: *const u32,
    s: *const u16,
    b: *const u16,
    i: *const u32,
    t: *const f32,
    norm: *const f32,
    radius: *const f32,
    est: *mut f32,
    err: *mut f32,
) {
    let id = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let tile = id / 32;
    let bank = tile / 160;
    let r = (id / 4) % 8;
    let c = id % 4;
    let slot = r % D;
    let mut acc = [0.0f32; 4];
    for step in 0..16 {
        let base = (tile * 16 + step) * 256 + r * 16 + c * 4;
        let lo = vector(w, base);
        let hi = vector(w, base + 128);
        each2!(2, j, {
            let gather = if j == 0 { 0x5140 } else { 0x7362 };
            let first = slices(lo, gather);
            let second = slices(hi, gather);
            each2!(2, k, {
                let g = step * 4 + (j * 2 + k) as u32;
                let entry = (bank * 64 + g) * D;
                let xp = (entry + slot) * 8 + c;
                let mask = 0xf0f0f0f0;
                let words = [
                    (first[k] << 4) & mask,
                    (second[k] << 4) & mask,
                    first[k] & mask,
                    second[k] & mask,
                ];
                let dot = mma(words, ld(i, xp), ld(i, xp + 4));
                // All lanes execute every MMA. Extra output columns use
                // duplicate input rows and are discarded only at the store.
                {
                    let meta = (tile * 64 + g) * 16 + r;
                    let s0 = scale16(ld(s, meta));
                    let s1 = scale16(ld(s, meta + 8));
                    let b0 = scale16(ld(b, meta));
                    let b1 = scale16(ld(b, meta + 8));
                    each2!(2, p, {
                        let q = (entry + (c * 2 + p as u32) % D) * 2;
                        let scale = ld(t, q);
                        let bias = ld(t, q + 1);
                        let left = fma(b0, bias, acc[p]);
                        let right = fma(b1, bias, acc[p + 2]);
                        acc[p] = fma(s0, dot[p] as f32 * scale, left);
                        acc[p + 2] = fma(s1, dot[p + 2] as f32 * scale, right);
                    });
                }
            });
        });
    }
    if c * 2 < D {
        each2!(2, p, {
            let pos = c * 2 + p as u32;
            let x = ld(norm, (bank * D + pos) * 2);
            let z = ld(norm, (bank * D + pos) * 2 + 1);
            each2!(2, q, {
                let row = tile * 16 + r + 8 * q as u32;
                let dest = pos * 248320 + row;
                let a = ld(radius, row * 2);
                let b = ld(radius, row * 2 + 1);
                *est.add(dest as usize) = acc[p + 2 * q];
                *err.add(dest as usize) = fma(a, x, fma(b, z, 1e-10f32));
            });
        });
    }
}

macro_rules! native {
    ($name:ident,$d:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            w: *const u32,
            s: *const u16,
            b: *const u16,
            i: *const u32,
            t: *const f32,
            norm: *const f32,
            radius: *const f32,
            est: *mut f32,
            err: *mut f32,
        ) {
            project::<$d>(w, s, b, i, t, norm, radius, est, err)
        }
    };
}
native!(native_head2, 2);
native!(native_head4, 4);
native!(native_head8, 8);
