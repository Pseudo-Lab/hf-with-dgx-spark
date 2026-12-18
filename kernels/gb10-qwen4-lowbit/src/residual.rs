//! Inject an update into four residual streams and compute the next group norm.
//! One warp reduces each 2048-wide group. Match the ATen FP32 four-lane order.
//!
//! SAFETY: n blocks of 128 threads for n tokens. Read x[n,8192],
//! y[n,2048], f[n,4], weight[8192]. The two disjoint [n,8192] output
//! arrays are freshly allocated. All arrays are contiguous BF16 on the
//! launch device. x, y, weight and both outputs are 8-byte aligned.
use core::arch::{asm, nvptx::*};
type Pair = [u32; 2];
#[inline(always)]
unsafe fn plus(a: f32, b: f32) -> f32 {
    let y: f32;
    asm!("add.rn.f32 {y},{a},{b};",y=out(reg32)y,a=in(reg32)a,b=in(reg32)b,options(nostack,nomem,pure));
    y
}
#[inline(always)]
unsafe fn times(a: f32, b: f32) -> f32 {
    let y: f32;
    asm!("mul.rn.f32 {y},{a},{b};",y=out(reg32)y,a=in(reg32)a,b=in(reg32)b,options(nostack,nomem,pure));
    y
}

#[inline(always)]
unsafe fn bf(a: u32, w: u32, v: u32) -> u32 {
    let y: u32;
    asm!("{{ .reg .b32 x; mul.rn.bf16x2 x,{w},{v}; add.rn.bf16x2 {o},{a},x; }}",o=out(reg32)y,a=in(reg32)a,w=in(reg32)w,v=in(reg32)v,options(nomem,nostack,pure));
    y
}
#[inline(always)]
unsafe fn load(src: *const u16, i: u32) -> Pair {
    let a: u32;
    let b: u32;
    asm!("ld.global.v2.u32 {{{a},{b}}},[{p}];",p=in(reg64)src.add(i as usize),a=out(reg32)a,b=out(reg32)b,options(nostack,readonly,pure));
    [a, b]
}
#[inline(always)]
unsafe fn store(dst: *mut u16, i: u32, x: Pair) {
    asm!("st.global.v2.u32 [{p}],{{{a},{b}}};",p=in(reg64)dst.add(i as usize),a=in(reg32)x[0],b=in(reg32)x[1],options(nostack));
}
#[inline(always)]
fn expand(x: Pair) -> [f32; 4] {
    [x[0] << 16, x[0] & 0xffff0000, x[1] << 16, x[1] & 0xffff0000].map(f32::from_bits)
}
#[inline(always)]
unsafe fn pack(a: f32, b: f32) -> u32 {
    let y: u32;
    asm!("cvt.rn.bf16x2.f32 {c},{b},{a};",c=out(reg32)y,a=in(reg32)a,b=in(reg32)b,options(nomem,nostack,pure));
    y
}
#[inline(always)]
unsafe fn shuffle<const D: u32>(x: f32) -> f32 {
    let y: f32;
    asm!("shfl.sync.bfly.b32 {y},{x},{d},31,0xffffffff;",y=out(reg32)y,x=in(reg32)x,d=const D,options(nostack));
    y
}
#[inline(always)]
unsafe fn inverse(a: [f32; 4]) -> f32 {
    let s = plus(plus(plus(a[0], a[1]), a[2]), a[3]);
    warp_inverse(s)
}
#[inline(always)]
unsafe fn warp_inverse(s: f32) -> f32 {
    let s = plus(s, shuffle::<16>(s));
    let s = plus(s, shuffle::<8>(s));
    let s = plus(s, shuffle::<4>(s));
    let s = plus(s, shuffle::<2>(s));
    let s = plus(s, shuffle::<1>(s));
    let inv: f32;
    asm!("rsqrt.approx.f32 {y},{x};",y=out(reg32)inv,x=in(reg32)plus(times(s,1.0/2048.0),1.0e-6),options(nostack,nomem,pure));
    inv
}
#[inline(always)]
unsafe fn scaled(x: Pair, w: Pair, r: f32) -> Pair {
    let v = expand(x);
    let f = expand(w);
    let a = times(times(v[0], r), plus(f[0], 1.0));
    let b = times(times(v[1], r), plus(f[1], 1.0));
    let c = times(times(v[2], r), plus(f[2], 1.0));
    let d = times(times(v[3], r), plus(f[3], 1.0));
    [pack(a, b), pack(c, d)]
}

// Keep the two 16-element arrays in registers, including under LTO.
macro_rules! unroll {
    ($i:ident,$body:block,$($j:literal),+) => { $({let $i:usize=$j; $body})+ };
}
macro_rules! columns {
    ($i:ident,$body:block) => {
        unroll!($i, $body, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    };
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn residual_norm(
    x: *const u16,
    y: *const u16,
    f: *const u16,
    weight: *const u16,
    out: *mut u16,
    norm: *mut u16,
) {
    let t = _thread_idx_x();
    let row = _block_idx_x() * 4 + t / 32;
    let offset = (t % 32) * 4;
    let factor = (*f.add(row as usize) as u32) * 0x10001;
    let mut weights = [[0u32; 2]; 16];
    let mut h = [[0u32; 2]; 16];
    let mut total = [0.0f32; 4];
    columns!(i, {
        let j = row * 2048 + offset + (i as u32) * 128;
        let k = (row / 4) * 2048 + offset + (i as u32) * 128;
        let a = load(x, j);
        let b = load(y, k);
        let z = [bf(a[0], factor, b[0]), bf(a[1], factor, b[1])];
        h[i] = z;
        let v = expand(z);
        for m in 0..4 {
            total[m] = plus(total[m], times(v[m], v[m]));
        }
        weights[i] = load(weight, j % 8192);
        store(out, j, z);
    });
    let r = inverse(total);
    columns!(i, {
        let j = row * 2048 + offset + (i as u32) * 128;
        let w = weights[i];
        store(norm, j, scaled(h[i], w, r));
    });
}

// The verifier above reduces a long prompt. During independent decode,
// every sequence has just four 2048-wide groups. ATen uses 128 lanes in
// that shape. Combining a longer prompt would change the order of sums.
#[inline(always)]
unsafe fn inject(a: u32, w: u16, y: u32) -> u32 {
    let out: u32;
    // Keep signed zero through the exact FP32 multiply, round that product
    // to BF16 before adding it, and round the addition to BF16 as well.
    asm!("{{ .reg .b32 p,q,h;",
         "fma.rn.f32.bf16 p,{w},{lo},0f80000000;",
         "fma.rn.f32.bf16 q,{w},{hi},0f80000000;",
         "cvt.rn.bf16x2.f32 h,q,p;add.rn.bf16x2 {out},{a},h; }}",
         out=out(reg32)out,a=in(reg32)a,w=in(reg16)w,
         lo=in(reg16)y as u16,hi=in(reg16)(y>>16)as u16,options(nomem,nostack,pure));
    out
}

#[inline(always)]
unsafe fn read_partial(ptr: u32) -> f32 {
    let v: f32;
    asm!("ld.shared.f32 {v},[{ptr}];",v=out(reg32)v,ptr=in(reg32)ptr,options(readonly,nostack));
    v
}

// SAFETY: four 128-thread blocks per request, one per group. The
// operands have the same layout and alignment as residual_norm. The
// two independent contiguous outputs are owned by the calling stream.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn residual_decode(
    x: *const u16,
    y: *const u16,
    f: *const u16,
    weight: *const u16,
    out: *mut u16,
    norm: *mut u16,
) {
    let t = _thread_idx_x();
    let row = _block_idx_x();
    let factor = *f.add(row as usize);
    let mut weights = [[0u32; 2]; 4];
    let mut values = [[0u32; 2]; 4];
    let mut total = [0.0f32; 4];
    unroll!(
        i,
        {
            let off = t * 4 + i as u32 * 512;
            let j = row * 2048 + off;
            let a = load(x, j);
            let b = load(y, row / 4 * 2048 + off);
            let z = [inject(a[0], factor, b[0]), inject(a[1], factor, b[1])];
            values[i] = z;
            let v = expand(z);
            for k in 0..4 {
                total[k] = plus(total[k], times(v[k], v[k]));
            }
            weights[i] = load(weight, j % 8192);
            store(out, j, z);
        },
        0,
        1,
        2,
        3
    );
    let part = plus(plus(plus(total[0], total[1]), total[2]), total[3]);
    let p: u32;
    asm!("{{ .shared .align 16 .b8 partials[512]; mov.u32 {p},partials; }}",
        p=out(reg32)p,options(nostack));
    asm!("st.shared.f32 [{ptr}],{v};bar.sync 0;",ptr=in(reg32)(p+4*t),v=in(reg32)part,options(nostack));
    // All warps reconstruct the same 64 and 32 offsets, then use
    // the standard five reductions without another block barrier.
    let q = p + 4 * (t % 32);
    let s = plus(
        plus(read_partial(q), read_partial(q + 256)),
        plus(read_partial(q + 128), read_partial(q + 384)),
    );
    let r = warp_inverse(s);
    unroll!(
        i,
        {
            let j = row * 2048 + t * 4 + i as u32 * 512;
            store(norm, j, scaled(values[i], weights[i], r));
        },
        0,
        1,
        2,
        3
    );
}
