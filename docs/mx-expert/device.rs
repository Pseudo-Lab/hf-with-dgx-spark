//! Research kernel for two contiguous BF16 projections of an isolated Qwen 4
//! MoE expert. Target sm_121a with block-scaled m16n8k64. See README.md for
//! the signed E2M1 codebooks, byte layout and full host launch contract.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch, stdarch_nvptx)]
use core::arch::{asm, nvptx::*};
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { trap() }
}

#[inline(always)]
unsafe fn dot<const B: u32>(a: [u32; 4], b: [u32; 2], sa: u32, sb: u32, c: [f32; 4]) -> [f32; 4] {
    let x: f32;
    let y: f32;
    let z: f32;
    let w: f32;
    asm!("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0
     {{{x},{y},{z},{w}}},{{{a},{b},{c},{d}}},{{{e},{f}}},
     {{{g},{h},{i},{j}}},{p},{{0,0}},{q},{{0,{select}}};",
     x=out(reg32)x,y=out(reg32)y,z=out(reg32)z,w=out(reg32)w,
     a=in(reg32)a[0],b=in(reg32)a[1],c=in(reg32)a[2],d=in(reg32)a[3],
     e=in(reg32)b[0],f=in(reg32)b[1],g=in(reg32)c[0],h=in(reg32)c[1],i=in(reg32)c[2],j=in(reg32)c[3],
     select=const B,p=in(reg32)sa,q=in(reg32)sb,options(nostack,nomem,pure));
    [x, y, z, w]
}

// In each group of eight K values, use the parity of the sign and the
// low digit. Four such checks in the same lane encode an exponent. Their
// orientation deliberately gives this lane the scale selected by the MMA.
#[inline(always)]
unsafe fn chunk<const BITS: u32>(ptr: *const u32) -> ([u32; 4], u32) {
    let x = *ptr;
    let y = *ptr.add(32);
    let z = *ptr.add(64);
    let m = 0x11111111;
    let raw = if BITS == 3 {
        let w = ((x & m) << 1) | ((y & m) << 2) | ((z & m) << 3);
        [x, y, z, w]
    } else {
        [x, y, z, *ptr.add(96)]
    };
    let mut e = 112u32;
    let mask = if BITS == 3 { 0xaaaaaaaa } else { 0x99999999 };
    for q in 0..4 {
        e |= ((raw[q] & mask).count_ones() & 1) << q;
    }
    if BITS == 4 {
        return (raw, e);
    }
    let result = raw.map(|w| {
        let u = (w >> 1) & m;
        let v = (w >> 2) & m;
        // Magnitude indices 0,1,2,3 map to E2M1 codes 1,4,6,7.
        (w & 0x88888888) | ((u | v) << 2) | (v << 1) | (!(u ^ v) & m)
    });
    (result, e)
}

#[inline(always)]
unsafe fn project<const H: usize, const BITS: u32, const K: u32, const BF: bool>(
    a: *const u64,
    b: *const u32,
    s: *const u16,
    o: *mut u32,
) {
    let steps = K / 64;
    let n = if K == 2048 { 1024 } else { 2048 };
    let lane = _thread_idx_x() % 32;
    let bn = _block_idx_x() * 2 + _thread_idx_x() / 32;
    let bm = _block_idx_y();
    let gid = lane / 4;
    let pair = lane % 4;
    let mut c = [[[0.0f32; 4]; 4]; H];
    macro_rules! stage {
        ($j:expr) => {{
            let k = $j;
            let step = 32 * BITS;
            let p = b.add(((bn * steps + k) * 2 * step + lane) as usize);
            let (u, left) = chunk::<BITS>(p);
            let (v, right) = chunk::<BITS>(p.add(step as usize));
            let cols = left | (right << 8);
            for i in 0..H {
                let tile = (bm * H as u32 + i as u32) * steps + k;
                let t = a.add((tile * 64 + lane) as usize);
                let (lo, hi) = (*t, *t.add(32));
                let av = [lo as u32, hi as u32, (lo >> 32) as u32, (hi >> 32) as u32];
                let rows = *s.add((tile * 16 + gid + 8 * (pair & 1)) as usize) as u32;
                macro_rules! panel {
                    ($q:literal) => {
                        c[i][$q] = dot::<$q>(av, [u[$q], v[$q]], rows, cols, c[i][$q]);
                    };
                }
                panel!(0);
                panel!(1);
                panel!(2);
                panel!(3);
            }
        }};
    }
    let mut col = 0;
    let end: u32;
    // Limit full unrolling and register pressure.
    asm!("mov.u32 {z},{v};",z=out(reg32)end,v=const K/64,options(nostack,nomem));
    while col < end {
        stage!(col);
        stage!(col + 1);
        if H == 1 {
            stage!(col + 2);
            stage!(col + 3);
        }
        col += if H == 1 { 4 } else { 2 };
    }
    for i in 0..H {
        let row = (bm * H as u32 + i as u32) * 16 + gid;
        let column = bn * 32 + pair * 2;
        for q in 0..4 {
            let idx = (row * n + column + q as u32 * 8) as usize;
            let z = c[i][q];
            if BF {
                let y = o.add(idx / 2);
                *y = rounded(z[0], z[1]);
                *y.add((4 * n) as usize) = rounded(z[2], z[3]);
            } else {
                let y = (o as *mut f32).add(idx);
                *y = z[0];
                *y.add(1) = z[1];
                *y.add(8 * n as usize) = z[2];
                *y.add(8 * n as usize + 1) = z[3];
            }
        }
    }
}

macro_rules! kernel {
    ($name:ident,$height:literal,$bits:literal,$inner:literal,$bf:literal) => {
        /// # Safety
        /// Launch 64 threads, grid (N/64, M/(16*H)). M must be an exact
        /// multiple of 16*H. K=2048 implies N=1024, K=512 implies N=2048.
        /// Pass distinct contiguous A, B, A-scale and output buffers,
        /// laid out by the matching encoder as documented in README.md.
        /// Sizes in bytes are M*K/2, N*K*BITS/8, M*K/32, M*N*(2 or 4).
        /// No tail handling, aliasing, NaN, Inf, or arbitrary scale ranges.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            a: *const u64,
            b: *const u32,
            s: *const u16,
            o: *mut u32,
        ) {
            project::<$height, $bits, $inner, $bf>(a, b, s, o)
        }
    };
}
kernel!(up3_h1_bf, 1, 3, 2048, true);
kernel!(up3_h1_fp, 1, 3, 2048, false);
kernel!(up3_h4_bf, 4, 3, 2048, true);
kernel!(up3_h4_fp, 4, 3, 2048, false);
kernel!(up4_h1_bf, 1, 4, 2048, true);
kernel!(up4_h1_fp, 1, 4, 2048, false);
kernel!(up4_h4_bf, 4, 4, 2048, true);
kernel!(up4_h4_fp, 4, 4, 2048, false);
kernel!(down3_h1_bf, 1, 3, 512, true);
kernel!(down3_h1_fp, 1, 3, 512, false);
kernel!(down3_h4_bf, 4, 3, 512, true);
kernel!(down3_h4_fp, 4, 3, 512, false);
kernel!(down4_h1_bf, 1, 4, 512, true);
kernel!(down4_h1_fp, 1, 4, 512, false);
kernel!(down4_h4_bf, 4, 4, 512, true);
kernel!(down4_h4_fp, 4, 4, 512, false);
#[inline(always)]
unsafe fn rounded(a: f32, b: f32) -> u32 {
    let z: u32;
    asm!("cvt.rn.bf16x2.f32 {z},{b},{a};",a=in(reg32)a,b=in(reg32)b,z=out(reg32)z,options(nostack,nomem,pure));
    z
}

#[inline(always)]
unsafe fn read8(p: *const u32) -> [u32; 4] {
    let a: u32;
    let b: u32;
    let c: u32;
    let d: u32;
    asm!("ld.global.v4.u32 {{{a},{b},{c},{d}}}, [{ptr}];",
     ptr=in(reg64)p, a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
     options(nostack,readonly));
    [a, b, c, d]
}
#[inline(always)]
unsafe fn encode8(incoming: [u32; 4], e: u32) -> u32 {
    let s = (254 - e) * 0x00800080;
    let b: u32;
    asm!(
        "{{ .reg .b8 r<4>; .reg .b32 v<4>;
            mul.rn.bf16x2 v0,{u0},{s};
            mul.rn.bf16x2 v1,{u1},{s};
            mul.rn.bf16x2 v2,{u2},{s};
            mul.rn.bf16x2 v3,{u3},{s};
            cvt.rn.satfinite.e2m1x2.bf16x2 r0,v0;
            cvt.rn.satfinite.e2m1x2.bf16x2 r1,v1;
            cvt.rn.satfinite.e2m1x2.bf16x2 r2,v2;
            cvt.rn.satfinite.e2m1x2.bf16x2 r3,v3;
            mov.b32 {b},{{r0,r1,r2,r3}};
        }}",
        u0=in(reg32)incoming[0],u1=in(reg32)incoming[1],u2=in(reg32)incoming[2],u3=in(reg32)incoming[3],
        s=in(reg32)s,b=out(reg32)b,options(nostack,nomem,pure)
    );
    b
}
#[inline(always)]
unsafe fn rowmax(v: u32) -> u32 {
    let t: u32;
    asm!("redux.sync.max.u32 {d},{x},0xffffffff;",x=in(reg32)v,d=out(reg32)t,options(nostack,nomem));
    t
}
#[inline(always)]
unsafe fn perm(v: u32, delta: u32) -> u32 {
    let t: u32;
    asm!("shfl.sync.bfly.b32 {d},{x},{s},31,0xffffffff;",x=in(reg32)v,d=out(reg32)t,s=in(reg32)delta,options(nostack,nomem));
    t
}

#[inline(always)]
unsafe fn expand8(word: u32, e: u32, p: *mut u32) {
    let s = e * 0x00800080;
    asm!(
        "{{ .reg .b8 r<4>; .reg .b32 v<4>;
            mov.b32 {{r0,r1,r2,r3}},{b};
            cvt.rn.bf16x2.e2m1x2 v0,r0;
            cvt.rn.bf16x2.e2m1x2 v1,r1;
            cvt.rn.bf16x2.e2m1x2 v2,r2;
            cvt.rn.bf16x2.e2m1x2 v3,r3;
            mul.rn.bf16x2 v0,v0,{s};
            mul.rn.bf16x2 v1,v1,{s};
            mul.rn.bf16x2 v2,v2,{s};
            mul.rn.bf16x2 v3,v3,{s};
            st.global.v4.u32 [{dst}],{{v0,v1,v2,v3}};
        }}",
        s=in(reg32)s,b=in(reg32)word,dst=in(reg64)p,options(nostack)
    );
}

#[inline(always)]
unsafe fn activate(t: *const u16, g: u32, u: u32) -> u32 {
    let low = *t.add((g & 65535) as usize) as u32;
    let high = *t.add((g >> 16) as usize) as u32;
    let y: u32;
    asm!("mul.rn.bf16x2 {y},{a},{b};",a=in(reg32)(low|(high<<16)),b=in(reg32)u,y=out(reg32)y,options(nostack,nomem,pure));
    y
}

// For K=2048 one block covers one row. K=512 uses one warp per
// row. In both cases a thread reads two stripes of eight BF16s.
// Convert to nearest E2M1 with ties to even and finite saturation.
#[inline(always)]
unsafe fn encode<const K: u32, const FUSED: bool, const EXPAND: bool>(
    x: *const u32,
    o: *mut u32,
    s: *mut u8,
    t: *const u16,
) {
    let thread = _thread_idx_x();
    let lane = thread % 32;
    let width = K / 16;
    let row = if K == 512 {
        _block_idx_x() * 4 + thread / 32
    } else {
        _block_idx_x()
    };
    let group = if K == 512 { lane } else { thread };
    let mut val = [[0u32; 4]; 2];
    let mut peak = [0u32; 2];
    let mut high = 0u32;
    let stride = if FUSED { K } else { K / 2 };
    for j in 0..2 {
        let source = x.add((row * stride + 4 * (group + width * j as u32)) as usize);
        let mut z = read8(source);
        if FUSED {
            let right = read8(source.add((K / 2) as usize));
            for i in 0..4 {
                z[i] = activate(t, z[i], right[i]);
            }
        }
        val[j] = z;
        let mut p = 0u32;
        for b in z {
            let both = b & 0x7fff7fff;
            p = p.max(both & 65535).max(both >> 16);
        }
        p = p.max(perm(p, 2));
        p = p.max(perm(p, 1));
        // Power of two for this group of 32. Bias the mantissa
        // before extracting the exponent, independently of sign.
        let e = ((p + 47) >> 7).saturating_sub(2).min(156);
        peak[j] = e;
        high = high.max(e);
    }
    high = rowmax(high);
    if K == 2048 {
        let sm: u32;
        asm!("{{.shared .align 4 .b32 tops[4]; mov.u32 {sm},tops;}}",sm=out(reg32)sm,options(nostack));
        if lane == 0 {
            asm!("st.shared.u32 [{off}],{v};",off=in(reg32)(sm+(thread/32)*4),v=in(reg32)high,options(nostack));
        }
        asm!("bar.sync 0;", options(nostack));
        let h: u32;
        asm!("ld.shared.u32 {r},[{off}];",r=out(reg32)h,off=in(reg32)(sm+(lane%4)*4),options(nostack));
        high = rowmax(h);
    }
    let floor = high.max(100) - 3;
    for j in 0..2 {
        let i = group + width * j as u32;
        let e = peak[j].max(floor);
        let packed = encode8(val[j], e);
        if EXPAND {
            expand8(packed, e, o.add((row * (K / 2) + 4 * i) as usize));
        } else {
            let block = (row / 16) * (K / 64) + i / 8;
            let dst = (row % 16) * 8 + (i % 4) * 2 + (i / 4) % 2;
            *o.add((block * 128 + dst) as usize) = packed;
            if lane % 4 == 0 {
                *s.add((block * 32 + (row % 16) * 2 + (i / 4) % 2) as usize) = e as u8;
            }
        }
    }
}

macro_rules! activation {
    ($name:ident,$inner:literal,$fused:literal,$bf:literal) => {
        /// # Safety
        /// 128 threads. Grid M blocks for K=2048, M/4 for K=512.
        /// M must be a multiple of 16. Aligned, contiguous, distinct
        /// buffers. x is finite BF16 [M,K], or [M,2*K] when fused.
        /// Output is BF16 [M,K] if expanding, else packed M*K/2 bytes
        /// plus M*K/32 scale bytes. Fused needs all 65536 BF16 SiLU
        /// entries. Unused pointers are never dereferenced.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            o: *mut u32,
            s: *mut u8,
            t: *const u16,
        ) {
            encode::<$inner, $fused, $bf>(x, o, s, t)
        }
    };
}
activation!(encode_up, 2048, false, false);
activation!(encode_down, 512, false, false);
activation!(encode_gate, 512, true, false);
activation!(round_up, 2048, false, true);
activation!(round_down, 512, false, true);
activation!(round_gate, 512, true, true);
