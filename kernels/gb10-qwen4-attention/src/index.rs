//! Dot products for one to sixteen index queries against the ranked KV cache.
//!
//! Each 4-lane team owns one key. The team's lanes hold residues 0..3,
//! 4..7, 8..11, 12..15. Each residue receives 8 products in increasing
//! column order. After a shared-memory transpose a lane owns one dot and
//! adds all 16 partials sequentially. The pinned single-query FP32 GEMM
//! differs from a transposed GEMM, a warp tree or tensor core reduction.

use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn four(p: *const u32, index: u32) -> [f32; 4] {
    // Two BF16 values per word. The launcher checks 8-byte base alignment.
    let a: u32;
    let b: u32;
    asm!("ld.global.v2.u32 {{{a},{b}}},[{p}];",
        a=out(reg32)a, b=out(reg32)b, p=in(reg64)p.add(index as usize),
        options(readonly, nostack));
    [a << 16, a & 0xffff0000, b << 16, b & 0xffff0000].map(f32::from_bits)
}

#[inline(always)]
unsafe fn advance<const H: usize>(
    q: *const u32,
    k: *const u32,
    head: u32,
    key: u32,
    off: u32,
    a: &mut [[f32; 4]; H],
) {
    let x = four(k, key * 64 + off);
    for h in 0..H {
        let y = four(q, (head + h as u32) * 64 + off);
        for j in 0..4 {
            let s: f32;
            asm!("fma.rn.f32 {s}, {x}, {y}, {p};",
                s=out(reg32)s,x=in(reg32)x[j],y=in(reg32)y[j],p=in(reg32)a[h][j],
                options(pure,nomem,nostack));
            a[h][j] = s;
        }
    }
}

#[inline(always)]
unsafe fn dot<const H: usize>(q: *const u32, k: *const u32, out: *mut f32) {
    let t = _thread_idx_x();
    let threads = _block_dim_x();
    let width = _grid_dim_x() * (threads / 4);
    let r = t % 4;
    let row = t / 4;
    let key = _block_idx_x() * (threads / 4) + row;
    let head = _block_idx_y() * H as u32;
    let mut a = [[0.0f32; 4]; H];
    // Eight steps in the same order as the 16-way interleaved reference.
    macro_rules! steps {
        ($($step:literal),*)=>{$(advance::<H>(q,k,head,key,8*$step+2*r,&mut a);)*}
    }
    steps!(0, 1, 2, 3, 4, 5, 6, 7);

    // A 4 x 4 transpose per key and quartet of heads. XOR the lane
    // with the low head bits so the four vector loads use distinct banks.
    // 16 bytes per vector x (256 threads x 4 or 128 threads x 8 heads).
    let base: u32;
    asm!("{{.shared .align 16 .b8 pool[16384]; mov.u32 {p},pool;}}",
         p=out(reg32)base,options(nostack));
    for h in 0..H {
        let p = base + 16 * (h as u32 * threads + row * 4 + (r ^ (h as u32 % 4)));
        let [a, b, c, d] = a[h];
        asm!("st.shared.v4.f32 [{p}],{{{a},{b},{c},{d}}};",
            p=in(reg32)p,a=in(reg32)a,b=in(reg32)b,c=in(reg32)c,d=in(reg32)d,
            options(nostack));
    }
    super::sync();
    for block in 0..(H / 4) {
        let h = r + block as u32 * 4;
        let mut sum = 0.0f32;
        for s in 0..4 {
            let p = base + 16 * (h * threads + row * 4 + (r ^ s));
            let a: f32;
            let b: f32;
            let c: f32;
            let d: f32;
            asm!("ld.shared.v4.f32 {{{a},{b},{c},{d}}},[{p}];",
                p=in(reg32)p,a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
                options(nostack));
            sum = (((sum + a) + b) + c) + d;
        }
        *out.add(((head + h) * width + key) as usize) = sum;
    }
}

/// 256 threads, 64 groups, one four-head query per CTA.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn index4(q: *const u32, k: *const u32, out: *mut f32) {
    dot::<4>(q, k, out)
}

/// 128 threads, 32 groups, two four-head queries per CTA.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn index8(q: *const u32, k: *const u32, out: *mut f32) {
    dot::<8>(q, k, out)
}
