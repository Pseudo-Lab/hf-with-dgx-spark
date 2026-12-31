//! GB10 verifier prefill. The input is the original BF16 activation,
//! and the permutation comes directly from sorting the eight route IDs.
//! No caller-supplied permutation or destination pointer is accepted by
//! the high-level API. Global vectors are aligned by the tensor allocator.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch, stdarch_nvptx)]
use core::arch::{asm, nvptx::*};
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { trap() }
}

#[inline(always)]
unsafe fn ld<T: Copy>(p: *const T, i: u32) -> T {
    *p.add(i as usize)
}

mod bf16_panel;
mod byteproj;
mod choice;
mod delta;
mod dflux;
mod dual;
mod embeddings;
mod experts;
mod exponent;
mod exponent_stage;
mod gate_kv;
mod hc;
mod hc_tail;
mod hproj;
mod int8_panel;
mod lane_jobs;
mod linked_commit;
mod mapped_grams;
mod microscale;
mod mixed;
mod narrow_int8;
mod native_head;
mod pack_lossless;
mod narrow_bf;
mod paired_panel;
mod panel_fit;
mod parity;
mod ple;
mod ple_panel;
mod prefill;
mod preflight;
mod prompt_gate;
mod prompt_heads;
mod prompt_mix;
mod row_batch;
mod staged_prefill;
mod qkv;
mod refine;
mod residual;
mod reuse;
mod ring;
mod ring_pairs;
mod ranked_routes;
mod routes;
mod rows;
mod screen;
mod shared_down;
mod signed;
mod single_down;
mod survivor;
mod table_fit;
mod tiled;
mod tile_vectors;
mod w3;
#[inline(always)]
unsafe fn vector(p: *const u32, off: u32) -> [u32; 4] {
    let x: u32;
    let y: u32;
    let z: u32;
    let t: u32;
    asm!("ld.global.v4.u32 {{{x},{y},{z},{t}}}, [{addr}];",
 addr=in(reg64)p.add(off as usize),x=out(reg32)x,y=out(reg32)y,z=out(reg32)z,t=out(reg32)t,options(readonly,nostack));
    [x, y, z, t]
}
#[inline(always)]
unsafe fn save(p: *mut u32, off: u32, v: [u32; 4]) {
    asm!("st.global.v4.u32 [{addr}],{{{x},{y},{z},{t}}};",
 addr=in(reg64)p.add(off as usize),x=in(reg32)v[0],y=in(reg32)v[1],z=in(reg32)v[2],t=in(reg32)v[3],options(nostack));
}
#[inline(always)]
unsafe fn product(a: u32, b: u32) -> u32 {
    let c: u32;
    asm!("mul.rn.bf16x2 {c}, {a}, {b};",c=out(reg32)c,a=in(reg32)a,b=in(reg32)b,options(nostack,nomem,pure));
    c
}
#[inline(always)]
unsafe fn pack(a: f32, b: f32) -> u32 {
    let p: u32;
    asm!("cvt.rn.bf16x2.f32 {p}, {b}, {a};",p=out(reg32)p,a=in(reg32)a,b=in(reg32)b,options(nostack,nomem,pure));
    p
}
#[inline(always)]
unsafe fn term(y: *const u32, gate: *const u16, inv: *const u32, pos: u32, off: u32) -> [u32; 4] {
    let g = ld(gate, pos) as u32 * 65537;
    let a = vector(y, ld(inv, pos) * 1024 + off);
    let mut r = [0u32; 4];
    for j in 0..4 {
        r[j] = product(a[j], g);
    }
    r
}
// Keep the expert multiplication rounded in BF16. ATen reduces eight
// adjacent expert slots as ((0+4)+(1+5))+(2+6)+(3+7) in FP32. A positive
// zero accumulator also canonicalizes all-negative-zero products.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn mix(
    y: *const u32,
    gate: *const u16,
    inv: *const u32,
    out: *mut u32,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let row = t / 256;
    let offset = t % 256 * 4;
    let mut a = [0.0f32; 4];
    let mut b = [0.0f32; 4];
    for h in 0..4 {
        let v = term(y, gate, inv, row * 8 + h, offset);
        let w = term(y, gate, inv, row * 8 + h + 4, offset);
        for j in 0..4 {
            a[j] += f32::from_bits(v[j] << 16) + f32::from_bits(w[j] << 16);
            b[j] += f32::from_bits(v[j] & 0xffff0000) + f32::from_bits(w[j] & 0xffff0000);
        }
    }
    let mut r = [0u32; 4];
    for j in 0..4 {
        r[j] = pack(a[j], b[j]);
    }
    save(out, t * 4, r);
}
// Sort the input rows in one pass and record the inverse for mix().
// One thread per eight adjacent elements. Each route has one writer.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn fanout(
    x: *const u32,
    perm: *const u64,
    sorted: *mut u32,
    inv: *mut u32,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let row = t / 256;
    let id = ld(perm, row) as u32;
    let p = vector(x, (id / 8) * 1024 + t % 256 * 4);
    save(sorted, t * 4, p);
    if t % 256 == 0 {
        *inv.add(id as usize) = row;
    }
}
