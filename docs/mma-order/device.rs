#![no_std]
#![feature(abi_ptx, asm_experimental_arch, stdarch_nvptx)]
use core::arch::{asm, nvptx::*};
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { trap() }
}

#[inline(always)]
unsafe fn mma8(a: u32, b: u32, c: u32, s: [f32; 4]) -> [f32; 4] {
    let x: f32;
    let y: f32;
    let z: f32;
    let w: f32;
    asm!("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {{{x},{y},{z},{w}}},{{{a},{b}}},{{{c}}},{{{l},{m},{n},{o}}};",
        x=out(reg32)x,y=out(reg32)y,z=out(reg32)z,w=out(reg32)w,a=in(reg32)a,b=in(reg32)b,c=in(reg32)c,l=in(reg32)s[0],m=in(reg32)s[1],n=in(reg32)s[2],o=in(reg32)s[3],options(nostack,nomem,pure));
    [x, y, z, w]
}

#[inline(always)]
unsafe fn wide(a: [u32; 2], b: [u32; 2], c: [u32; 2], s: [f32; 4]) -> [f32; 4] {
    let x: f32;
    let y: f32;
    let z: f32;
    let w: f32;
    asm!("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
            {{{x},{y},{z},{w}}},{{{p},{q},{r},{t}}},{{{u},{v}}},{{{l},{m},{n},{o}}};",
            x=out(reg32)x,y=out(reg32)y,z=out(reg32)z,w=out(reg32)w,
            p=in(reg32)a[0],q=in(reg32)b[0],r=in(reg32)a[1],t=in(reg32)b[1],
            u=in(reg32)c[0],v=in(reg32)c[1],
            l=in(reg32)s[0],m=in(reg32)s[1],n=in(reg32)s[2],o=in(reg32)s[3],options(nostack,nomem,pure));
    [x, y, z, w]
}

/// Multiply one 16×16 by a 16×8 per warp. Compare two K=8 operations
/// with one K=16. Also swap the two panels in both multiplicands.
///
/// # Safety
/// Launch 32 threads per block with one block per matrix. Each block
/// requires 256 BF16 entries of row-major A, 128 of column-major B,
/// and 128 FP32 entries of row-major C. The three row-major outputs
/// are disjoint 128-element FP32 matrices. All buffers are 4-byte aligned.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn compare(
    left: *const u32,
    right: *const u32,
    prior: *const f32,
    short: *mut f32,
    long: *mut f32,
    swapped: *mut f32,
) {
    let warp = _block_idx_x() as usize;
    let lane = _thread_idx_x() as usize;
    let group = lane / 4;
    let pair = lane % 4;
    // Each lane takes two adjacent BF16s from both halves of K.
    let a = left.add(warp * 128 + group * 8 + pair);
    let b = right.add(warp * 64 + group * 8 + pair);
    let u = [*a, *a.add(4)];
    let v = [*a.add(64), *a.add(68)];
    let w = [*b, *b.add(4)];
    let base = warp * 128 + group * 8 + pair * 2;
    let index = [base, base + 1, base + 64, base + 65];
    let c = index.map(|i| *prior.add(i));
    let first = mma8(u[0], v[0], w[0], c);
    let second = mma8(u[1], v[1], w[1], first);
    let forward = wide(u, v, w, c);
    let reverse = wide([u[1], u[0]], [v[1], v[0]], [w[1], w[0]], c);
    for j in 0..4 {
        *short.add(index[j]) = second[j];
        *long.add(index[j]) = forward[j];
        *swapped.add(index[j]) = reverse[j];
    }
}
