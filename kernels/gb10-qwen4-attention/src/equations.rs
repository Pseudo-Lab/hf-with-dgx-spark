//! Fused preparation of two FP32 attention matrices for Gated DeltaNet.
//!
//! One block owns a 64-token chunk within one head. Each thread owns
//! two 4x4 fragments. Both dot products start at +0 and advance from
//! 0 to 127 with a single fused operation per term. The pointwise decay
//! multipliers are rounded separately, after the full reduction.
//!
//! Q, K and beta*K are private scratch buffers. A single thread reads
//! each vector once and publishes its original bits to shared memory
//! before overwriting the vector with its scaled version.
use core::arch::{asm, nvptx::*};

use super::tiles::*;

const PLANE: u32 = 64 * 32 * 4;

#[inline(always)]
unsafe fn decay(v: [f32; 4], factor: f32) -> [f32; 4] {
    v.map(|x| x * factor)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn equations(
    q: *mut u32,
    k: *mut u32,
    kb: *mut u32,
    mul_q: *const f32,
    mul_k: *const f32,
    pair: *const u32,
    system: *mut u32,
    intra: *mut u32,
) {
    let sm: u32;
    asm!("{{.shared .align 16 .b8 tiles[24576];mov.u32 {p},tiles;}}",p=out(reg32)sm,options(nostack));
    let block = _block_idx_x();
    let tid = _thread_idx_x();
    let row = tid / 8;
    let offset = (tid % 8) * 4;
    let rx = tid / 16 * 4;
    let cx = tid % 16 * 4;
    let mut sys = [[0.0f32; 4]; 4];
    let mut out = [[0.0f32; 4]; 4];
    for panel in 0..4 {
        for band in 0..2 {
            let r = row + band * 32;
            let idx = (block * 64 + r) * 128 + panel * 32 + offset;
            let a = get4(q, idx);
            let b = get4(k, idx);
            let c = get4(kb, idx);
            let l = *mul_q.add((block * 64 + r) as usize);
            let s = *mul_k.add((block * 64 + r) as usize);
            // Transpose 32 columns and permute rows in groups of four
            // so adjacent vector writes land in separate banks.
            let p = sm + 4 * (offset * 64 + (r ^ offset));
            for lane in 0..4 {
                let at = p + lane as u32 * 256;
                st(at, a[lane].to_bits());
                st(at + PLANE, b[lane].to_bits());
                st(at + 2 * PLANE, c[lane].to_bits());
            }
            save(q, idx, decay(a, l));
            save(k, idx, decay(b, s));
            save(kb, idx, decay(c, l));
        }
        barrier();
        for stripe in 0..4 {
            macro_rules! apply { ($($lane:literal),*) => { $({
                let u=stripe*8+$lane;
                let mask=u/4*4;
                let base=sm+u*256;
                let a=recv(base+4*(rx^mask));
                let b=recv(base+PLANE+4*(cx^mask));
                let c=recv(base+2*PLANE+4*(rx^mask));
                for i in 0..4 {
                    for j in 0..4{
                        out[i][j]=fma(a[i],b[j],out[i][j]);
                        sys[i][j]=fma(c[i],b[j],sys[i][j]);
                    }
                }
            })* }; }
            apply!(0, 1, 2, 3, 4, 5, 6, 7);
        }
        barrier();
    }
    for i in 0..4 {
        let at = (block * 64 + rx + i as u32) * 64 + cx;
        let w = get4(pair, at);
        for j in 0..4 {
            sys[i][j] *= w[j];
            out[i][j] *= w[j];
        }
        save(system, at, sys[i]);
        save(intra, at, out[i]);
    }
}
