//! FP32 unit-lower-triangular solve for the exact 64x128 Gated DeltaNet
//! chunks. One CTA shares the system, one thread solves a full column.
//! Input is row-major. Output is column-major as required by the scan.
//!
//! The observed GB10 cuBLAS order first subtracts each previous block's
//! eight-term dot product. Inside the diagonal block it feeds the right
//! hand side directly to the chain of FMAs with a negated coefficient.
//! The distinction matters even for signed zero.
use super::tiles::*;
use core::arch::{asm, nvptx::*};
// Complete unrolling keeps all 64 solved rows
// in registers. Each body has a separate scope for the index.
macro_rules! lanes {
    ($idx:ident,$body:block, $($value:expr),+) => {
        $({ let $idx:usize=$value; $body })+
    };
}
macro_rules! e2 {
    ($i:ident,$body:block) => {
        lanes!($i, $body, 0, 1)
    };
}
macro_rules! e4 {
    ($i:ident,$body:block) => {
        lanes!($i, $body, 0, 1, 2, 3)
    };
}
macro_rules! e8 {
    ($i:ident,$body:block) => {
        lanes!($i, $body, 0, 1, 2, 3, 4, 5, 6, 7)
    };
}

pub(super) use e8;
pub(super) use lanes;

#[no_mangle]
pub unsafe extern "ptx-kernel" fn solve(a: *const u32, b: *const f32, out: *mut u32) {
    let sm: u32;
    asm!("{{.shared .align 16 .b8 scratch[16384];mov.u32 {p},scratch;}}",p=out(reg32)sm,options(nostack));
    let block = _block_idx_x();
    let tid = _thread_idx_x();
    for i in 0..8 {
        let j = (i * 128 + tid) * 4;
        let x = global(a, block * 4096 + j);
        store4(sm + 4 * j, x);
    }
    let rhs = b.add((block * 8192 + tid) as usize);
    let mut y = [0.0f32; 64];
    e8!(g, {
        e8!(r, {
            let i = g * 8 + r;
            y[i] = *rhs.add(i * 128);
        });
    });
    barrier();

    columns::<false>(sm, sm, block, tid, y, out);
}

// The fused launch runs the same two independent solves in one CTA.
// Use a shared coefficient matrix but separate transpose scratch (4 or
// 16 KiB per RHS). All lanes must take the same sequence of barriers.
#[inline(always)]
pub(super) unsafe fn columns<const PANELS: bool>(
    sm: u32,
    scratch: u32,
    block: u32,
    tid: u32,
    mut y: [f32; 64],
    out: *mut u32,
) {
    e8!(g, {
        e8!(r, {
            let i = g * 8 + r;
            let mut acc = y[i];
            e8!(h, {
                if h < g {
                    let mut dot = 0.0f32;
                    e2!(p, {
                        let x = recv(sm + 4 * (i * 64 + h * 8 + p * 4) as u32);
                        e4!(j, {
                            dot = fma(x[j], y[h * 8 + p * 4 + j], dot);
                        });
                    });
                    acc -= dot;
                }
            });
            e2!(p, {
                if r > p * 4 {
                    let x = recv(sm + 4 * (i * 64 + g * 8 + p * 4) as u32);
                    e4!(j, {
                        if r > p * 4 + j {
                            acc = fma(-x[j], y[g * 8 + p * 4 + j], acc);
                        }
                    });
                }
            });
            y[i] = acc;
        });
    });
    if PANELS {
        // Groups of 8x128, preserving column-major output. Swap two
        // four-word vectors every four lanes so each 128-byte transaction
        // visits all banks. Both RHSs reuse the same barrier sequence.
        const T: usize = 4;
        e8!(g, {
            if g % T == 0 {
                barrier();
            }
            let sh = scratch + (g % T) as u32 * 4096;
            e2!(h, {
                let i = g * 8 + h * 4;
                let slot = (h as u32 * 4) ^ (tid & 4);
                store4(
                    sh + 4 * (tid * 8 + slot),
                    [y[i], y[i + 1], y[i + 2], y[i + 3]].map(f32::to_bits),
                );
            });
            if (g + 1) % T == 0 {
                barrier();
                e4!(q, {
                    let sh = scratch + q as u32 * 4096;
                    e2!(part, {
                        let j = part as u32 * 128 + tid;
                        let r = j / 2;
                        let u = (j % 2) * 4;
                        let vals = recv(sh + 4 * (r * 8 + (u ^ (r & 4))));
                        save(
                            out,
                            block * 8192 + r * 64 + (g + 1 + q - T) as u32 * 8 + u,
                            vals,
                        );
                    });
                });
            }
        });
    } else {
        // Swizzled 8x128 transpose.
        let sm = scratch;
        // Each thread stores two four-element vectors per panel.
        barrier();
        e8!(g, {
            e8!(i, {
                let j = g * 8 + i;
                st(
                    sm + 4 * (tid * 8 + (i as u32 ^ (tid / 4 % 8))),
                    y[j].to_bits(),
                );
            });
            barrier();
            e2!(i, {
                let j = i as u32 * 128 + tid;
                let r = j / 2;
                let u = (j % 2) * 4;
                let mut vals = [0.0f32; 4];
                e4!(i2, {
                    vals[i2] =
                        f32::from_bits(ld(sm + 4 * (r * 8 + ((u + i2 as u32) ^ (r / 4 % 8)))));
                });
                save(out, block * 8192 + r * 64 + g as u32 * 8 + u, vals);
            });
            barrier();
        });
    }
}
