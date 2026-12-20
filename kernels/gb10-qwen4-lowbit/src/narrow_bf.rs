//! Native BF16 x BF16, separate RN FP32 accumulators for narrow GB10 attention.
//! K and reduction tree match the one-token GEMV.
//! Interleave two positions for D=2,4 and eight for D=6,8.
//! SAFETY: caller allocates complete X and Y even when a verifier has a tail.
//! Exponent tiles are produced by the original 16x128 packer, unpaired,
//! unvectorized. Two channels per warp, no split-K, exactly M*16 threads.
use super::{
    exponent::Data,
    ld,
    paired_panel::mixed2,
    rows::{each, each2, each4, finish, finish8},
    vector,
};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn compute<
    const K: u32,
    const D: usize,
    const WIDE: bool,
    const NIB: bool,
    const PREFETCH: bool,
    const SCATTER: bool,
>(
    x: *const u32,
    main: Data,
    gate: Data,
    y: *mut u16,
) {
    let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let row = tid / 16;
    let (data, dst, r, m) = if K == 2048 && row >= 8192 {
        (gate, y.add(8192 * D), row - 8192, 4096)
    } else {
        (main, y, row, if K == 2048 { 8192 } else { 2048 })
    };
    let lane = tid % 32;
    let col = lane % 16;
    let mut acc = [0f32; 8];
    for tile in 0..K / 1024 {
        let g = r / 2 * (K / 1024) + tile;
        data.read::<false, false, NIB>(g, lane, WIDE, PREFETCH, |j, w| {
            each4!(4, b, {
                each2!(2, i, {
                    let q = tile * 1024 + j * 128 + 32 * b as u32 + 16 * i as u32 + col;
                    let weight = (w[b] >> (16 * i)) as u16;
                    let v = if D > 4 { vector(x, q * 4) } else { [0; 4] };
                    each4!(D / 2, p, {
                        let z = if D > 4 { v[p] } else { ld(x, q + p as u32 * K) };
                        (acc[2 * p], acc[2 * p + 1]) =
                            mixed2(z, weight, acc[2 * p], acc[2 * p + 1]);
                    });
                });
            });
        });
    }
    if SCATTER && D >= 6 {
        let v = finish8(acc, col);
        if col % 2 == 0 && col / 2 < D as u32 {
            *dst.add(((col / 2) * m + r) as usize) = v;
        }
    } else {
        each!(D, t, {
            let v = finish(acc[t]);
            // Write one value per half-warp. Keep the store predicated so
            // LLVM cannot clone the next full-warp reduction across a branch.
            asm!("{{ .reg .pred wr; setp.eq.u32 wr,{col},0;",
                "@wr st.global.b16 [{ptr}],{v}; }}",
                col=in(reg32)col,ptr=in(reg64)dst.add((t as u32*m+r) as usize),
                v=in(reg16)v,options(nostack));
        });
    }
}
macro_rules! narrow {
    ($name:ident,$k:literal,$d:literal,$wide:literal,$nib:literal,$pre:literal,$scat:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            low_z: *const u32,
            high_z: *const u32,
            side_z: *const u32,
            y: *mut u16,
        ) {
            compute::<$k, $d, $wide, $nib, $pre, $scat>(
                x,
                Data { low, high, side },
                Data {
                    low: low_z,
                    high: high_z,
                    side: side_z,
                },
                y,
            )
        }
    };
}

narrow!(narrow_bf_24, 2048, 6, true, true, true, true);
narrow!(narrow_bf_54, 2048, 8, false, false, false, true);
narrow!(narrow_bf_68, 4096, 2, false, true, true, false);
narrow!(narrow_bf_74, 4096, 4, true, false, true, false);
narrow!(narrow_bf_84, 4096, 6, true, false, true, true);
narrow!(narrow_bf_98, 4096, 8, true, true, false, true);
