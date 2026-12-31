//! Native BF16 x BF16, separate RN FP32 accumulators for narrow GB10 attention.
//! K and reduction tree match the one-token GEMV. X is row-major for D=1,
//! packed as 2 positions for D=2,4 and 8 for D=6,8. No additional conversion.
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
unsafe fn one(x: u16, w: u16, z: f32) -> f32 {
    let r: f32;
    asm!("fma.rn.f32.bf16 {r},{x},{w},{z};",r=out(reg32)r,x=in(reg16)x,w=in(reg16)w,z=in(reg32)z,options(nomem,nostack,pure));
    r
}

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
                    if D == 1 {
                        acc[0] = one(ld(x as *const u16, q), weight, acc[0]);
                    } else {
                        let v = if D > 4 { vector(x, q * 4) } else { [0; 4] };
                        each4!(D / 2, p, {
                            let z = if D > 4 { v[p] } else { ld(x, q + p as u32 * K) };
                            (acc[2 * p], acc[2 * p + 1]) =
                                mixed2(z, weight, acc[2 * p], acc[2 * p + 1]);
                        });
                    }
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
            if col == 0 {
                *dst.add((t as u32 * m + r) as usize) = v;
            }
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
narrow!(narrow_bf_0, 2048, 1, true, true, true, false);
narrow!(narrow_bf_1, 2048, 1, true, true, false, false);
narrow!(narrow_bf_2, 2048, 1, true, false, true, false);
narrow!(narrow_bf_3, 2048, 1, true, false, false, false);
narrow!(narrow_bf_4, 2048, 1, false, true, true, false);
narrow!(narrow_bf_5, 2048, 1, false, true, false, false);
narrow!(narrow_bf_6, 2048, 1, false, false, true, false);
narrow!(narrow_bf_7, 2048, 1, false, false, false, false);
narrow!(narrow_bf_8, 2048, 2, true, true, true, false);
narrow!(narrow_bf_9, 2048, 2, true, true, false, false);
narrow!(narrow_bf_10, 2048, 2, true, false, true, false);
narrow!(narrow_bf_11, 2048, 2, true, false, false, false);
narrow!(narrow_bf_12, 2048, 2, false, true, true, false);
narrow!(narrow_bf_13, 2048, 2, false, true, false, false);
narrow!(narrow_bf_14, 2048, 2, false, false, true, false);
narrow!(narrow_bf_15, 2048, 2, false, false, false, false);
narrow!(narrow_bf_16, 2048, 4, true, true, true, false);
narrow!(narrow_bf_17, 2048, 4, true, true, false, false);
narrow!(narrow_bf_18, 2048, 4, true, false, true, false);
narrow!(narrow_bf_19, 2048, 4, true, false, false, false);
narrow!(narrow_bf_20, 2048, 4, false, true, true, false);
narrow!(narrow_bf_21, 2048, 4, false, true, false, false);
narrow!(narrow_bf_22, 2048, 4, false, false, true, false);
narrow!(narrow_bf_23, 2048, 4, false, false, false, false);
narrow!(narrow_bf_24, 2048, 6, true, true, true, true);
narrow!(narrow_bf_25, 2048, 6, true, true, true, false);
narrow!(narrow_bf_26, 2048, 6, true, true, false, true);
narrow!(narrow_bf_27, 2048, 6, true, true, false, false);
narrow!(narrow_bf_28, 2048, 6, true, false, true, true);
narrow!(narrow_bf_29, 2048, 6, true, false, true, false);
narrow!(narrow_bf_30, 2048, 6, true, false, false, true);
narrow!(narrow_bf_31, 2048, 6, true, false, false, false);
narrow!(narrow_bf_32, 2048, 6, false, true, true, true);
narrow!(narrow_bf_33, 2048, 6, false, true, true, false);
narrow!(narrow_bf_34, 2048, 6, false, true, false, true);
narrow!(narrow_bf_35, 2048, 6, false, true, false, false);
narrow!(narrow_bf_36, 2048, 6, false, false, true, true);
narrow!(narrow_bf_37, 2048, 6, false, false, true, false);
narrow!(narrow_bf_38, 2048, 6, false, false, false, true);
narrow!(narrow_bf_39, 2048, 6, false, false, false, false);
narrow!(narrow_bf_40, 2048, 8, true, true, true, true);
narrow!(narrow_bf_41, 2048, 8, true, true, true, false);
narrow!(narrow_bf_42, 2048, 8, true, true, false, true);
narrow!(narrow_bf_43, 2048, 8, true, true, false, false);
narrow!(narrow_bf_44, 2048, 8, true, false, true, true);
narrow!(narrow_bf_45, 2048, 8, true, false, true, false);
narrow!(narrow_bf_46, 2048, 8, true, false, false, true);
narrow!(narrow_bf_47, 2048, 8, true, false, false, false);
narrow!(narrow_bf_48, 2048, 8, false, true, true, true);
narrow!(narrow_bf_49, 2048, 8, false, true, true, false);
narrow!(narrow_bf_50, 2048, 8, false, true, false, true);
narrow!(narrow_bf_51, 2048, 8, false, true, false, false);
narrow!(narrow_bf_52, 2048, 8, false, false, true, true);
narrow!(narrow_bf_53, 2048, 8, false, false, true, false);
narrow!(narrow_bf_54, 2048, 8, false, false, false, true);
narrow!(narrow_bf_55, 2048, 8, false, false, false, false);
narrow!(narrow_bf_56, 4096, 1, true, true, true, false);
narrow!(narrow_bf_57, 4096, 1, true, true, false, false);
narrow!(narrow_bf_58, 4096, 1, true, false, true, false);
narrow!(narrow_bf_59, 4096, 1, true, false, false, false);
narrow!(narrow_bf_60, 4096, 1, false, true, true, false);
narrow!(narrow_bf_61, 4096, 1, false, true, false, false);
narrow!(narrow_bf_62, 4096, 1, false, false, true, false);
narrow!(narrow_bf_63, 4096, 1, false, false, false, false);
narrow!(narrow_bf_64, 4096, 2, true, true, true, false);
narrow!(narrow_bf_65, 4096, 2, true, true, false, false);
narrow!(narrow_bf_66, 4096, 2, true, false, true, false);
narrow!(narrow_bf_67, 4096, 2, true, false, false, false);
narrow!(narrow_bf_68, 4096, 2, false, true, true, false);
narrow!(narrow_bf_69, 4096, 2, false, true, false, false);
narrow!(narrow_bf_70, 4096, 2, false, false, true, false);
narrow!(narrow_bf_71, 4096, 2, false, false, false, false);
narrow!(narrow_bf_72, 4096, 4, true, true, true, false);
narrow!(narrow_bf_73, 4096, 4, true, true, false, false);
narrow!(narrow_bf_74, 4096, 4, true, false, true, false);
narrow!(narrow_bf_75, 4096, 4, true, false, false, false);
narrow!(narrow_bf_76, 4096, 4, false, true, true, false);
narrow!(narrow_bf_77, 4096, 4, false, true, false, false);
narrow!(narrow_bf_78, 4096, 4, false, false, true, false);
narrow!(narrow_bf_79, 4096, 4, false, false, false, false);
narrow!(narrow_bf_80, 4096, 6, true, true, true, true);
narrow!(narrow_bf_81, 4096, 6, true, true, true, false);
narrow!(narrow_bf_82, 4096, 6, true, true, false, true);
narrow!(narrow_bf_83, 4096, 6, true, true, false, false);
narrow!(narrow_bf_84, 4096, 6, true, false, true, true);
narrow!(narrow_bf_85, 4096, 6, true, false, true, false);
narrow!(narrow_bf_86, 4096, 6, true, false, false, true);
narrow!(narrow_bf_87, 4096, 6, true, false, false, false);
narrow!(narrow_bf_88, 4096, 6, false, true, true, true);
narrow!(narrow_bf_89, 4096, 6, false, true, true, false);
narrow!(narrow_bf_90, 4096, 6, false, true, false, true);
narrow!(narrow_bf_91, 4096, 6, false, true, false, false);
narrow!(narrow_bf_92, 4096, 6, false, false, true, true);
narrow!(narrow_bf_93, 4096, 6, false, false, true, false);
narrow!(narrow_bf_94, 4096, 6, false, false, false, true);
narrow!(narrow_bf_95, 4096, 6, false, false, false, false);
narrow!(narrow_bf_96, 4096, 8, true, true, true, true);
narrow!(narrow_bf_97, 4096, 8, true, true, true, false);
narrow!(narrow_bf_98, 4096, 8, true, true, false, true);
narrow!(narrow_bf_99, 4096, 8, true, true, false, false);
narrow!(narrow_bf_100, 4096, 8, true, false, true, true);
narrow!(narrow_bf_101, 4096, 8, true, false, true, false);
narrow!(narrow_bf_102, 4096, 8, true, false, false, true);
narrow!(narrow_bf_103, 4096, 8, true, false, false, false);
narrow!(narrow_bf_104, 4096, 8, false, true, true, true);
narrow!(narrow_bf_105, 4096, 8, false, true, true, false);
narrow!(narrow_bf_106, 4096, 8, false, true, false, true);
narrow!(narrow_bf_107, 4096, 8, false, true, false, false);
narrow!(narrow_bf_108, 4096, 8, false, false, true, true);
narrow!(narrow_bf_109, 4096, 8, false, false, true, false);
narrow!(narrow_bf_110, 4096, 8, false, false, false, true);
narrow!(narrow_bf_111, 4096, 8, false, false, false, false);
