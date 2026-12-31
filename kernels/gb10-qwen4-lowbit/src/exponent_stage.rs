//! Grouped prefill with the exact BF16 exponent stream.
//!
//! The same 256 threads as the cyclic expert kernel stage a 128-wide
//! input once per CTA. Keep the original one-row GEMV and three-chain
//! medium-job accumulation. Only the weight reader changes between
//! the shared BF16 fragment loads and the final gate/transpose.
//!
//! SAFETY: private checked jobs with an in-range permutation, 1..32768
//! original rows, packed lossless weights, disjoint buffers, immutable
//! metadata. Up reads a permutation divided by 8, down uses sorted rows.
//! Job and slot bounds are checked by the scheduler before launch.

use super::{
    experts::mma,
    exponent::Data,
    ld,
    staged_prefill::{addresses, copy_panel, fragments, write_tile},
};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn project<
    const K: u32,
    const M: u32,
    const W: usize,
    const GATE: bool,
    const WIDE: bool,
    const FETCH: bool,
    const NIBBLES: bool,
>(
    x: *const u32,
    data: Data,
    offsets: *const u32,
    jobs: *const u32,
    y: *mut u16,
    perm: *const u64,
    silu: *const u16,
) {
    let tid = _thread_idx_x();
    let lane = tid % 32;
    let warp = if GATE {
        _block_idx_x() * 4 + tid / 32 % 4 + (tid / 128) * 32
    } else {
        _block_idx_x() * 8 + tid / 32
    };
    let job = ld(jobs, _block_idx_y());
    if job == u32::MAX {
        return;
    }
    let slot = job & 255;
    let end = ld(offsets, slot);
    let start = if slot == 0 { 0 } else { ld(offsets, slot - 1) };
    let tile = ((job >> 8) & 255) | if W == 8 { (job >> 13) & 256 } else { 0 };
    let begin = start + tile * (W as u32 * 8);
    if begin >= end {
        return;
    }
    let storage: u32;
    if W == 8 {
        asm!("{{.shared .align 128 .b8 staging[32768];mov.u32 {p},staging;}}",p=out(reg32)storage,options(nostack));
    } else if W == 4 {
        asm!("{{.shared .align 128 .b8 staging[16384];mov.u32 {p},staging;}}",p=out(reg32)storage,options(nostack));
    } else {
        asm!("{{.shared .align 128 .b8 staging[8192];mov.u32 {p},staging;}}",p=out(reg32)storage,options(nostack));
    }
    let source = addresses::<K, W, GATE>(perm, begin, end - 1);
    copy_panel::<W>(storage, x, source, 0);
    let stride = W as u32 * 2048;
    let line = (lane & 7) + ((lane & 16) >> 1);
    let offset = line * 256 + (((lane >> 3) & 1) ^ (line & 7)) * 16;
    let mut a = [[0f32; 4]; W];
    let mut b = a;
    let mut c = a;
    for i in 0..K / 128 {
        let g = (slot * M / 16 + warp) * (K / 128) + i;
        asm!("cp.async.wait_group 0;bar.sync 0;", options(nostack));
        if i + 1 < K / 128 {
            copy_panel::<W>(storage + ((i & 1) ^ 1) * stride, x, source, i + 1);
        }
        let active = storage + (i & 1) * stride;
        data.read::<false, false, NIBBLES>(g, lane, WIDE, FETCH, |j, w| {
            let sums = if W == 4 && j % 4 == 1 {
                &mut b
            } else if W == 4 && j % 4 == 2 {
                &mut c
            } else {
                &mut a
            };
            for p in 0..W / 2 {
                let addr = active + p as u32 * 4096 + (offset ^ (j * 32));
                let [x0, x1, x2, x3] = fragments(addr);
                sums[2 * p] = mma(w, x0, x1, sums[2 * p]);
                sums[2 * p + 1] = mma(w, x2, x3, sums[2 * p + 1]);
            }
        });
    }
    write_tile::<K, M, W, GATE>(
        a,
        b,
        c,
        storage,
        silu,
        warp,
        end - start,
        tile,
        begin,
        end,
        y,
    );
}

macro_rules! run {
    ($name:ident,$k:literal,$m:literal,$w:literal,$gate:literal,$wide:literal,$fetch:literal,$nibbles:literal) => {
        /// # Safety
        /// Use the checked one-prompt schedule and aligned buffers above.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            offs: *const u32,
            labels: *const u32,
            y: *mut u16,
            perm: *const u64,
            silu: *const u16,
        ) {
            project::<$k, $m, $w, $gate, $wide, $fetch, $nibbles>(
                x,
                Data { low, high, side },
                offs,
                labels,
                y,
                perm,
                silu,
            );
        }
    };
}

run!(exp_fused_short_up, 2048, 1024, 2, true, false, true, false);
run!(exp_fused_short_down, 512, 2048, 2, false, true, false, true);
run!(exp_fused_mid_up, 2048, 1024, 4, true, false, true, false);
run!(exp_fused_mid_down, 512, 2048, 4, false, false, true, true);
run!(exp_fused_long_up, 2048, 1024, 8, true, true, false, false);
run!(exp_fused_long_down, 512, 2048, 8, false, false, true, true);
