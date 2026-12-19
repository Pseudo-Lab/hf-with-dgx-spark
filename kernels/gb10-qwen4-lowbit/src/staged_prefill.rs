//! One W3 expert per CTA, 16 output channels per warp. Copy each
//! activation tile once for all warps and overlap the next K128 copy.
//!
//! SAFETY: private sorted plans only. All threads in a block see the
//! same job, offsets and K. Every early exit is uniform and precedes
//! the first barrier. Slots with no output repeat the last live row
//! during the copy and skip the store. The dispatcher supplies disjoint
//! x/y, aligned CUDA vectors with finite FP16 factors and 256 cyclic W3 experts on device 12.1.
use super::{
    experts::{bf, combine, mma},
    ld, vector,
    w3::{prefetch, Panel},
};
use core::arch::{asm, nvptx::*};

// A row has 16 vectors of 8 BF16 values. For each 8x8 submatrix,
// permute the low three vector bits by the token row so that all
// 32 shared-memory banks participate in a warp load.
#[inline(always)]
unsafe fn copy<const K: u32, const W: usize>(
    dst: u32,
    x: *const u32,
    begin: u32,
    last: u32,
    group: u32,
) {
    let mut i = _thread_idx_x();
    while i < W as u32 * 128 {
        let row = i / 16;
        let source = (begin + row).min(last) * (K / 2) + 64 * group + 4 * (i % 16);
        asm!("cp.async.cg.shared.global [{dst}],[{src}],16;",
             dst=in(reg32)dst+16*(i^(row&7)),
             src=in(reg64)x.add(source as usize),options(nostack));
        i += _block_dim_x();
    }
    asm!("cp.async.commit_group;", options(nostack));
}

// Lane groups 0..7 / 8..15 supply the addresses of the two K8 halves.
// Groups 16..23 / 24..31 cover the next eight tokens in the same order.
#[inline(always)]
unsafe fn fragments(ptr: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a},{b},{c},{d}}}, [{p}];",
        p=in(reg32)ptr,a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,options(nostack));
    [a, b, c, d]
}

#[inline(always)]
unsafe fn project<const K: u32, const M: u32, const W: usize>(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    scale: *const u16,
    column: *const u32,
    book: *const u32,
    offsets: *const u32,
    jobs: *const u32,
    y: *mut u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let warp = t / 32;
    let row = lane / 4;
    let pair = lane % 4;
    let job = ld(jobs, _block_idx_y());
    if job == u32::MAX {
        return;
    }
    let expert = job & 255;
    // Bits 16..20 name a prompt-local run. Long runs use bit 21
    // for the high bit of the tile index, including position 32767.
    let slot = expert + ((job >> 16) & 31) * 256;
    let end = ld(offsets, slot);
    let start = if slot == 0 { 0 } else { ld(offsets, slot - 1) };
    let tile = ((job >> 8) & 255) | if W == 8 { (job >> 13) & 256 } else { 0 };
    let begin = start + tile * (W as u32 * 8);
    if begin >= end {
        return;
    }

    let table = prefetch(book);
    let storage: u32;
    if W == 8 {
        asm!("{{.shared .align 128 .b8 staging[32768];mov.u32 {p},staging;}}",
             p=out(reg32)storage,options(nostack));
    } else if W == 4 {
        asm!("{{.shared .align 128 .b8 staging[16384];mov.u32 {p},staging;}}",
             p=out(reg32)storage,options(nostack));
    } else {
        asm!("{{.shared .align 128 .b8 staging[8192];mov.u32 {p},staging;}}",
             p=out(reg32)storage,options(nostack));
    }
    copy::<K, W>(storage, x, begin, end - 1, 0);
    let stride = W as u32 * 2048;
    let line = (lane & 7) + ((lane & 16) >> 1);
    let offset = line * 256 + (((lane >> 3) & 1) ^ (line & 7)) * 16;
    let mut a = [[0f32; 4]; W];
    let mut b = a;
    let mut c = a;
    for i in 0..K / 128 {
        let g = (expert * M / 16 + warp) * (K / 128) + i;
        let base = (expert * M + 16 * warp + row) * (K / 128) + i;
        let [u, v] = Panel::<false>::load(low, high, scale, g, lane, base, 8 * (K / 128));
        // Publish the new tile and complete all reads from the old
        // tile before the next copy can overwrite it.
        asm!("cp.async.wait_group 0;bar.sync 0;", options(nostack));
        if i + 1 < K / 128 {
            copy::<K, W>(storage + ((i & 1) ^ 1) * stride, x, begin, end - 1, i + 1);
        }
        let active = storage + (i & 1) * stride;
        // A ColumnPlan transposes the four pairs for each lane into
        // contiguous 16-byte vectors and checks finite factors once.
        let col = expert * (K / 2) + i * 64 + 4 * pair;
        let mut columns = [[0u32; 4]; 4];
        for j in 0..4 {
            columns[j] = vector(column, col + 16 * j as u32);
        }
        macro_rules! step {
            ($j:literal) => {{
                let c0 = columns[$j / 2][($j % 2) * 2];
                let c1 = columns[$j / 2][($j % 2) * 2 + 1];
                let w = [
                    u.column_first(table, 2 * $j, c0),
                    v.column_first(table, 2 * $j, c0),
                    u.column_first(table, 2 * $j + 1, c1),
                    v.column_first(table, 2 * $j + 1, c1),
                ];
                // Preserve prefill::group_impl's three accumulator
                // chains for medium runs and single chain otherwise.
                let sums = if W == 4 && $j % 4 == 1 {
                    &mut b
                } else if W == 4 && $j % 4 == 2 {
                    &mut c
                } else {
                    &mut a
                };
                for p in 0..W / 2 {
                    let addr = active + p as u32 * 4096 + (offset ^ ($j * 32));
                    let [x0, x1, x2, x3] = fragments(addr);
                    sums[2 * p] = mma(w, x0, x1, sums[2 * p]);
                    sums[2 * p + 1] = mma(w, x2, x3, sums[2 * p + 1]);
                }
            }};
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        step!(4);
        step!(5);
        step!(6);
        step!(7);
    }
    // Keep the output tile index constant to leave all accumulators
    // in registers through the final BF16 rounding.
    macro_rules! emit {
        ($z:literal) => {{
            if W > $z {
                let z: usize = $z;
                for k in 0..2 {
                    let q = begin + 8 * z as u32 + 2 * pair + k;
                    if q < end {
                        let at = (q * M + 16 * warp + row) as usize;
                        for h in 0..2 {
                            let i = k as usize + 2 * h;
                            let v = if W == 4 {
                                combine::<K>(
                                    a[z][i],
                                    b[z][i],
                                    c[z][i],
                                    end - start,
                                    tile * W as u32 + z as u32,
                                    warp,
                                )
                            } else {
                                a[z][i]
                            };
                            *y.add(at + 8 * h) = bf(v);
                        }
                    }
                }
            }
        }};
    }
    emit!(0);
    emit!(1);
    emit!(2);
    emit!(3);
    emit!(4);
    emit!(5);
    emit!(6);
    emit!(7);
}

macro_rules! entry {
    ($name:ident,$k:literal,$m:literal,$w:literal) => {
        /// # Safety
        /// See module contract for alignment, labels and private state.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            scale: *const u16,
            column: *const u32,
            book: *const u32,
            offsets: *const u32,
            jobs: *const u32,
            y: *mut u16,
        ) {
            project::<$k, $m, $w>(x, low, high, scale, column, book, offsets, jobs, y)
        }
    };
}

entry!(w3_staged_short_up, 2048, 1024, 2);
entry!(w3_staged_short_down, 512, 2048, 2);
entry!(w3_staged_mid_up, 2048, 1024, 4);
entry!(w3_staged_mid_down, 512, 2048, 4);
entry!(w3_staged_long_up, 2048, 1024, 8);
entry!(w3_staged_long_down, 512, 2048, 8);
