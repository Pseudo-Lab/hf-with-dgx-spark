//! More token rows per unpacked 16x128 expert tile on GB10.
//!
//! Keep the long path's single ascending K chain. Each half of the
//! staging area holds 96 or 128 rows x K64, not 64 rows x K128.
//! A dependent MMA still sees exactly the same K16 fragments.
//!
//! SAFETY: internal single-prompt plans, 256 threads, checked counts,
//! private offsets and jobs, immutable permutation, same aligned BF16,
//! W3 factors, codebook or lossless planes as the original staged path.
//! Inactive rows copy the last valid activation but never write output.
//! No lane may skip a barrier or consume a speculative tile after exit.

use super::{
    experts::mma,
    exponent::Data,
    ld,
    staged_prefill::{fragments, write_tile},
    vector,
    w3::{prefetch, Panel},
};
use core::arch::{asm, nvptx::*};

// Every eight threads source a 128-byte row, so one pass covers 32 rows.
// Keep the source addresses in registers throughout the K loop.
#[inline(always)]
unsafe fn addresses<const K: u32, const W: usize, const GATE: bool, const SHARE: bool>(
    perm: *const u64,
    begin: u32,
    last: u32,
) -> [u32; 4] {
    let t = _thread_idx_x();
    let mut addr = [0; 4];
    if SHARE {
        // Keep the 16 token row bases for this warp in lanes 0..15.
        // Each four-lane set describes one pass over 32 CTA rows.
        let row = (begin + (t / 32) * 4 + t % 4 + ((t / 4) % 4) * 32).min(last);
        addr[0] = (ld(perm, row) as u32 / 8) * (K / 2);
        return addr;
    }
    for i in 0..W / 4 {
        let row = (begin + t / 8 + i as u32 * 32).min(last);
        let src = if GATE {
            (ld(perm, row) as u32) / 8
        } else {
            row
        };
        addr[i] = src * (K / 2) + (t % 8) * 4;
    }
    addr
}

#[inline(always)]
unsafe fn copy<const W: usize, const SHARE: bool>(
    sm: u32,
    x: *const u32,
    addr: [u32; 4],
    panel: u32,
) {
    let t = _thread_idx_x();
    let offset = (t ^ ((t / 8) & 7)) * 16;
    for i in 0..W / 4 {
        let base = if SHARE {
            let v: u32;
            asm!("shfl.sync.idx.b32 {dst},{value},{lane},31,0xffffffff;",
                dst=out(reg32)v,value=in(reg32)addr[0],lane=in(reg32)((t/8)%4+i as u32*4),options(nostack,nomem));
            v + (t % 8) * 4
        } else {
            addr[i]
        };
        asm!("cp.async.cg.shared.global [{dst}],[{src}],16;",
        dst=in(reg32)sm+offset+i as u32*4096,
        src=in(reg64)x.add((base+panel*32)as usize),options(nostack));
    }
    asm!("cp.async.commit_group;", options(nostack));
}

#[inline(always)]
unsafe fn project<
    const K: u32,
    const M: u32,
    const W: usize,
    const GATE: bool,
    const BF: bool,
    const SHARE: bool,
>(
    x: *const u32,
    data: Data,
    scale: *const u16,
    column: *const u32,
    book: *const u32,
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
    let tile = ((job >> 8) & 255) | ((job >> 13) & 256);
    let begin = start + tile * (W as u32 * 8);
    if begin >= end {
        return;
    }
    let table = if BF { 0 } else { prefetch(book) };
    let sm: u32;
    if W == 16 {
        asm!("{{.shared .align 128 .b8 stage64[32768];mov.u32 {p},stage64;}}",p=out(reg32)sm,options(nostack));
    } else {
        asm!("{{.shared .align 128 .b8 stage64[24576];mov.u32 {p},stage64;}}",p=out(reg32)sm,options(nostack));
    }
    let src = addresses::<K, W, GATE, SHARE>(perm, begin, end - 1);
    let stride = W as u32 * 1024;
    let line = (lane & 7) + ((lane & 16) >> 1);
    let off = line * 128 + (((lane >> 3) & 1) ^ (line & 7)) * 16;
    let mut sums = [[0.0f32; 4]; W];
    copy::<W, SHARE>(sm, x, src, 0);
    for i in 0..K / 128 {
        let group = (slot * M / 16 + warp) * (K / 128) + i;
        // All warps agree on the same half. The barrier publishes this
        // half and retires all reads before reusing the other buffer.
        macro_rules! advance {
            ($half:expr) => {{
                asm!("cp.async.wait_group 0;bar.sync 0;", options(nostack));
                if $half == 0 || i + 1 < K / 128 {
                    copy::<W, SHARE>(sm + ((1 - $half) * stride), x, src, i * 2 + $half + 1);
                }
            }};
        }
        let mut update = |j: u32, w: [u32; 4]| {
            let active = sm + (j / 4) * stride;
            for p in 0..W / 2 {
                let pos = active + p as u32 * 2048 + (off ^ ((j % 4) * 32));
                let [x0, x1, x2, x3] = fragments(pos);
                sums[2 * p] = mma(w, x0, x1, sums[2 * p]);
                sums[2 * p + 1] = mma(w, x2, x3, sums[2 * p + 1]);
            }
        };
        if BF {
            data.read::<false, false, true>(group, lane, false, false, |j, w| {
                if j % 4 == 0 {
                    advance!(j / 4);
                }
                update(j, w);
            });
        } else {
            let base = (slot * M + 16 * warp + lane / 4) * (K / 128) + i;
            let [u, v] =
                Panel::<false>::load(data.low, data.high, scale, group, lane, base, 8 * (K / 128));
            advance!(0);
            let col = slot * (K / 2) + i * 64 + 4 * (lane % 4);
            macro_rules! pair {
                ($n:literal) => {{
                    let values = vector(column, col + 16 * $n);
                    macro_rules! load_step {
                        ($h:literal) => {{
                            let h = $h;
                            let j = 2 * $n + $h;
                            let c0 = values[2 * h];
                            let c1 = values[2 * h + 1];
                            update(
                                j,
                                [
                                    u.column_first(table, 2 * j, c0),
                                    v.column_first(table, 2 * j, c0),
                                    u.column_first(table, 2 * j + 1, c1),
                                    v.column_first(table, 2 * j + 1, c1),
                                ],
                            );
                        }};
                    }
                    load_step!(0);
                    load_step!(1);
                }};
            }
            pair!(0);
            pair!(1);
            advance!(1);
            pair!(2);
            pair!(3);
        }
    }
    write_tile::<K, M, W, GATE>(
        sums,
        [[0.; 4]; W],
        [[0.; 4]; W],
        sm,
        silu,
        warp,
        end - start,
        tile,
        begin,
        end,
        y,
    );
}
macro_rules! entries {
    ($exp:ident,$k:literal,$m:literal,$w:literal,$gate:literal) => {
        /// # Safety
        /// Use only the checked BF16 job grid and buffers described above.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $exp(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            offsets: *const u32,
            jobs: *const u32,
            y: *mut u16,
            perm: *const u64,
            silu: *const u16,
        ) {
            project::<$k, $m, $w, $gate, true, false>(
                x,
                Data { low, high, side },
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                offsets,
                jobs,
                y,
                perm,
                silu,
            );
        }
    };
}
macro_rules! gate {
    ($name:ident,$w:literal) => {
        /// # Safety
        /// Use only the checked W3 up projection plan with finite prequalified factors.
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
            perm: *const u64,
            silu: *const u16,
        ) {
            project::<2048, 1024, $w, true, false, { $w == 16 }>(
                x,
                Data {
                    low,
                    high,
                    side: core::ptr::null(),
                },
                scale,
                column,
                book,
                offsets,
                jobs,
                y,
                perm,
                silu,
            );
        }
    };
}
macro_rules! down {
    ($name:ident,$w:literal) => {
        /// # Safety
        /// Use the sorted W3 activation rows from the checked up projection.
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
            project::<512, 2048, $w, false, false, false>(
                x,
                Data {
                    low,
                    high,
                    side: core::ptr::null(),
                },
                scale,
                column,
                book,
                offsets,
                jobs,
                y,
                core::ptr::null(),
                core::ptr::null(),
            );
        }
    };
}
entries!(exp_rows96_up, 2048, 1024, 12, true);
entries!(exp_rows96_down, 512, 2048, 12, false);
entries!(exp_rows128_up, 2048, 1024, 16, true);
entries!(exp_rows128_down, 512, 2048, 16, false);
gate!(w3_rows96_up, 12);
gate!(w3_rows128_up, 16);
down!(w3_rows96_down, 12);
down!(w3_rows128_down, 16);
