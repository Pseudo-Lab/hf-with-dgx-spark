//! One W3 expert per CTA, 16 output channels per warp. Copy each
//! activation tile once for all warps and overlap the next K128 copy.
//!
//! SAFETY: private sorted plans only. All threads in a block see the
//! same job, offsets and K. Every early exit is uniform and precedes
//! the first barrier. Slots with no output repeat the last live row
//! during the copy and skip the store. The dispatcher supplies disjoint
//! x/y, aligned CUDA vectors with finite FP16 factors and 256 cyclic W3 experts on device 12.1.
//!
//! The fused up variant reads x[perm[row]/8] directly from the
//! unexpanded prompt. perm is the private int64 argsort of its 8*n
//! routes. The SiLU table maps all 65536 BF16 bit patterns to BF16.
//! Each block writes 64 channels after the BF16 gate and product.
//! Fused down writes 128 channels. All variants use exactly 256 threads.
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
pub(super) unsafe fn fragments(ptr: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a},{b},{c},{d}}}, [{p}];",
        p=in(reg32)ptr,a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,options(nostack));
    [a, b, c, d]
}

#[inline(always)]
pub(super) unsafe fn addresses<const K: u32, const W: usize, const GATE: bool>(
    perm: *const u64,
    begin: u32,
    last: u32,
) -> [u32; 4] {
    let mut addr = [0u32; 4];
    for j in 0..W / 2 {
        let i = _thread_idx_x() + j as u32 * 256;
        let slot = (begin + i / 16).min(last);
        let src = if GATE {
            (ld(perm, slot) as u32) / 8
        } else {
            slot
        };
        addr[j] = src * (K / 2) + 4 * (i % 16);
    }
    addr
}

#[inline(always)]
pub(super) unsafe fn copy_panel<const W: usize>(
    dst: u32,
    x: *const u32,
    src: [u32; 4],
    group: u32,
) {
    for j in 0..W / 2 {
        let i = _thread_idx_x() + j as u32 * 256;
        let row = i / 16;
        asm!("cp.async.cg.shared.global [{dst}],[{src}],16;",
        dst=in(reg32)dst+16*(i^(row&7)),src=in(reg64)x.add((src[j]+64*group)as usize),options(nostack));
    }
    asm!("cp.async.commit_group;", options(nostack));
}

#[inline(always)]
unsafe fn read4(addr: u32) -> [u32; 4] {
    let a: u32;
    let b: u32;
    let c: u32;
    let d: u32;
    asm!("ld.shared.v4.b32 {{{a},{b},{c},{d}}},[{p}];",p=in(reg32)addr,a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,options(nostack));
    [a, b, c, d]
}

#[inline(always)]
unsafe fn activate(silu: *const u16, v: u32, tid: u32) -> u32 {
    // All eight warps must reach the same block barrier after stmatrix.
    // Branching on the warp number lets LLVM clone that barrier into
    // both arms. Predicate only the table reads and the BF16 pair merge.
    let mut pair = v;
    asm!(
        "{{ .reg .pred use_gate; .reg .b32 x,y;",
        "setp.lt.u32 use_gate,{tid},128;",
        "@use_gate ld.global.u16 x,[{lo}];",
        "@use_gate ld.global.u16 y,[{hi}];",
        "@use_gate prmt.b32 {pair},x,y,0x5410; }}",
        lo=in(reg64)silu.add((v&65535)as usize),
        hi=in(reg64)silu.add((v>>16)as usize),
        pair=inout(reg32)pair, tid=in(reg32)tid,options(readonly,nostack));
    pair
}

#[inline(always)]
pub(super) unsafe fn write_tile<const K: u32, const M: u32, const W: usize, const GATE: bool>(
    a: [[f32; 4]; W],
    b: [[f32; 4]; W],
    c: [[f32; 4]; W],
    sm: u32,
    silu: *const u16,
    warp: u32,
    count: u32,
    tile: u32,
    begin: u32,
    end: u32,
    y: *mut u16,
) {
    let tid = _thread_idx_x();
    let lane = tid % 32;
    // All shared loads of the last K tile must retire before its storage
    // is reused for the per-warp transpose.
    asm!("bar.sync 0;", options(nostack));
    macro_rules! emit {
  ($z:literal) => {{
   if W>$z {
    let z:usize=$z;
    let mut v=[0.0f32;4];
    for i in 0..4{
     v[i]=if W==4{combine::<K>(a[z][i],b[z][i],c[z][i],count,tile*W as u32+z as u32,warp)}else{a[z][i]};
    }
    let mut u=super::pack(v[0],v[1]);
    let mut t=super::pack(v[2],v[3]);
    if GATE && W<12 {
        u=activate(silu,u,tid);
        t=activate(silu,t,tid);
    }
    // Lanes 0..7 and 8..15 point to the two transposed m8n8
    // matrices. The vector XOR mirrors the later 16-byte reads.
    let r=8*z as u32+lane%8;
    let vec=2*(tid/32)+lane/8%2;
    let addr=sm+r*256+((vec^(r&7))*16);
    asm!("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [{ptr}], {{{lo},{hi}}};",ptr=in(reg32)addr,lo=in(reg32)u,hi=in(reg32)t,options(nostack));
   }
  }}
 }
    emit!(0);
    emit!(1);
    emit!(2);
    emit!(3);
    emit!(4);
    emit!(5);
    emit!(6);
    emit!(7);
    emit!(8);
    emit!(9);
    emit!(10);
    emit!(11);
    emit!(12);
    emit!(13);
    emit!(14);
    emit!(15);
    asm!("bar.sync 0;", options(nostack));
    let stride = if GATE { 8 } else { 16 };
    let pitch = if GATE { 512 } else { M };
    let mut i = tid;
    while i < 8 * W as u32 * stride {
        let r = i / stride;
        let pos = begin + r;
        if pos < end {
            let vec = i % stride;
            let loc = sm + 256 * r + 16 * (vec ^ (r & 7));
            let mut v = read4(loc);
            if GATE {
                // Warps 0..3 hold SiLU(gate). Warps 4..7 hold values
                // at the matching channels, 128 bytes later in the row.
                let second = read4(loc + 128);
                for j in 0..4 {
                    // For larger tiles the 32-64 gate lookups per warp
                    // lane compete with the FP32 accumulators for registers.
                    // After transpose every lane holds four gate pairs.
                    // The inputs have already been rounded to identical BF16.
                    let gate = if W >= 12 {
                        activate(silu, v[j], 0)
                    } else {
                        v[j]
                    };
                    v[j] = super::product(gate, second[j]);
                }
            }
            let off = pos * (pitch / 2) + 4 * (_block_idx_x() * stride + vec);
            super::save(y as *mut u32, off, v);
        }
        i += _block_dim_x();
    }
}

#[inline(always)]
unsafe fn project<
    const K: u32,
    const M: u32,
    const W: usize,
    const PACK: bool,
    const GATE: bool,
>(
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
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    // Keep the original global output warp in combine(), even
    // when warps 4..7 of the block move forward by 512 channels.
    let warp = if GATE {
        _block_idx_x() * 4 + _thread_idx_x() / 32 % 4 + (_thread_idx_x() / 128) * 32
    } else {
        t / 32
    };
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
    let source = if PACK {
        addresses::<K, W, GATE>(perm, begin, end - 1)
    } else {
        [0; 4]
    };
    if PACK {
        copy_panel::<W>(storage, x, source, 0);
    } else {
        copy::<K, W>(storage, x, begin, end - 1, 0);
    }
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
            if PACK {
                copy_panel::<W>(storage + ((i & 1) ^ 1) * stride, x, source, i + 1);
            } else {
                copy::<K, W>(storage + ((i & 1) ^ 1) * stride, x, begin, end - 1, i + 1);
            }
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
    if PACK {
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
        return;
    }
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
        entry!($name, $k, $m, $w, false);
    };
    ($name:ident,$k:literal,$m:literal,$w:literal,$pack:literal) => {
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
            project::<$k, $m, $w, $pack, false>(
                x,
                low,
                high,
                scale,
                column,
                book,
                offsets,
                jobs,
                y,
                core::ptr::null(),
                core::ptr::null(),
            )
        }
    };
}

entry!(w3_staged_short_up, 2048, 1024, 2);
entry!(w3_staged_short_down, 512, 2048, 2);
entry!(w3_staged_mid_up, 2048, 1024, 4);
entry!(w3_staged_mid_down, 512, 2048, 4);
entry!(w3_staged_long_up, 2048, 1024, 8);
entry!(w3_staged_long_down, 512, 2048, 8);

entry!(w3_fused_short_down, 512, 2048, 2, true);
entry!(w3_fused_mid_down, 512, 2048, 4, true);
entry!(w3_fused_long_down, 512, 2048, 8, true);

macro_rules! gate {
    ($name:ident,$w:literal) => {
        /// # Safety
        /// See the module contract for the token permutation and lookup.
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
            project::<2048, 1024, $w, true, true>(
                x, low, high, scale, column, book, offsets, jobs, y, perm, silu,
            )
        }
    };
}
gate!(w3_fused_short_up, 2);
gate!(w3_fused_mid_up, 4);
gate!(w3_fused_long_up, 8);

/// # Safety
/// perm is a permutation of 0..n. inv has n distinct, writable int32s.
/// Exactly ceil(n/128) blocks of 128 threads, with n <= 8 * 32768.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn w3_inverse(perm: *const u64, inv: *mut u32, n: u64) {
    let i = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    if i < n as u32 {
        *inv.add(ld(perm, i) as usize) = i;
    }
}
