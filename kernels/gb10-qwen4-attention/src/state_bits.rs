//! Reversible exponent packing between 8-step DeltaNet writes.
//!
//! Each lane holds 32 FP32 bit patterns. Within each group of eight
//! lanes, if all exponents fit in 16 consecutive values, encode them
//! as offsets without changing the sign or any of the 23 fraction bits.
//! Seven vectors then hold all eight. Otherwise keep all eight unmodified.
//! The state allocation stays at full size, so no compaction pass is needed.
//!
//! SAFETY: grid [32, slots], 512 threads per CTA, exclusive aligned
//! FP32 state [slots, 32, 128, 128] and records [7, slots, 32, 260]
//! for conversion. During replay a 512-thread CTA owns one head or
//! four 128-thread CTAs own disjoint stripes of 32 columns per head.
//! A new encoding may only be read after the kernel publishing it completes.
use super::barrier;
use core::arch::{asm, nvptx::*};

const RAW: u32 = u32::MAX;

// Each record holds 128 keys, 128 deltas, a decay factor, and three
// padding words. Store one word per warp using only planes 0..5.
// The other words are untouched while replaying pending updates.
#[inline(always)]
pub(super) unsafe fn meta_ptr(record: *mut f32, head: u32, tid: u32) -> *mut u32 {
    let w = tid / 32;
    let step = w / 3;
    let slot = 257 + w % 3;
    record
        .cast::<u32>()
        .add(((step * _grid_dim_y() * 32 + head) * 260 + slot) as usize)
}
#[inline(always)]
unsafe fn window(v: &[f32; 32]) -> u32 {
    let mut lo = u32::MAX;
    let mut hi = 0u32;
    each!(j, {
        let x = v[j].to_bits() & 0x7fffffff;
        lo = lo.min(x);
        hi = hi.max(x);
    });
    // Disjoint masks. Every participating lane belongs to its own mask.
    let mask = 0xffu32 << (_thread_idx_x() & 24);
    let lo1: u32;
    let hi1: u32;
    asm!("redux.sync.min.u32 {y},{x},{mask};",mask=in(reg32)mask,y=out(reg32)lo1,x=in(reg32)lo,options(nostack));
    asm!("redux.sync.max.u32 {y},{x},{mask};",mask=in(reg32)mask,y=out(reg32)hi1,x=in(reg32)hi,options(nostack));
    let lower = lo1 >> 23;
    let upper = hi1 >> 23;
    // 0xff is reserved for the literal format. Even exponent 255
    // fits the window starting at 240. Integer operations keep NaN payloads.
    if upper - lower > 15 {
        RAW
    } else {
        lower.min(240) << 23
    }
}

// During the initial conversion, a CTA reads the conventional layout
// and writes its own vector layout in place. Both MUST address the same
// 32 columns so the CTA barrier is sufficient. In each 16-row slab,
// eight adjacent threads write 32 contiguous FP32 words in a single row.
// The restore and standalone pack kernels still use one CTA per head.
#[inline(always)]
fn vector<const WARPS: u32>(tid: u32) -> u32 {
    if WARPS == 4 {
        (tid / 128) * 32 + (tid % 128 / 8) * 128 + tid % 8 * 4
    } else {
        tid * 4
    }
}

#[inline(always)]
pub(super) unsafe fn decode<const WARPS: u32>(
    state: *const f32,
    base: u32,
    tid: u32,
    meta: *mut u32,
) -> [f32; 32] {
    let mut v = [0f32; 32];
    let code = (*meta >> (tid & 24)) & 255;
    let bias = if code == 255 { RAW } else { code << 23 };
    expand!(
        i,
        {
            let p = state.add((base + vector::<WARPS>(tid) + 2048 * i as u32) as usize);
            let (a, b, c, d): (f32, f32, f32, f32);
            asm!("ld.global.cs.v4.f32 {{{a},{b},{c},{d}}},[{p}];",
        a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
        p=in(reg64)p,options(nostack));
            v[i * 4] = a;
            v[i * 4 + 1] = b;
            v[i * 4 + 2] = c;
            v[i * 4 + 3] = d;
        },
        0,
        1,
        2,
        3,
        4,
        5,
        6
    );
    if bias == RAW {
        let p = state.add((base + vector::<WARPS>(tid) + 14336) as usize);
        let (a, b, c, d): (f32, f32, f32, f32);
        asm!("ld.global.cs.v4.f32 {{{a},{b},{c},{d}}},[{p}];",
        a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
        p=in(reg64)p,options(nostack));
        v[28] = a;
        v[29] = b;
        v[30] = c;
        v[31] = d;
    } else {
        expand!(
            lane,
            {
                let mut bits = 0u32;
                expand!(
                    i,
                    {
                        let j = i * 4 + lane;
                        let x = v[j].to_bits();
                        bits |= ((x >> 27) & 15) << (4 * i);
                        v[j] = f32::from_bits((x & 0x87ffffff).wrapping_add(bias));
                    },
                    0,
                    1,
                    2,
                    3,
                    4,
                    5,
                    6
                );
                v[28 + lane] = f32::from_bits(bits.rotate_right(1).wrapping_add(bias));
            },
            0,
            1,
            2,
            3
        );
    }
    v
}

#[inline(always)]
pub(super) unsafe fn encode<const WARPS: u32>(
    state: *mut f32,
    base: u32,
    tid: u32,
    meta: *mut u32,
    mut v: [f32; 32],
) {
    let bias = window(&v);
    // (tid & 24) selects byte 0, 1, 2 or 3 of the warp header.
    let word = ((bias >> 23) & 255) << (tid & 24);
    let flags: u32;
    asm!("redux.sync.or.b32 {y},{x},0xffffffff;",x=in(reg32)word,y=out(reg32)flags,options(nostack));
    if tid % 32 == 0 {
        *meta = flags;
    }
    // Subtracting the bias frees bits 27..30. Rotate the final
    // four words left by one to put their signs in bit zero, then
    // scatter their seven nibbles across the first seven vectors.
    if bias != RAW {
        expand!(
            lane,
            {
                let tail = v[28 + lane].to_bits().wrapping_sub(bias).rotate_left(1);
                expand!(
                    i,
                    {
                        let j = i * 4 + lane;
                        let x = v[j].to_bits().wrapping_sub(bias);
                        v[j] = f32::from_bits(x | (((tail >> (4 * i)) & 15) << 27));
                    },
                    0,
                    1,
                    2,
                    3,
                    4,
                    5,
                    6
                );
            },
            0,
            1,
            2,
            3
        );
    }
    expand!(
        i,
        {
            if i != 7 || bias == RAW {
                let p = state.add((base + vector::<WARPS>(tid) + 2048 * i as u32) as usize);
                asm!("st.global.v4.f32 [{p}],{{{a},{b},{c},{d}}};",
               p=in(reg64)p,a=in(reg32)v[4*i],b=in(reg32)v[4*i+1],
               c=in(reg32)v[4*i+2],d=in(reg32)v[4*i+3],options(nostack));
            }
        },
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7
    );
}
// SAFETY: Exactly one 512-thread CTA per (head, slot) with an aligned
// contiguous [slots,32,128,128] allocation in private vector order.
// All lanes must finish reading the head before any lane changes layout.
#[inline(always)]
unsafe fn restore<const WARPS: u32>(state: *mut f32, records: *mut f32) {
    let tid = _thread_idx_x();
    let base = (_block_idx_y() * 32 + _block_idx_x()) * 16384;
    let col = (tid / 32) * 8 + tid % 8;
    let band = (tid / 8) % 4;
    let values = decode::<WARPS>(state, base, tid, meta_ptr(records, base / 16384, tid));
    barrier();
    each!(j, {
        *state.add((base + band * 128 + col + j as u32 * 512) as usize) = values[j];
    });
}

// Used only for first-use qualification and independent bit pattern tests.
// The same exclusive buffers and grid apply as for the release kernel.
#[inline(always)]
unsafe fn pack<const WARPS: u32>(state: *mut f32, records: *mut f32) {
    let tid = _thread_idx_x();
    let base = (_block_idx_y() * 32 + _block_idx_x()) * 16384;
    let col = (tid / 32) * 8 + tid % 8;
    let band = (tid / 8) % 4;
    let mut values = [0f32; 32];
    each!(j, {
        values[j] = *state.add((base + band * 128 + col + j as u32 * 512) as usize);
    });
    barrier();
    encode::<WARPS>(
        state,
        base,
        tid,
        meta_ptr(records, base / 16384, tid),
        values,
    );
}

macro_rules! convert {
    ($name:ident,$op:ident,$warps:literal) => {
        // WARPS selects the layout. Conversions always launch 512
        // threads so even the raw and vector permutations are local.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(state: *mut f32, records: *mut f32) {
            $op::<$warps>(state, records);
        }
    };
}
convert!(batch_delta_restore_e8, restore, 16);
convert!(batch_delta_pack_e8, pack, 16);
convert!(batch_delta_restore_e8_w4, restore, 4);
convert!(batch_delta_pack_e8_w4, pack, 4);
