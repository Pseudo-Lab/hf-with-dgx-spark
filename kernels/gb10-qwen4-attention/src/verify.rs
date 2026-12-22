//! One warp updates 8 adjacent columns in the exact 4x4x8 ATen order.
use super::tiles::{barrier, ld, lv, st};
use core::arch::{asm, nvptx::*};
#[inline(always)]
unsafe fn plus(a: f32, b: f32) -> f32 {
    let y: f32;
    asm!("add.rn.f32 {y},{a},{b};",y=out(reg32)y,a=in(reg32)a,b=in(reg32)b,options(nostack,nomem,pure));
    y
}
#[inline(always)]
unsafe fn times(a: f32, b: f32) -> f32 {
    let y: f32;
    asm!("mul.rn.f32 {y},{a},{b};",y=out(reg32)y,a=in(reg32)a,b=in(reg32)b,options(nostack,nomem,pure));
    y
}
#[inline(always)]
unsafe fn mul4(a: [f32; 4], b: f32) -> [f32; 4] {
    a.map(|x| times(x, b))
}

#[inline(always)]
unsafe fn read4(src: *const u16, i: u32) -> [f32; 4] {
    let a: u32;
    let b: u32;
    asm!("ld.global.v2.u32 {{{a},{b}}},[{p}];",p=in(reg64)src.add(i as usize),a=out(reg32)a,b=out(reg32)b,options(nostack,readonly,pure));
    [a << 16, a & 0xffff0000, b << 16, b & 0xffff0000].map(f32::from_bits)
}
#[inline(always)]
unsafe fn shuffle<const D: u32>(x: f32) -> f32 {
    let y: f32;
    asm!("shfl.sync.bfly.b32 {y},{x},{d},31,0xffffffff;",y=out(reg32)y,x=in(reg32)x,d=const D,options(nostack));
    y
}

#[inline(always)]
unsafe fn b16(p: *const u16, i: u32) -> f32 {
    f32::from_bits((*p.add(i as usize) as u32) << 16)
}
#[inline(always)]
unsafe fn unit(p: *const u16, i: u32) -> [f32; 4] {
    let x = read4(p, i);
    let a = x.map(|v| times(v, v));
    let v = plus(plus(plus(a[0], a[1]), a[2]), a[3]);
    let v = plus(v, shuffle::<16>(v));
    let v = plus(v, shuffle::<8>(v));
    let v = plus(v, shuffle::<4>(v));
    let v = plus(v, shuffle::<2>(v));
    let v = plus(v, shuffle::<1>(v));
    let inv: f32;
    asm!("rsqrt.approx.f32 {y},{x};",y=out(reg32)inv,x=in(reg32)plus(v,1.0e-6),options(nostack,nomem,pure));
    mul4(x, inv)
}
#[inline(always)]
unsafe fn round(x: f32) -> u16 {
    let y: u16;
    asm!("cvt.rn.bf16.f32 {y},{v};",y=out(reg16)y,v=in(reg32)x,options(nostack,nomem,pure));
    y
}
#[inline(always)]
unsafe fn reduce(x: [f32; 4]) -> f32 {
    let v = plus(plus(plus(x[0], x[1]), x[2]), x[3]);
    let v = plus(v, shuffle::<16>(v));
    let v = plus(v, shuffle::<8>(v));
    plus(v, 0.0)
}
macro_rules! expand {
    ($idx:ident,$body:block,$($j:literal),+)=>{$({let $idx:usize=$j;$body})+};
}
macro_rules! each {
    ($idx:ident,$body:block) => {
        expand!(
            $idx, $body, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
            21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        )
    };
}

#[path = "state_bits.rs"]
mod state_bits;

// One warp per step stages normalized vectors in shared memory.
#[inline(always)]
unsafe fn stage(
    x: *const u16,
    ab: *const u16,
    table: *const f32,
    keys: *const u32,
    sigmoid: *const u16,
    h: u32,
    step: u32,
    lane: u32,
    sm: u32,
) {
    let src = step * 8192 + (h / 2) * 128 + lane * 4;
    let normq = mul4(unit(x, src), 0.08838834764831845);
    let normk = unit(x, src + 2048);
    let a = *ab.add((step * 64 + h) as usize);
    let b = *ab.add((step * 64 + 32 + h) as usize);
    let beta = b16(sigmoid, b as u32);
    let idx = *keys.add(a as usize);
    let decay = *table.add((idx * 32 + h) as usize);
    // Four padded planes hold Q and K in the original reduction order.
    {
        let z = sm + step * 1168;
        for i in 0..4 {
            st(z + lane * 4 + i * 144, normq[i as usize].to_bits());
            st(z + 576 + lane * 4 + i * 144, normk[i as usize].to_bits());
        }
        if lane == 0 {
            st(z + 1152, beta.to_bits());
            st(z + 1156, decay.to_bits());
        }
    }
}

#[inline(always)]
unsafe fn initial(p: *const f32) -> f32 {
    let y: f32;
    asm!("ld.global.cs.f32 {y},[{p}];",y=out(reg32)y,p=in(reg64)p,options(nostack,readonly,pure));
    y
}
#[inline(always)]
unsafe fn row32(base: u32) -> [f32; 32] {
    let mut x = [0f32; 32];
    expand!(
        i,
        {
            let v = lv(base + i as u32 * 16).map(f32::from_bits);
            expand!(
                j,
                {
                    x[4 * i + j] = v[j];
                },
                0,
                1,
                2,
                3
            );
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
    x
}

#[inline(always)]
unsafe fn update<const WARPS: u32, const CAP: u32, const LEAVES: bool>(
    x: *const u16,
    ab: *const u16,
    state: *mut f32,
    output: *mut u16,
    past: *mut f32,
    table: *const f32,
    keys: *const u32,
    sigmoid: *const u16,
    command: *const u32,
    carry: *mut f32,
    sm: u32,
    control: u64,
) {
    let tid = _thread_idx_x();
    let local = tid / 32;
    let lane = tid % 32;
    let warp = _block_idx_x() * WARPS + local;
    let h = warp / 16;
    let col = (warp % 16) * 8 + lane % 8;
    let band = lane / 8;
    let n = control as u32;
    // Rows [0,stem) are a chain. Each later row is a separate child
    // of the last stem row. Nothing speculatively writes the live state.
    let stem = (control >> 32) as u32;
    if LEAVES && (!(3..=8).contains(&n) || stem == 0 || stem > n - 2) {
        return;
    }
    // A blocked speculative verifier keeps two 16-step banks. All
    // CTAs observe one immutable device command for the entire layer.
    // With CAP==0 the original verifier never writes the input state
    // and does not consult the command.
    let word = if CAP == 0 { 0 } else { *command };
    let old = word & 31;
    let bank = (word >> 5) & 1;
    let flush = (word & 64) != 0;
    // The 16-row variant handles variable short drafts as well as long
    // suffixes. The fixed-cohort kernels retain constant-trip loops.
    let invalid = if CAP == 16 {
        !(2..=8).contains(&n) && n != 16
    } else {
        n != CAP
    };
    if CAP != 0 && (word >= 128 || invalid || old > 16 || (!flush && old + n > 16)) {
        return;
    }
    let base = if flush {
        (bank ^ 1) * 16
    } else {
        bank * 16 + old
    };
    let prev = past.add(((bank * 16 * 32 + h) * 260) as usize);
    let deferred = sm + CAP * 1168;
    let start = (h * 128 + band) * 128 + col;
    let mut tile = [0f32; 32];
    each!(j, {
        tile[j] = initial(state.add((start + j as u32 * 512) as usize));
    });
    {
        let mut step = local;
        while step < n {
            stage(x, ab, table, keys, sigmoid, h, step, lane, sm);
            step += WARPS;
        }
        // Old keys come only from a fully committed prefix. The next
        // candidate range is either disjoint in this bank or located
        // in the other bank. No cross-CTA barrier is needed.
        let mut saved = local;
        while saved < old {
            let row = prev.add((saved * 32 * 260) as usize);
            for i in 0..4 {
                st(
                    deferred + saved * 576 + lane * 4 + i * 144,
                    (*row.add((lane * 4 + i) as usize)).to_bits(),
                );
            }
            saved += WARPS;
        }
        barrier();
    }
    let mut before = 0;
    while before < old {
        let v = prev.add((before * 32 * 260) as usize);
        let delta = *v.add((128 + col) as usize);
        let factor = *v.add(256);
        let k = row32(deferred + before * 576 + band * 144);
        each!(j, {
            tile[j] = plus(times(tile[j], factor), times(k[j], delta));
        });
        before += 1;
    }
    // Each (head, row, column) has a single owner. Save only the
    // already accepted prefix, never a speculative update.
    if flush {
        each!(j, {
            *state.add((start + j as u32 * 512) as usize) = tile[j];
        });
    }
    let past = past.add((base * 32 * 260) as usize);
    let mut step = 0;
    while step < n {
        let parent = tile;
        let base = (step * 32 + h) * 260;
        let record = past.add(base as usize);
        let y = sm + step * 1168;
        let beta = f32::from_bits(ld(y + 1152));
        let decay = f32::from_bits(ld(y + 1156));
        let value = b16(x, step * 8192 + 4096 + h * 128 + col);
        let mut partial = [0.0f32; 4];
        let k = row32(y + 576 + band * 144);
        // Reduce rows band + 4*j. Four accumulators each cover eight
        // elements, then reduce across the four bands in the same order.
        each!(j, {
            tile[j] = times(tile[j], decay);
            partial[j % 4] = plus(partial[j % 4], times(tile[j], k[j]));
        });
        let delta = times(plus(value, -reduce(partial)), beta);
        let mut inner = [0.0f32; 4];
        let q = row32(y + band * 144);
        each!(j, {
            tile[j] = plus(tile[j], times(k[j], delta));
            inner[j % 4] = plus(inner[j % 4], times(tile[j], q[j]));
        });
        // Keep the exact parent in registers. Reversing a rounded
        // decay and rank-one update would not recover its bits.
        if LEAVES && step >= stem {
            tile = parent;
        }
        let result = reduce(inner);
        if band == 0 {
            *output.add(((step * 32 + h) * 128 + col) as usize) = round(result);
        }
        // Every column and every head has exactly one writer. The verifier
        // may replay any accepted prefix without retaining a full state per token.
        if band == 0 {
            *record.add(col as usize) = f32::from_bits(ld(y + 576 + col % 4 * 144 + col / 4 * 4));
            *record.add((128 + col) as usize) = delta;
            if col == 0 {
                *record.add(256) = decay;
            }
        }
        step += 1;
    }
    // Each (head, row, column) has one owner. This is a private
    // speculative checkpoint, not a write into the live state.
    if !carry.is_null() {
        each!(j, {
            *carry.add((start + j as u32 * 512) as usize) = tile[j];
        });
    }
}
macro_rules! window {
    ($name:ident,$warps:literal,$capacity:literal,$fork:literal) => {
        // One CTA covers consecutive 8-column groups within one head.
        // Caller guarantees 1 <= (control as u32) <= capacity, full CTA, FP32
        // transition tables and 8-byte alignment for adjacent BF16 loads.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x:*const u16,ab:*const u16,state:*const f32,output:*mut u16,past:*mut f32,
            table:*const f32,keys:*const u32,sigmoid:*const u16,control:u64
        ) {
            let sm:u32;
            asm!("{{.shared .align 16 .b8 slab[{bytes}];mov.u32 {p},slab;}}",
                bytes=const 1168*$capacity,p=out(reg32)sm,options(nostack));
            update::<$warps,0,$fork>(x,ab,state as *mut f32,output,past,table,keys,sigmoid,core::ptr::null(),core::ptr::null_mut(),sm,control);
        }
    };
}
window!(verify8, 8, 8, false);
window!(verify16, 16, 16, false);
// SAFETY: same physical rows as verify8. Low word n is 3..8, high
// word stem is 1..n-2. Filter each leaf using the parent's history.
// The caller commits only a prefix and at most one leaf.
window!(verify_leaves, 8, 8, true);

// SAFETY: Launch 128 blocks of 128 threads with the same arguments
// as verify16 at n=16 and a fresh, disjoint FP32 [1,32,128,128]
// destination. Keep all 16 rank-one records, since a rejection can
// still occur anywhere before the end of this stripe.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn carry16(
    x: *const u16,
    ab: *const u16,
    state: *const f32,
    output: *mut u16,
    past: *mut f32,
    table: *const f32,
    keys: *const u32,
    sigmoid: *const u16,
    carry: *mut f32,
) {
    let sm: u32;
    asm!("{{.shared .align 16 .b8 slab[18688];mov.u32 {p},slab;}}",
        p=out(reg32)sm,options(nostack));
    update::<4, 0, false>(
        x,
        ab,
        state as *mut f32,
        output,
        past,
        table,
        keys,
        sigmoid,
        core::ptr::null(),
        carry,
        sm,
        16,
    );
}

macro_rules! deferred {
    ($name:ident,$warps:literal,$capacity:literal,$fork:literal) => {
        // SAFETY: same checked layout as verify8, with a writable
        // FP32 state, two private [16,32,260] FP32 banks and a read-only
        // device word. CAP alone bounds the dynamic defer_flex entry.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x:*const u16,ab:*const u16,state:*mut f32,output:*mut u16,past:*mut f32,
            table:*const f32,keys:*const u32,sigmoid:*const u16,command:*const u32,control:u64
        ) {
            let sm:u32;
            asm!("{{.shared .align 16 .b8 slab[{bytes}];mov.u32 {p},slab;}}",
                bytes=const 1168*$capacity+576*16,p=out(reg32)sm,options(nostack));
            update::<$warps,$capacity,$fork>(x,ab,state,output,past,table,keys,sigmoid,command,core::ptr::null_mut(),sm,control);
        }
    };
}
deferred!(defer4, 4, 4, false);
deferred!(defer8, 4, 8, false);
deferred!(defer_flex, 4, 16, false);
// As for defer_flex. The high word names a stem of 1..6 positions.
// Reserve the physical width, including both mutually exclusive leaves.
// Only the accepted path may advance the bank's logical length.
deferred!(defer_leaves, 4, 16, true);

// One CTA owns one whole head. In the private vector layout, the
// four running partial sums for a lane are adjacent. For i in 0..8,
// [i, tid, j] directly addresses recurrence rows (4*i+j)*4+band.
// Only the physical addresses change. Reduction order is unchanged.
#[inline(always)]
unsafe fn load_groups(state: *const f32, base: u32, tid: u32) -> [f32; 32] {
    let mut values = [0f32; 32];
    expand!(
        i,
        {
            let p = state.add((base + tid * 4 + 2048 * i as u32) as usize);
            let (a, b, c, d): (f32, f32, f32, f32);
            asm!("ld.global.cs.v4.f32 {{{a},{b},{c},{d}}},[{p}];",
            a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,
            p=in(reg64)p,options(nostack));
            values[4 * i] = a;
            values[4 * i + 1] = b;
            values[4 * i + 2] = c;
            values[4 * i + 3] = d;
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
    values
}

#[inline(always)]
unsafe fn save_groups(state: *mut f32, base: u32, tid: u32, values: [f32; 32]) {
    expand!(
        i,
        {
            let p = state.add((base + tid * 4 + 2048 * i as u32) as usize);
            asm!("st.global.v4.f32 [{p}],{{{a},{b},{c},{d}}};",
            p=in(reg64)p,a=in(reg32)values[4*i],b=in(reg32)values[4*i+1],
            c=in(reg32)values[4*i+2],d=in(reg32)values[4*i+3],options(nostack));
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
#[no_mangle]
pub unsafe extern "ptx-kernel" fn batch_delta_restore(state: *mut f32) {
    let tid = _thread_idx_x();
    let base = (_block_idx_y() * 32 + _block_idx_x()) * 16384;
    let col = (tid / 32) * 8 + tid % 8;
    let band = (tid / 8) % 4;
    let values = load_groups(state, base, tid);
    barrier();
    each!(j, {
        *state.add((base + band * 128 + col + j as u32 * 512) as usize) = values[j];
    });
}

// A slot owns its entire [32,128,128] state. Replay at most LIMIT-1 pending
// updates, preserving the explicit FP32 product and sum at each step.
// The caller either commits this step or saves its rank-one factors. No
// program reads another program's in-flight update, including on a commit.
#[inline(always)]
unsafe fn independent<
    const WARPS: u32,
    const LIMIT: u32,
    const VECTOR: bool,
    const EXPONENTS: bool,
>(
    x: *const u16,
    ab: *const u16,
    state: *mut f32,
    out: *mut u16,
    records: *mut f32,
    table: *const f32,
    keys: *const u32,
    sigmoid: *const u16,
    command: *const u32,
    sm: u32,
) {
    let tid = _thread_idx_x();
    let lane = tid % 32;
    let warp = _block_idx_x() * WARPS + tid / 32;
    let h = warp / 16;
    let slot = _block_idx_y();
    let col = (warp % 16) * 8 + lane % 8;
    let band = lane / 8;
    let base = (slot * 32 + h) * 16384;
    let addr = base + band * 128 + col;
    let index = if EXPONENTS && WARPS == 4 {
        (warp % 16) * 32 + lane
    } else {
        tid
    };
    let header = if EXPONENTS {
        state_bits::meta_ptr(records, slot * 32 + h, index)
    } else {
        core::ptr::null_mut()
    };
    let mode = *command;
    let mut tile = if EXPONENTS && WARPS == 4 {
        [0f32; 32]
    } else if VECTOR && mode & (2 * LIMIT) != 0 {
        if EXPONENTS {
            state_bits::decode::<WARPS>(state, base, tid, header)
        } else {
            load_groups(state, base, tid)
        }
    } else {
        let mut raw = [0f32; 32];
        each!(j, {
            raw[j] = initial(state.add((addr + j as u32 * 512) as usize));
        });
        raw
    };
    let x = x.add((slot * 8192) as usize);
    let ab = ab.add((slot * 64) as usize);

    let debt = mode & (LIMIT - 1);
    // Never save past the allocated plane count, even on a bad command.
    let commit = (if VECTOR {
        mode & LIMIT != 0
    } else {
        mode >= LIMIT
    }) || debt == LIMIT - 1;
    // Plane-major records permit the existing ordered commit to finalize
    // incomplete groups. The grid y dimension is the exact number of slots.
    let records = records.add(((slot * 32 + h) * 260) as usize);
    let stride = _grid_dim_y() * 32 * 260;
    if EXPONENTS && WARPS == 4 {
        // A stripe owns eight adjacent columns per warp. Warp zero stages
        // the new query. The three others cover up to seven saved keys.
        if tid < 32 {
            stage(x, ab, table, keys, sigmoid, h, 0, lane, sm);
        } else {
            let mut step = tid / 32 - 1;
            while step < debt {
                let key = records.add((stride * step) as usize);
                let target = sm + 1168 + step * 576;
                for t in 0..4 {
                    st(
                        target + lane * 4 + t * 144,
                        (*key.add((lane * 4 + t) as usize)).to_bits(),
                    );
                }
                step += 3;
            }
        }
        // Issue the column-local reads after staging to shorten the
        // lifetime of 32 FP32 registers across the staging loop.
        if mode & (2 * LIMIT) != 0 {
            tile = state_bits::decode::<WARPS>(state, base, index, header);
        } else {
            each!(j, {
                tile[j] = initial(state.add((addr + j as u32 * 512) as usize));
            });
        }
    } else if tid < 32 {
        stage(x, ab, table, keys, sigmoid, h, 0, lane, sm);
    } else if tid / 32 <= debt {
        let step = tid / 32 - 1;
        let key = records.add((stride * step) as usize);
        let target = sm + 1168 + step * 576;
        for t in 0..4 {
            st(
                target + lane * 4 + t * 144,
                (*key.add((lane * 4 + t) as usize)).to_bits(),
            );
        }
    }
    barrier();
    let mut step = 0;
    while step < debt {
        let prev = records.add((stride * step) as usize);
        let delta = *prev.add((128 + col) as usize);
        let factor = *prev.add(256);
        let k = row32(sm + 1168 + step * 576 + band * 144);
        each!(j, {
            tile[j] = plus(times(tile[j], factor), times(k[j], delta));
        });
        step += 1;
    }
    let beta = f32::from_bits(ld(sm + 1152));
    let decay = f32::from_bits(ld(sm + 1156));
    let value = b16(x, 4096 + h * 128 + col);
    let k = row32(sm + 576 + band * 144);
    let mut partial = [0f32; 4];
    each!(j, {
        tile[j] = times(tile[j], decay);
        partial[j % 4] = plus(partial[j % 4], times(tile[j], k[j]));
    });
    let delta = times(plus(value, -reduce(partial)), beta);
    let q = row32(sm + band * 144);
    let mut sums = [0f32; 4];
    each!(j, {
        tile[j] = plus(tile[j], times(k[j], delta));
        sums[j % 4] = plus(sums[j % 4], times(tile[j], q[j]));
    });
    let result = reduce(sums);
    if band == 0 {
        *out.add(((slot * 32 + h) * 128 + col) as usize) = round(result);
    }
    if commit {
        // The initial command (LIMIT) performs an ordinary one-step
        // update for eager warmup and graph preflight. The first full
        // period converts in place. Later periods use the same addresses.
        if VECTOR && mode != LIMIT {
            if mode & (2 * LIMIT) == 0 {
                barrier();
            }
            if EXPONENTS {
                state_bits::encode::<WARPS>(state, base, index, header, tile);
            } else {
                save_groups(state, base, tid, tile);
            }
        } else {
            each!(j, {
                *state.add((addr + j as u32 * 512) as usize) = tile[j];
            });
        }
    } else if band == 0 {
        let dst = records.add((stride * debt) as usize);
        *dst.add(col as usize) = f32::from_bits(ld(sm + 576 + col % 4 * 144 + col / 4 * 4));
        *dst.add((128 + col) as usize) = delta;
        if col == 0 {
            *dst.add(256) = decay;
        }
    }
}

macro_rules! batch {
    ($name:ident,$warps:literal,$limit:literal,$vector:literal) => {
        batch!($name,$warps,$limit,$vector,false);
    };
    ($name:ident,$warps:literal,$limit:literal,$vector:literal,$exponents:literal) => {
        const _: () = assert!(!$exponents || $vector);
        const _: () = assert!(!$vector || ($limit==8 && ($warps==16 || ($warps==4 && $exponents))));
        // Each CTA owns whole output columns. Only the striped layout
        // needs multiple saved keys per staging warp.
        const _: () = assert!(($limit <= $warps || ($exponents && $warps==4)) && ($limit & ($limit - 1)) == 0 && 16 % $warps == 0);
        // Arguments are aligned contiguous tensors validated before capture.
        // Grid = [512/WARPS, slots, 1], block = [32*WARPS, 1, 1].
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x:*const u16,ab:*const u16,state:*mut f32,out:*mut u16,records:*mut f32,
            table:*const f32,keys:*const u32,sigmoid:*const u16,command:*const u32
        ) {
            let sm:u32;
            asm!("{{.shared .align 16 .b8 batch_slab[{bytes}];mov.u32 {p},batch_slab;}}",
                bytes=const 1168+($limit-1)*576,p=out(reg32)sm,options(nostack));
            independent::<$warps,$limit,$vector,$exponents>(x,ab,state,out,records,table,keys,sigmoid,command,sm);
        }
    };
}
batch!(batch_delta4, 4, 4, false);
batch!(batch_delta8, 8, 4, false);
batch!(batch_delta16, 16, 4, false);
batch!(batch_delta16_l8, 16, 8, false);
batch!(batch_delta16_l16, 16, 16, false);

batch!(batch_delta16_v8, 16, 8, true);
batch!(batch_delta16_e8, 16, 8, true, true);
batch!(batch_delta4_e8, 4, 8, true, true);
