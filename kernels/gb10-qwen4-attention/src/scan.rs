//! Persistent single-request FP32 DeltaNet scan on NVIDIA GB10.
//!
//! Each CTA owns 32 value columns of one head for every 64-token chunk.
//! The state never leaves the CTA until the final step. All four matrix
//! products follow the original sequence of scalar FP32 fused operations.
//! Each epilogue rounds separately after its dot product concludes.
use super::tiles::*;
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn add(a: f32, b: f32) -> f32 {
    let out: f32;
    asm!("add.rn.f32 {o},{a},{b};",a=in(reg32)a,b=in(reg32)b,o=out(reg32)out,options(nomem,nostack,pure));
    out
}
// The two K=64 SGEMMs return +0 for a negative zero dot. A last
// product can round to -0 even after starting from +0. Restore the
// epilogue after (never inside) these dots. The two K=128 SGEMMs
// preserve -0 on this backend and must skip this adjustment.
#[inline(always)]
unsafe fn finish_dot(x: f32) -> f32 {
    add(x, 0.0)
}
#[inline(always)]
unsafe fn mul(a: f32, b: f32) -> f32 {
    let out: f32;
    asm!("mul.rn.f32 {o},{a},{b};",a=in(reg32)a,b=in(reg32)b,o=out(reg32)out,options(nomem,nostack,pure));
    out
}
#[inline(always)]
unsafe fn pair(a: f32, b: f32) -> u32 {
    let o: u32;
    asm!("cvt.rn.bf16x2.f32 {o},{b},{a};",a=in(reg32)a,b=in(reg32)b,o=out(reg32)o,options(nomem,nostack,pure));
    o
}
#[inline(always)]
unsafe fn publish(out: *mut u32, n: u32, v: [f32; 4]) {
    let a = pair(v[0], v[1]);
    let b = pair(v[2], v[3]);
    asm!("st.global.v2.u32 [{p}],{{{a},{b}}};",p=in(reg64)out.add(n as usize),a=in(reg32)a,b=in(reg32)b,options(nostack));
}
type Tile = [[f32; 4]; 4];

#[inline(always)]
unsafe fn step(acc: &mut Tile, a: [f32; 4], b: [f32; 4]) {
    for i in 0..4 {
        for j in 0..4 {
            acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
    }
}
#[inline(always)]
unsafe fn row4(a: *const u32, i: u32, stride: u32) -> Tile {
    [
        get4(a, i),
        get4(a, i + stride),
        get4(a, i + 2 * stride),
        get4(a, i + 3 * stride),
    ]
}
#[inline(always)]
fn column(v: &Tile, k: usize) -> [f32; 4] {
    [v[0][k], v[1][k], v[2][k], v[3][k]]
}

// Expand consecutive groups of four K coordinates. This gives ptxas
// access to independent loads without splitting a dot product across lanes.
macro_rules! panels {
    ($idx:ident, $body:block, $($v:literal),+) => {
        $({ let $idx:u32=$v; $body })+
    };
}

// A different order for the same 32 heads x four disjoint slices.
// The second variant visits all heads before the next 32-column slice
// and expands 32 FP32 terms per iteration in both halves of the scan.
// Neither variant splits a reduction or combines its epilogues.
// Every first-chunk projection starts with +0 and multiplies by
// exactly +0. For finite coefficients fma.rn(x, +0, +0) is +0,
// including negative zero and subnormals. Keep the full original
// arithmetic for the entire CTA on either infinity or any NaN.
//
// Both 64x128 planes occupy the same contiguous span in memory,
// even though keys are stored transposed. Shift the sign out and
// compare magnitudes as integers so that signaling NaNs are covered.
#[inline(always)]
unsafe fn all_finite(q: *const u32, keys: *const u32, a0: u32) -> bool {
    let mut high = 0u32;
    let base = a0 + _thread_idx_x() * 4;
    let peak = |a: [u32; 4]| (a[0] << 1).max(a[1] << 1).max((a[2] << 1).max(a[3] << 1));
    for j in 0..4 {
        panels!(
            off,
            {
                let i = base + (4 * j + off) * 512;
                let queries = peak(global(q, i));
                let solved = peak(global(keys, i));
                high = high.max(queries.max(solved));
            },
            0,
            1,
            2,
            3
        );
    }
    let skip: u32;
    // Every thread reaches this barrier or none does.
    asm!("{{.reg .pred p,finite;
        setp.lt.u32 p,{maximum},0xff000000;
        bar.red.and.pred finite,0,p;
        selp.u32 {skip},1,0,finite;
    }}", maximum=in(reg32)high, skip=out(reg32)skip,options(nostack));
    skip != 0
}

macro_rules! entry {
    ($name:ident,$heads:literal,$fresh:literal,$zero:literal,$flat:literal) => {
        /// SAFETY: the host supplies [128 blocks, 128 threads] on the current GB10,
        /// and 256..32768 tokens of a single sequence. The four input planes have
        /// 32 * ceil(tokens/64) dense 64 x 128 FP32 tiles. Only keys and values
        /// are column-major. Intra has a 64 x 64 tile and decay one scalar per
        /// head and chunk. State is [32,128,128] and output [tokens,32,128].
        /// The batched short path has grid.y independent rows of exactly 64
        /// or 128 padded tokens. The same shapes apply to each row separately.
        /// For the three fresh row scans, init points to private u32 triples
        /// (token, length, first chunk), one per grid.y. All planes are
        /// [chunk,head,...] and control is the total number of chunks.
        /// In delta_scan_flat, control also holds the physical output length
        /// in its upper word. The row's token offset and real length describe
        /// a disjoint output slice. Input planes still use padded chunks.
        /// Chunks for different rows are disjoint. Each row starts at +0.
        /// All vectors are 16-byte aligned. Outputs use separate fresh storage.
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            q: *const u32,
            k: *const u32,
            keys: *const u32,
            values: *const u32,
            intra: *const u32,
            decay: *const f32,
            init: *const u32,
            final_state: *mut u32,
            out: *mut u32,
            control: u64,
        ) {
            run::<$heads, $fresh, $zero, $flat>(
                q,
                k,
                keys,
                values,
                intra,
                decay,
                init,
                final_state,
                out,
                control,
            )
        }
    };
}
entry!(delta_scan, false, false, false, false);
entry!(delta_scan_heads, true, false, false, false);
entry!(delta_scan_rows, false, true, false, false);
entry!(delta_scan_start, false, true, true, false);
entry!(delta_scan_flat, false, true, true, true);

#[inline(always)]
unsafe fn run<const HEADS: bool, const FRESH: bool, const ZERO: bool, const FLAT: bool>(
    q: *const u32,
    k: *const u32,
    keys: *const u32,
    values: *const u32,
    intra: *const u32,
    decay: *const f32,
    init: *const u32,
    final_state: *mut u32,
    out: *mut u32,
    control: u64,
) {
    const D: u32 = 32;
    // Existing single-sequence calls use grid.y=1, with no offset.
    // The short path uses a fully padded 64 or 128 tokens per row.
    let s = _block_idx_y() as usize;
    let (offset, dest, n) = if FRESH {
        let length = *init.add(s * 3 + 1);
        let first = *init.add(s * 3 + 2);
        let available = if FLAT { control as u32 as u64 } else { control };
        if !(33..=128).contains(&length) || available > 32 {
            return;
        }
        let count = (length + 63) / 64;
        if first as u64 + count as u64 > available {
            return;
        }
        let source = first as usize * 64;
        if FLAT {
            let token = *init.add(s * 3);
            let total = control >> 32;
            if total > available * 64 || token as u64 + length as u64 > total {
                return;
            }
            // The state includes all 64 rows of the last chunk. Its
            // padded tail has no destination in the output tensor.
            (source, token as usize, length)
        } else {
            (source, source, count * 64)
        }
    } else {
        (s * control as usize, s * control as usize, control as u32)
    };
    let q = q.add(offset * 4096);
    let k = k.add(offset * 4096);
    let keys = keys.add(offset * 4096);
    let values = values.add(offset * 4096);
    let intra = intra.add(offset * 2048);
    let decay = decay.add(offset / 2);
    let init = if FRESH { init } else { init.add(s * 524288) };
    let final_state = final_state.add(s * 524288);
    let out = out.add(dest * 2048);
    let sm: u32;
    asm!("{{.shared .align 16 .b8 scan_s[24576]; mov.u32 {p},scan_s;}}",p=out(reg32)sm,options(nostack));
    let chunks = (n + 63) / 64;
    let t = _thread_idx_x();
    let x = _block_idx_x();
    let block = if HEADS {
        (x % 32) * (128 / D) + x / 32
    } else {
        x
    };
    let head = block / (128 / D);
    let row = t / (D / 4) * 4;
    let local = t % (D / 4) * 4;
    let col = block % (128 / D) * D + local;
    // A thread owns four token rows x four value columns, and the
    // corresponding eight state rows x four value columns.
    let r1 = row * 2;
    // The CTA shares 128x32 state and 64x32 corrected values.
    let delta_sm = sm + 128 * D * 4;
    for j in 0..8 {
        let s = if FRESH {
            [0u32; 4]
        } else {
            global(init, (head * 128 + r1 + j) * 128 + col)
        };
        store4(sm + ((r1 + j) * D + local) * 4, s);
    }
    barrier();
    for chunk in 0..chunks {
        let p = if FRESH {
            chunk * 32 + head
        } else {
            head * chunks + chunk
        };
        let a0 = p * 64 * 128;
        // The projections start at +0 and advance from K=0 to K=127.
        let mut pred = [[0.0f32; 4]; 4];
        let mut inter = [[0.0f32; 4]; 4];
        macro_rules! projection {
            ($c:expr) => {{
                let c = $c;
                let qa = row4(q, a0 + row * 128 + c, 128);
                macro_rules! stage1 {
                    ($j:literal) => {{
                        let idx = c + $j;
                        let a = get4(keys, a0 + idx * 64 + row);
                        let z = recv(sm + (idx * D + local) * 4);
                        step(&mut pred, a, z);
                        let y = column(&qa, $j);
                        step(&mut inter, y, z);
                    }};
                }
                stage1!(0);
                stage1!(1);
                stage1!(2);
                stage1!(3);
            }};
        }
        let skip = ZERO && chunk == 0 && all_finite(q, keys, a0);
        if HEADS {
            for base in 0..4 {
                panels!(
                    off,
                    {
                        projection!(base * 32 + off);
                    },
                    0,
                    4,
                    8,
                    12,
                    16,
                    20,
                    24,
                    28
                );
            }
        } else if !skip {
            for base in 0..8 {
                panels!(
                    off,
                    {
                        projection!(base * 16 + off);
                    },
                    0,
                    4,
                    8,
                    12
                );
            }
        }
        // Finish the prediction before subtracting it from the solved RHS.
        let v = row4(values, a0 + col * 64 + row, 64);
        for i in 0..4 {
            let mut corr = [0u32; 4];
            for j in 0..4 {
                corr[j] = add(v[j][i], -pred[i][j]).to_bits();
            }
            store4(delta_sm + ((row + i as u32) * D + local) * 4, corr);
        }
        barrier();
        // Attend within the chunk and form the update with a fresh +0.
        let mut local_y = [[0.0f32; 4]; 4];
        let mut lo = [[0.0f32; 4]; 4];
        let mut hi = [[0.0f32; 4]; 4];
        for base in 0..2 {
            panels!(
                off,
                {
                    let c = base * 32 + off;
                    let g0 = p * 64 * 64;
                    let g = row4(intra, g0 + row * 64 + c, 64);
                    macro_rules! stage2 {
                        ($j:literal) => {{
                            let idx = c + $j;
                            let u = get4(k, a0 + idx * 128 + r1);
                            let w = get4(k, a0 + idx * 128 + r1 + 4);
                            let z = recv(delta_sm + (idx * D + local) * 4);
                            let x = column(&g, $j);
                            step(&mut local_y, x, z);
                            step(&mut lo, u, z);
                            step(&mut hi, w, z);
                        }};
                    }
                    stage2!(0);
                    stage2!(1);
                    stage2!(2);
                    stage2!(3);
                },
                0,
                4,
                8,
                12,
                16,
                20,
                24,
                28
            );
        }
        let rate = *decay.add(p as usize);
        for i in 0..4 {
            let pos = chunk * 64 + row + i as u32;
            if pos < n {
                let mut y = [0.0f32; 4];
                for j in 0..4 {
                    y[j] = add(inter[i][j], finish_dot(local_y[i][j]));
                }
                publish(out, ((pos * 32 + head) * 128 + col) / 2, y);
            }
        }
        // Scaling the previous state rounds before the update is added.
        for i in 0..8 {
            let at = sm + ((r1 + i as u32) * D + local) * 4;
            let old = recv(at);
            let diff = if i < 4 { lo[i] } else { hi[i - 4] };
            let mut next = [0.0f32; 4];
            for j in 0..4 {
                next[j] = add(mul(old[j], rate), finish_dot(diff[j]));
            }
            store4(at, next.map(f32::to_bits));
        }
        barrier();
    }
    for j in 0..8 {
        save(
            final_state,
            (head * 128 + r1 + j) * 128 + col,
            recv(sm + ((r1 + j) * D + local) * 4),
        );
    }
}
