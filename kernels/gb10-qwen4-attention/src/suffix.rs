//! Decode a single time step per grid plane. One block owns 128 keys
//! and the eight heads that share one KV cache. Leave the prefix maxima
//! and the final FP32 recurrence in the same order as efficient attention.
use super::attend::{ex2, flip, mma8, pair, peak};
use super::tiles::{barrier, global, ld, save, st};
use core::arch::{asm, nvptx::*};

macro_rules! lanes {
    ($idx:ident,$body:block, $($value:expr),+) => {
        $({let $idx:usize=$value;$body})+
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
macro_rules! e16 {
    ($i:ident,$body:block) => {
        lanes!($i, $body, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    };
}
#[inline(always)]
unsafe fn permute<const K: u32>(x: u32, y: u32) -> u32 {
    let z: u32;
    asm!("prmt.b32 {v},{x},{y},{k};",v=out(reg32)z,x=in(reg32)x,y=in(reg32)y,k=const K,options(nomem,nostack,pure));
    z
}
#[inline(always)]
unsafe fn warp_any(test: bool) -> bool {
    let mask: u32;
    asm!("{{.reg .pred on; setp.ne.s32 on, {x}, 0; vote.sync.ballot.b32 {v}, on, 0xffffffff;}}",v=out(reg32)mask,x=in(reg32)test as u32,options(nostack));
    mask != 0
}
#[inline(always)]
unsafe fn vec2(x: *const u32) -> [u32; 2] {
    let a: u32;
    let b: u32;
    asm!("ld.global.v2.u32 {{{a},{b}}},[{addr}];",addr=in(reg64)x,a=out(reg32)a,b=out(reg32)b,options(nostack,readonly,pure));
    [a, b]
}
#[inline(always)]
unsafe fn transform(x: f32, valid: bool, real: bool) -> f32 {
    if real {
        let bias = if valid { 0.0f32 } else { f32::NEG_INFINITY };
        (x * 0.0625f32 + bias) * core::f32::consts::LOG2_E
    } else {
        f32::NEG_INFINITY
    }
}
#[inline(always)]
unsafe fn stripe(x: *const u32, row: u32, lane: u32, col: u32) -> [u32; 4] {
    let mut out = [0u32; 4];
    e4!(j, {
        out[j] = *x.add((row * 128 + col * 16 + j as u32 * 4 + lane) as usize);
    });
    out
}

#[inline(always)]
unsafe fn lane_max(mut v: f32) -> f32 {
    v = peak(v, flip::<4>(v));
    v = peak(v, flip::<8>(v));
    peak(v, flip::<16>(v))
}
// Transpose the inner 4 x 4 tile of u32s when inserting K. Each lane
// then reads one aligned 16-byte vector in the original MMA order.
#[inline(always)]
unsafe fn keys<const STRIPED: bool>(x: *const u32, row: u32, lane: u32, col: u32) -> [u32; 4] {
    if STRIPED {
        global(x, row * 128 + col * 16 + lane * 4)
    } else {
        stripe(x, row, lane, col)
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn query_tiles(
    q: *const u32,
    k: *const u32,
    mask: *const u8,
    read: *const u8,
    p: *const i64,
    l: *mut f32,
    t: *mut f32,
) {
    query::<false>(q, k, mask, read, p, l, t);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn query_striped(
    q: *const u32,
    k: *const u32,
    mask: *const u8,
    read: *const u8,
    p: *const i64,
    l: *mut f32,
    t: *mut f32,
) {
    query::<true>(q, k, mask, read, p, l, t);
}

// Keep K=8 instructions in increasing column order. The bit mask
// includes exceptional rows even when their additive bias is -inf.
#[inline(always)]
unsafe fn query<const STRIPED: bool>(
    q: *const u32,
    k: *const u32,
    mask: *const u8,
    read: *const u8,
    p: *const i64,
    l: *mut f32,
    t: *mut f32,
) {
    let j = _block_idx_z();
    let tile = _block_idx_x();
    let g = _block_idx_y();
    let nt = _grid_dim_x();
    let cap = nt * 128;
    // The decoder reserves these consecutive positions before replay.
    let n = *p as u32 + j + 1;
    let m = (n + 127) / 128;
    if tile >= m {
        return;
    }
    let id = _thread_idx_x();
    let (u, r, w) = (id % 32 / 4, id % 4, id / 32);
    let head = g * 8 + 2 * r;
    let key = tile * 128 + w * 32 + u;
    let row = j * 16 + g * 8 + u;
    let mut active = [false; 4];
    let mut good = false;
    e4!(a, {
        let i = key + a as u32 * 8;
        active[a] = *read.add((j * cap + i) as usize) != 0 && i < n;
        good = good || active[a];
    });
    let mut scores = [[0.0f32; 4]; 2];
    // Collective across the 32 keys this warp owns.
    if warp_any(good) {
        e8!(b, {
            let qq = stripe(q, row, r, b as u32);
            e2!(a, {
                let line = g * cap + key + a as u32 * 16;
                let aa = if active[2 * a] {
                    keys::<STRIPED>(k, line, r, b as u32)
                } else {
                    [0u32; 4]
                };
                let bb = if active[2 * a + 1] {
                    keys::<STRIPED>(k, line + 8, r, b as u32)
                } else {
                    [0u32; 4]
                };
                e4!(i, {
                    scores[a] = mma8(aa[i], bb[i], qq[i], scores[a]);
                });
            });
        });
    }
    let sh: u32;
    asm!("{{.shared .align 16 .b8 scratch[128];mov.u32 {p},scratch;}}",p=out(reg32)sh,options(nostack));
    let mut peaks = [f32::NEG_INFINITY; 2];
    e4!(a, {
        let i = key + a as u32 * 8;
        let live = *mask.add((j * cap + i) as usize) != 0;
        e2!(b, {
            let h = head + b as u32;
            let val = transform(scores[a / 2][a % 2 * 2 + b], live, i < n);
            *l.add((j * 16 * cap + h * m * 128 + i) as usize) = val;
            peaks[b] = peak(peaks[b], val);
        });
    });
    e2!(a, {
        let v = lane_max(peaks[a]);
        if u == 0 {
            st(sh + w * 32 + r * 8 + a as u32 * 4, v.to_bits());
        }
    });
    barrier();
    if id < 8 {
        let base = sh + id * 4;
        let a = f32::from_bits(ld(base));
        let b = f32::from_bits(ld(base + 32));
        let c = f32::from_bits(ld(base + 64));
        let d = f32::from_bits(ld(base + 96));
        *t.add((j * nt * 16 + (g * 8 + id) * m + tile) as usize) = peak(peak(a, b), peak(c, d));
    }
}

#[inline(always)]
unsafe fn ballot32(test: bool) -> u32 {
    let bits: u32;
    asm!("{{.reg .pred a;setp.ne.u32 a,{x},0;vote.sync.ballot.b32 {v},a,0xffffffff;}}",v=out(reg32)bits,x=in(reg32)test as u32,options(nostack));
    bits
}

// An aligned vector load gives lane i row i of a 4x4 matrix of
// BF16 pairs. Exchange bit 0 then bit 1 of the lane and word indices.
// Every lane must reach every shuffle, including invalid key groups.
#[inline(always)]
unsafe fn column(p: *const u32, valid: bool, row: u32, lane: u32, col: u32) -> [u32; 4] {
    let mut a = if valid {
        global(p, row * 128 + col * 16 + lane * 4)
    } else {
        [0; 4]
    };
    macro_rules! exchange {
        ($bit:literal,$x:literal,$y:literal)=>{{
            let side=lane & $bit!=0;
            let src=if side{a[$x]}else{a[$y]};
            let dst:u32;
            asm!("shfl.sync.bfly.b32 {x},{y},{offset},31,0xffffffff;",
                x=out(reg32)dst,y=in(reg32)src,offset=const $bit,options(nostack));
            if side{a[$x]=dst}else{a[$y]=dst}
        }};
    }
    exchange!(1, 0, 1);
    exchange!(1, 2, 3);
    exchange!(2, 0, 2);
    exchange!(2, 1, 3);
    a
}

#[inline(always)]
// One CTA covers one tile of 128 keys, one KV head and one query.
// The private launcher supplies W full warps and a grid of (queries, 2, tiles).
// read is a newly allocated torch.bool array. Only the ballot reads four
// consecutive bytes at a time. The source always starts on a 4-byte boundary.
// The score layout and the FP32 maximum stride use the actual prefix length.
// The TRANSPOSE variant requires both Q and K aligned to 16 bytes.
unsafe fn gathered<const W: u32, const TRANSPOSE: bool>(
    q: *const u32,
    k: *const u32,
    mask: *const u8,
    read: *const u8,
    p: *const i64,
    out: *mut f32,
    peaks: *mut f32,
) {
    let j = _block_idx_x();
    let tile = _block_idx_z();
    let nt = _grid_dim_z();
    let g = _block_idx_y();
    let cap = nt * 128;
    let n = *p as u32 + j + 1;
    let m = (n + 127) / 128;
    if tile >= m {
        return;
    }
    let lane = _thread_idx_x() % 32;
    let w = _thread_idx_x() / 32;
    let u = lane / 4;
    let r = lane % 4;
    let sh: u32;
    asm!("{{.shared .align 16 .b8 temp[4352];mov.u32 {p},temp;}}",p=out(reg32)sh,options(nostack));
    // First 128 bytes hold up to 32 group offsets. Eight 132-float rows
    // follow. Four padding floats per head stagger the two-head stores.
    let base = sh + 128;
    let lo = tile * 128;
    let flags = read.add((j * cap + lo) as usize);
    let live = *(flags as *const u32).add(lane as usize) != 0;
    let all = ballot32(live);
    // A flag may come from a non-finite K/V or a dangerous query even
    // when the additive mask is -inf. Include the whole four-key group
    // in the ballot if it contains any such row, then check each byte.
    if w == 0 && live {
        let rank = (all & ((1u32 << lane) - 1)).count_ones();
        st(sh + rank * 4, lane * 4);
    }
    {
        for h in 0..(8 / W) {
            let pos = base + (h * W + w) * 528 + lane * 4;
            e4!(b, {
                st(pos + b as u32 * 128, f32::NEG_INFINITY.to_bits());
            });
        }
    }
    barrier();
    let count = all.count_ones();
    // Four groups supply the 16 rows of each m16n8k8 operation.
    // Rearrange independent rows, preserving all 32 steps in K order.
    let mut block = w * 4;
    while block < count {
        let first = block + u / 4;
        let second = first + 2;
        let a = if first < count {
            ld(sh + first * 4) + u % 4
        } else {
            0
        };
        let b = if second < count {
            ld(sh + second * 4) + u % 4
        } else {
            0
        };
        let r0 = first < count && *flags.add(a as usize) != 0;
        let r1 = second < count && *flags.add(b as usize) != 0;
        let row = j * 16 + g * 8 + u;
        let off = g * cap + lo;
        let mut acc = [0f32; 4];
        e8!(c, {
            let (qq, aa, bb) = if TRANSPOSE {
                (
                    column(q, true, row, r, c as u32),
                    column(k, r0, off + a, r, c as u32),
                    column(k, r1, off + b, r, c as u32),
                )
            } else {
                let qq = stripe(q, row, r, c as u32);
                let aa = if r0 {
                    keys::<true>(k, off + a, r, c as u32)
                } else {
                    [0u32; 4]
                };
                let bb = if r1 {
                    keys::<true>(k, off + b, r, c as u32)
                } else {
                    [0u32; 4]
                };
                (qq, aa, bb)
            };
            e4!(d, {
                acc = mma8(aa[d], bb[d], qq[d], acc);
            });
        });
        e2!(s, {
            let i = if s == 0 { a } else { b };
            let valid = if s == 0 { r0 } else { r1 };
            if valid {
                let active = *mask.add((j * cap + lo + i) as usize) != 0;
                e2!(h, {
                    let raw = transform(acc[s * 2 + h], active, lo + i < n);
                    st(base + (2 * r + h as u32) * 528 + i * 4, raw.to_bits());
                });
            }
        });
        block += 4 * W;
    }
    barrier();
    // Copy the entire tile back in time order. Each lane seeds its
    // maximum with -inf, matching the dense reduction for NaN inputs.
    for z in 0..(8 / W) {
        let h = z * W + w;
        let index = j * nt * 16 + (g * 8 + h) * m + tile;
        let mut v = f32::NEG_INFINITY;
        e4!(b, {
            let i = lane + 32 * b as u32;
            let raw = f32::from_bits(ld(base + h * 528 + i * 4));
            *out.add((index * 128 + i) as usize) = raw;
            v = peak(v, raw);
        });
        v = peak(v, flip::<1>(v));
        v = peak(v, flip::<2>(v));
        v = lane_max(v);
        if lane == 0 {
            *peaks.add(index as usize) = v;
        }
    }
}

macro_rules! gather {
    ($name:ident, $warps:literal,$transpose:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            q: *const u32,
            k: *const u32,
            mask: *const u8,
            read: *const u8,
            p: *const i64,
            scores: *mut f32,
            peaks: *mut f32,
        ) {
            gathered::<$warps, $transpose>(q, k, mask, read, p, scores, peaks);
        }
    };
}
gather!(query_gather2, 2, false);
gather!(query_gather4, 4, false);
gather!(query_transpose4, 4, true);

// Match the four 32-key warp sums before rounding probabilities to
// BF16. Each warp then owns 64 columns and reads all four warp slices.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn value_tiles(
    x: *const f32,
    max: *const f32,
    val: *const u32,
    read: *const u8,
    p: *const i64,
    scale: *mut f32,
    sum: *mut f32,
    out: *mut u32,
) {
    let j = _block_idx_z();
    let i = _block_idx_x();
    let g = _block_idx_y();
    let nt = _grid_dim_x();
    let cap = nt * 128;
    // The decoder reserves these consecutive positions before replay.
    let n = *p as u32 + j + 1;
    let m = (n + 127) / 128;
    if i >= m {
        return;
    }
    let id = _thread_idx_x();
    let (u, l, w) = (id % 32 / 4, id % 4, id / 32);
    let h = g * 8 + u;
    let idx = j * nt * 16 + h * m + i;
    let offset = idx * 128 + w * 32 + l * 2;
    let last = if i == 0 {
        f32::NEG_INFINITY
    } else {
        *max.add((idx - 1) as usize)
    };
    let mx = *max.add(idx as usize);
    let sh: u32;
    asm!("{{.shared .align 16 .b8 scratch[2048];mov.u32 {p},scratch;}}",p=out(reg32)sh,options(nostack));
    let norm = if mx == f32::NEG_INFINITY { 0.0f32 } else { mx };
    let mut total = 0.0f32;
    e4!(a, {
        let vals = vec2(x.add((offset + a as u32 * 8) as usize) as *const u32);
        let v = ex2(f32::from_bits(vals[0]) - norm);
        let u1 = ex2(f32::from_bits(vals[1]) - norm);
        total = (total + v) + u1;
        st(sh + u * 16 + w * 512 + a as u32 * 128 + l * 4, pair(v, u1));
    });
    total = total + flip::<1>(total);
    total = total + flip::<2>(total);
    if l == 0 {
        *sum.add((((j * nt + i) * 16 + h) * 4 + w) as usize) = total;
        if w == 0 {
            *scale.add(idx as usize) = if mx > last { ex2(last - mx) } else { 1.0 };
        }
    }
    barrier();
    let dr = (w * 8 + u) * 4;
    let mut s = [[0.0f32; 4]; 4];
    e16!(a, {
        let k = i * 128 + a as u32 * 8 + l * 2;
        let live = read.add((j * cap + k) as usize);
        let e = *live != 0 && k < n;
        let f = *live.add(1) != 0 && k + 1 < n;
        let src = val.add(((g * cap + k) * 128 + dr) as usize);
        let x = if e { global(src, 0) } else { [0u32; 4] };
        let y = if f { global(src, 128) } else { [0u32; 4] };
        let prob = ld(sh + u * 16 + a as u32 * 128 + l * 4);
        // Consume all 16 K=8 products, including zero-padded fragments.
        e4!(b, {
            let aa = permute::<0x5410>(x[b], y[b]);
            let bb = permute::<0x7632>(x[b], y[b]);
            s[b] = mma8(aa, bb, prob, s[b]);
        });
    });
    let dst = out.add((((j * nt + i) * 16 + g * 8 + l * 2) * 256 + dr * 2) as usize);
    e2!(a, {
        let b = s[2 * a];
        let c = s[2 * a + 1];
        save(dst, a as u32 * 4, [b[0], b[2], c[0], c[2]]);
        save(dst, a as u32 * 4 + 256, [b[1], b[3], c[1], c[3]]);
    });
}

#[path = "grouped.rs"]
mod grouped;

#[path = "paired_suffix.rs"]
mod paired_suffix;
