//! Qwen4's short hyper-connection tail with four warps per output tile.
//! Verified against one-token BF16 GEMVs. Keep all 43 partial rounds and
//! the two reductions of the four injection weights in their original order.
//!
//! SAFETY: the private decoder owns contiguous, disjoint buffers on a
//! single stream. For 1..8 positions launch prepare with [124, n] CTAs
//! of 32 threads. Then launch exact or i8 with [128+n] CTAs of 128
//! threads. The last n CTAs only finish the injection projection. All
//! lookup tables span every possible BF16 code. No public weight pointers.
use super::{experts::bf, ld, pack};
use core::arch::{asm, nvptx::*};

#[inline(always)]
fn expand(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}
#[inline(always)]
unsafe fn plus(x: f32, y: f32) -> f32 {
    let z: f32;
    asm!("add.rn.f32 {z},{x},{y};",z=out(reg32)z,x=in(reg32)x,y=in(reg32)y,options(nomem,nostack,pure));
    z
}
#[inline(always)]
unsafe fn mul(x: f32, y: f32) -> f32 {
    let z: f32;
    asm!("mul.rn.f32 {z},{x},{y};",z=out(reg32)z,x=in(reg32)x,y=in(reg32)y,options(nomem,nostack,pure));
    z
}
#[inline(always)]
unsafe fn down<const D: u32>(value: f32) -> f32 {
    let other: f32;
    asm!("shfl.sync.down.b32 {o},{v},{d},31,0xffffffff;",o=out(reg32)other,v=in(reg32)value,d=const D,options(nomem,nostack));
    other
}

// As in small._blocks: 29 groups of 256. Fold the last three groups
// onto groups 0..2 before adding even and odd neighbors. Only then split
// the remaining 128 sums by halves, down to the last shuffle.
#[inline(always)]
unsafe fn dot(x: *const u16, w: *const u16, src: u32, g: u32) -> f32 {
    let a = mul(expand(ld(x, src)), expand(ld(w, src)));
    let b = if g < 3 {
        mul(expand(ld(x, src + 7424)), expand(ld(w, src + 7424)))
    } else {
        0.0
    };
    plus(a, b)
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn hc_tail_prepare(
    parts: *const u16, // [n,43,256] down projection
    silu: *const u16,
    state: *const u16,  // [n,8192] normalized
    inject: *const u16, // [4,8192]
    inner: *mut u16,    // [n,256]
    raw: *mut f32,      // [n,29,4]
) {
    let t = _thread_idx_x();
    let block = _block_idx_x();
    let row = _block_idx_y();
    if block < 8 {
        let col = block * 32 + t;
        let p = parts.add((row * 43 * 256 + col) as usize);
        let mut total = expand(ld(p, 0));
        for i in 1..43 {
            total = plus(total, expand(ld(p, i * 256)));
        }
        let key = bf(mul(expand(bf(total)), 0.25));
        *inner.add((row * 256 + col) as usize) = ld(silu, key as u32);
        return;
    }
    let i = block - 8;
    let g = i / 4;
    let x = state.add((row * 8192) as usize);
    let w = inject.add((i % 4 * 8192) as usize);
    let mut q = [0.0f32; 4];
    for j in 0..4 {
        let pos = 256 * g + 64 * j + 2 * t;
        q[j as usize] = plus(dot(x, w, pos, g), dot(x, w, pos + 1, g));
    }
    let mut u = plus(plus(q[0], q[2]), plus(q[1], q[3]));
    u = plus(u, down::<16>(u));
    u = plus(u, down::<8>(u));
    u = plus(u, down::<4>(u));
    u = plus(u, down::<2>(u));
    u = plus(u, down::<1>(u));
    if t == 0 {
        *raw.add((row * 116 + i) as usize) = u;
    }
}

#[inline(always)]
unsafe fn finish(row: u32, raw: *const f32, factors: *const u16, out: *mut u16) {
    let lane = _thread_idx_x();
    if lane >= 32 {
        return;
    }
    let mut value = 0f32;
    if lane < 16 {
        let r = raw.add((row * 116) as usize);
        value = ld(r, lane);
        for k in 1..8 {
            let i = lane + 16 * k;
            value = plus(value, if i < 116 { ld(r, i) } else { 0.0 });
        }
    }
    let tail = plus(
        plus(plus(value, down::<4>(value)), down::<8>(value)),
        down::<12>(value),
    );
    if lane < 4 {
        *out.add((row * 4 + lane) as usize) = ld(factors, bf(tail) as u32);
    }
}

// One 16x8 output fragment. This is the K=256, single-tile case of
// hc::tiles. Here warp g visits column tile g*128+b and returns its
// accumulator directly to the four-channel epilogue. Do not change the
// launch geometry or generated code of the independent HC projections.
#[inline(always)]
unsafe fn gate<const INT8: bool>(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    tags: *const i32,
    literals: *const u32,
    scale: *const u16,
    n: u32,
    r: u32,
) -> [f32; 4] {
    use super::{
        experts::{mma, pair},
        int8_panel::decode,
        rows::scale16,
    };
    let lane = _thread_idx_x() % 32;
    let row = lane / 4;
    let l = lane % 4;
    let input = row.min(n - 1) * 128 + l;
    let mut v = [0.0f32; 4];
    macro_rules! step {
        ($j:literal) => {{
            let g = r * 2 + $j / 4;
            let ix = g * 16 + row;
            let h = g * 256 + ($j % 4) * 64 + lane;
            for i in 0..2 {
                let s = ($j % 4) * 2 + i;
                let p = g * 512 + s * 64 + lane;
                let a = ld(low, p);
                let b = ld(low, p + 32);
                let (a, b) = if INT8 {
                    let sa = scale16(ld(scale, ix));
                    let sb = scale16(ld(scale, ix + 8));
                    (
                        [decode(a, 0, sa), decode(a, 16, sa)],
                        [decode(b, 0, sb), decode(b, 16, sb)],
                    )
                } else {
                    (
                        pair(
                            a,
                            ld(high, h) >> (16 * i),
                            ld(tags, ix),
                            literals,
                            4 * s + l,
                        ),
                        pair(
                            b,
                            ld(high, h + 32) >> (16 * i),
                            ld(tags, ix + 8),
                            literals,
                            4 * s + l,
                        ),
                    )
                };
                let f = input + $j * 16 + i * 8;
                v = mma([a[0], b[0], a[1], b[1]], ld(x, f), ld(x, f + 4), v);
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
    v
}

#[inline(always)]
unsafe fn mix<const INT8: bool>(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    tags: *const i32,
    literals: *const u32,
    scale: *const u16,
    state: *const u16,
    sigmoid: *const u16,
    raw: *const f32,
    factors: *const u16,
    y: *mut u16,
    weights: *mut u16,
    n: u64,
) {
    let b = _block_idx_x();
    if n == 0 || n > 8 || b >= 128 + n as u32 {
        return;
    }
    if b >= 128 {
        finish(b - 128, raw, factors, weights);
        return;
    }
    let tid = _thread_idx_x();
    let warp = tid / 32;
    let lane = tid % 32;
    // A 16-column output tile is shared across four warps. Warp g
    // computes this tile's unmodified 16x8 gate for residual channel g.
    let a = gate::<INT8>(
        x,
        low,
        high,
        tags,
        literals,
        scale,
        n as u32,
        warp * 128 + b,
    );
    let ptr: u32;
    asm!("{{ .shared .align 16 .b8 gates[1024]; mov.u32 {p},gates; }}",
        p=out(reg32)ptr,options(nostack));
    // Lane l supplies output channels l/4 and l/4+8 and two consecutive
    // positions. Each store packs the adjacent positions, rounded to BF16.
    asm!("st.shared.u32 [{p}],{a};st.shared.u32 [{p}+512],{b};bar.sync 0;",
        p=in(reg32)ptr+tid*4,a=in(reg32)pack(a[0],a[1]),b=in(reg32)pack(a[2],a[3]),options(nostack));
    let token = (lane % 4) * 2 + warp % 2;
    if token >= n as u32 {
        return;
    }
    let col = b * 16 + lane / 4 + (warp / 2) * 8;
    let addr = ptr + 4 * (lane + (warp / 2) * 128);
    let mut total = 0.0f32;
    for g in 0..4 {
        let pair: u32;
        asm!("ld.shared.u32 {v},[{p}];",v=out(reg32)pair,p=in(reg32)addr+128*g,options(nostack,readonly));
        let gate = (pair >> ((warp % 2) * 16)) & 65535;
        let s = expand(ld(sigmoid, gate));
        let h = expand(ld(state, token * 8192 + 2048 * g + col));
        total = plus(total, expand(bf(mul(s, h))));
    }
    // Match gates._combine's explicit zero normalization.
    *y.add((token * 2048 + col) as usize) = if total == 0.0 {
        0
    } else {
        bf(mul(total, 0.25))
    };
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn hc_tail_exact(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    tags: *const i32,
    literals: *const u32,
    state: *const u16,
    sigmoid: *const u16,
    raw: *const f32,
    factors: *const u16,
    y: *mut u16,
    weights: *mut u16,
    n: u64,
) {
    mix::<false>(
        x,
        low,
        high,
        tags,
        literals,
        core::ptr::null(),
        state,
        sigmoid,
        raw,
        factors,
        y,
        weights,
        n,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn hc_tail_i8(
    x: *const u32,
    low: *const u32,
    scale: *const u16,
    state: *const u16,
    sigmoid: *const u16,
    raw: *const f32,
    factors: *const u16,
    y: *mut u16,
    weights: *mut u16,
    n: u64,
) {
    use core::ptr::null;
    mix::<true>(
        x,
        low,
        null(),
        null(),
        null(),
        scale,
        state,
        sigmoid,
        raw,
        factors,
        y,
        weights,
        n,
    );
}
