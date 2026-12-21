//! Two narrow DeltaNet projections for disjoint GB10 prompts.
//!
//! One plane is one 16-row token tile, one of A or B, and 16 or 32
//! columns.  Each warp keeps three independent FP32 accumulators per
//! output for every K64 step.  Merge the warp partials in index order.
//! There are no inter-block atomics or products from a different request.
//!
//! SAFETY: private launch. X is a packed [tokens, 2048] BF16 matrix.
//! The weights are contiguous [32, 2048] BF16 tensors. Each block gets
//! exactly one checked descriptor. Each plane owns disjoint output pairs.
use super::{experts::mma, ld};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn plus(x: u64, y: u64) -> u64 {
    let z: u64;
    asm!("add.rn.f32x2 {z},{x},{y};",z=out(reg64)z,x=in(reg64)x,y=in(reg64)y,options(nomem,nostack,pure));
    z
}

#[inline(always)]
unsafe fn pack(x: f32, y: f32) -> u64 {
    let z: u64;
    asm!("mov.b64 {z},{{{x},{y}}};",z=out(reg64)z,x=in(reg32)x,y=in(reg32)y,options(nomem,nostack,pure));
    z
}

#[inline(always)]
unsafe fn read(p: u32) -> u64 {
    let z: u64;
    asm!("ld.shared.u64 {z},[{p}];",z=out(reg64)z,p=in(reg32)p,options(readonly,nostack));
    z
}

#[inline(always)]
unsafe fn round(x: u64) -> u32 {
    let z: u32;
    asm!("{{.reg .f32 lo,hi; mov.b64 {{lo,hi}},{x}; cvt.rn.bf16x2.f32 {z},hi,lo;}}",
        z=out(reg32)z,x=in(reg64)x,options(nomem,nostack,pure));
    z
}

type Bank = [[f32; 4]; 2];

#[inline(always)]
unsafe fn mac(x: *const u32, w: *const u32, i: u32, j: u32, t: u32, k: u32, v: &mut Bank) {
    let h = ld(x, i + k);
    let l = ld(x, j + k);
    let x4 = [h, l, ld(x, i + k + 4), ld(x, j + k + 4)];
    for p in 0..2 {
        let a = t + k + p * 8192;
        v[p as usize] = mma(x4, ld(w, a), ld(w, a + 4), v[p as usize]);
    }
}

#[inline(always)]
unsafe fn step(
    x: *const u32,
    w: *const u32,
    i: u32,
    j: u32,
    t: u32,
    k: u32,
    a: &mut Bank,
    b: &mut Bank,
    c: &mut Bank,
) {
    mac(x, w, i, j, t, k, a);
    mac(x, w, i, j, t, k + 8, b);
    mac(x, w, i, j, t, k + 16, c);
    mac(x, w, i, j, t, k + 24, a);
}

// Slot 9856 is softplus(-infinity). Slots 9984 and 9985 hold the
// same FP32 scale and offset as the model. Positive finite values at
// least 128 always take the linear branch of softplus on this domain.
#[inline(always)]
unsafe fn small(p: *const u32, c: u32, z: u32) -> u32 {
    let base = c * 10240;
    let mag = z & 0x7fff;
    let sign = z >> 15;
    if z >= 0x4300 && z < 0x7f80 {
        let v = ld(p, base + 9984);
        let b = ld(p, base + 9985);
        let res: u32;
        asm!("{{ .reg .f32 sum; add.rn.f32 sum,{a},{b}; mul.rn.f32 {res},sum,{v}; }}",
         a=in(reg32)z<<16,b=in(reg32)b,v=in(reg32)v,res=out(reg32)res,options(nomem,nostack,pure));
        return res;
    }
    let slot = if mag >= 0x7f80 {
        9728 + sign * 128 + (mag & 127)
    } else if mag >= 0x4300 {
        9856
    } else {
        sign * 4864 + mag.max(0x3000) - 0x3000
    };
    ld(p, base + slot)
}

#[inline(always)]
unsafe fn apply<const LUT: bool, const MINI: bool>(
    x: *const u32,
    wa: *const u32,
    wb: *const u32,
    plan: *const u32,
    ya: *mut u32,
    yb: *mut u32,
    decay: *const u32,
    scale: *const u16,
    tokens: u64,
) {
    let meta = ld(plan, _block_idx_y());
    let start = meta & 2047;
    let live = (meta >> 11) & 31;
    let wide = meta & (1 << 16) != 0;
    let col = (meta >> 17) & 1;
    let alternate = meta & (1 << 18) != 0;
    let t = _thread_idx_x();
    let warp = t / 32;
    let lane = t % 32;
    if tokens > 2048
        || live == 0
        || live > 16
        || start + live > tokens as u32
        || _block_dim_x() != 512
        || _block_idx_x() > 1
        || (wide && col != 0)
    {
        return;
    }
    let first = _block_idx_x() == 0;
    let w = if first { wa } else { wb };
    let d = if wide { warp / 8 } else { col };
    let r = lane / 4;
    let p = lane % 4;
    let i = (start + r.min(live - 1)) * 1024 + p;
    let j = (start + (r + 8).min(live - 1)) * 1024 + p;
    let h = (16 * d + r) * 1024 + p;
    let mut a = [[0.0; 4]; 2];
    let mut b = a;
    let mut c = a;
    let k = if wide { warp % 8 } else { warp } * 32;
    step(x, w, i, j, h, k, &mut a, &mut b, &mut c);
    if wide {
        step(x, w, i, j, h, k + 256, &mut a, &mut b, &mut c)
    }
    step(x, w, i, j, h, k + 512, &mut a, &mut b, &mut c);
    if wide {
        step(x, w, i, j, h, k + 768, &mut a, &mut b, &mut c)
    }

    let shared: u32;
    asm!("{{.shared .align 128 .b8 partials[16384];mov.u32 {ptr},partials;}}",
       ptr=out(reg32)shared,options(nostack));
    for u in 0..2 {
        for v in 0..2 {
            // On 49..64 and 115..120 rows the two off-diagonal
            // quadrants of each 16x32 tile have different reductions.
            // v=1,d=0 uses (A+C)+B. v=0,d=1 uses (B+C)+A.
            let pick = alternate && d != v;
            let q = 2 * v as usize;
            let a = pack(a[u][q], a[u][q + 1]);
            let b = pack(b[u][q], b[u][q + 1]);
            let c = pack(c[u][q], c[u][q + 1]);
            let first = if pick && v == 0 { b } else { a };
            let middle = if pick { c } else { b };
            let last = if !pick {
                c
            } else if v == 0 {
                a
            } else {
                b
            };
            let y = plus(plus(first, middle), last);
            let z = shared + warp * 1024 + (u as u32 * 2 + v) * 256 + lane * 8;
            asm!("st.shared.u64 [{z}],{y};",z=in(reg32)z,y=in(reg64)y,options(nostack));
        }
    }
    _syncthreads();
    if t >= if wide { 256 } else { 128 } {
        return;
    }
    let section = t / 128;
    let row = r + 8 * (warp & 1);
    if row >= live {
        return;
    }
    let column = (if wide { section } else { col }) * 16 + 8 * ((warp / 2) & 1) + p * 2;
    let pos = shared + section * 8192 + (t % 128) * 8;
    let mut value = read(pos);
    for j in 1..8 {
        value = plus(value, read(pos + j * 1024))
    }
    if !wide {
        for j in 8..16 {
            value = plus(value, read(pos + j * 1024))
        }
    }
    let code = round(value);
    let out = (start + row) * 16 + column / 2;
    if LUT {
        let l = code & 65535;
        let h = code >> 16;
        if first {
            *ya.add((out * 2) as usize) = if MINI {
                small(decay, column, l)
            } else {
                ld(decay, column * 65536 + l)
            };
            *ya.add((out * 2 + 1) as usize) = if MINI {
                small(decay, column + 1, h)
            } else {
                ld(decay, (column + 1) * 65536 + h)
            };
        } else {
            *yb.add(out as usize) = ld(scale, l) as u32 | ((ld(scale, h) as u32) << 16);
        }
    } else {
        *(if first { ya } else { yb }).add(out as usize) = code;
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn prompt_gate(
    x: *const u32,
    wa: *const u32,
    wb: *const u32,
    plan: *const u32,
    a: *mut u32,
    b: *mut u32,
    tokens: u64,
) {
    apply::<false, false>(
        x,
        wa,
        wb,
        plan,
        a,
        b,
        core::ptr::null(),
        core::ptr::null(),
        tokens,
    );
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn prompt_rates(
    x: *const u32,
    wa: *const u32,
    wb: *const u32,
    plan: *const u32,
    g: *mut u32,
    beta: *mut u32,
    decay: *const u32,
    scale: *const u16,
    tokens: u64,
) {
    apply::<true, false>(x, wa, wb, plan, g, beta, decay, scale, tokens);
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn prompt_decay(
    x: *const u32,
    wa: *const u32,
    wb: *const u32,
    plan: *const u32,
    g: *mut u32,
    beta: *mut u32,
    decay: *const u32,
    scale: *const u16,
    tokens: u64,
) {
    apply::<true, true>(x, wa, wb, plan, g, beta, decay, scale, tokens);
}
/// Private qualification only. Materialize every BF16 input code, including
/// signed zeros, infinities and all NaN payloads, through the same device helper.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn prompt_decay_all(table: *const u32, out: *mut u32) {
    let i = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    if i < 32 * 65536 {
        *out.add(i as usize) = small(table, i >> 16, i & 65535)
    }
}
