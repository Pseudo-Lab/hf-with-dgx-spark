//! Fused cyclic W3 + H16 expert projection, one warp per 16 BF16 outputs.
//!
//! SAFETY: K=2048,M=1024 or K=512,M=2048. The x grid supplies M/16
//! warps, y has 8..1024 route slots. The low and high arrays contain
//! 128 and 64 words per 16x128 tile, respectively. The other arrays
//! keep the portable per-expert layout documented in refine.rs. The
//! output has M elements per slot. Inputs are read only. The last
//! parameter encodes the number of experts (1..256) times two plus
//! the route mode. The private scheduler assigns each live position
//! to exactly one job, with eight int32 positions after each expert.
//! Ordinary routing uses int64 expert IDs and one job per slot.
//! ph_* and ps_* require a dictionary of 2048 halfwords, pw_* an aligned
//! 16384-word read-only table of packed H16 row distances. Every
//! thread in a block observes the same expert and validity flag, so
//! even an invalid route exits uniformly before the ps_* barrier.

use super::experts::{bf, mma};
use super::refine::{basis, diagonal, half};
use super::ring::{add, mul};
use super::{ld, pack, parity};
use core::arch::{asm, nvptx::*};

// Both directions stage the 1024 FP16 pairs. With K=2048 each warp
// reuses the 2048 sign patterns enough to also stage that dictionary.
#[inline(always)]
unsafe fn stage(book: *const u32, dict: *const u16, signs: bool) -> u32 {
    let base: u32;
    if signs {
        asm!("{{.shared .align 16 .b8 pairs[8192];mov.u32 {p},pairs;}}",p=out(reg32)base,options(nostack));
    } else {
        asm!("{{.shared .align 16 .b8 pairs[4096];mov.u32 {p},pairs;}}",p=out(reg32)base,options(nostack));
    }
    let mut i = _thread_idx_x();
    while i < 1024 {
        asm!("st.shared.b32 [{p}],{w};",p=in(reg32)base+i*4,w=in(reg32)ld(book,i),options(nostack));
        if signs {
            asm!("st.shared.b32 [{p}],{w};",p=in(reg32)base+i*4+4096,w=in(reg32)ld(dict.cast::<u32>(),i),options(nostack));
        }
        i += _block_dim_x();
    }
    asm!("bar.sync 0;", options(nostack));
    base
}

#[inline(always)]
unsafe fn pattern(base: u32, i: u32) -> u32 {
    let word: u16;
    asm!("ld.shared.u16 {v},[{p}];",v=out(reg16)word,p=in(reg32)base+4096+2*i,options(readonly,nostack));
    word as u32
}

#[derive(Copy, Clone)]
struct Panel {
    sym: [u32; 3],
    a: u32,
    b: u32,
    c: u32,
    step: f32,
    gain: f32,
    diag: u32,
    mode: u32,
}
impl Panel {
    #[inline(always)]
    unsafe fn load<const TABLE: bool>(
        low: *const u32,
        high: *const u32,
        scale: *const u16,
        code: *const u32,
        group: u32,
        at: u32,
    ) -> Self {
        let sym = [
            ld(low, at),
            ld(low, at + 64),
            ld(high, at / 128 * 64 + at % 128),
        ];
        let a = ld(code, 3 * group);
        let b = ld(code, 3 * group + 1);
        let c = ld(code, 3 * group + 2);
        let mode = (c >> 24) & 15;
        let step = half(ld(scale, group));
        let mag = f32::from_bits(step.to_bits() & 0x7fffffff);
        let gain = mul(
            // Direct rows use coefficients ±8 with TABLE instead of ±1.
            // 8x the coefficient and 1/8 the gain are exact for all
            // finite half scales and columns, including subnormals.
            mul(
                mag,
                if mode == 0 && !TABLE {
                    1. / 64.
                } else {
                    1. / 512.
                },
            ),
            (c >> 28) as f32,
        );
        Self {
            sym,
            a,
            b,
            c,
            step,
            gain,
            diag: diagonal(mode),
            mode,
        }
    }
    // 15 six-bit pairs and the six bits of the final pair distributed
    // across the three two-bit tails. Keep wraparound per lane.
    #[inline(always)]
    fn digit(&self, i: u32) -> u32 {
        let [a, b, c] = self.sym;
        if i == 15 {
            (a >> 30) | ((b >> 30) << 2) | ((c >> 30) << 4)
        } else {
            (self.sym[(i / 5) as usize] >> (6 * (i % 5))) & 63
        }
    }
    // For a length-32 word [u,v], Walsh coefficients are obtained by
    // adding/subtracting the length-16 transforms. Each lookup provides
    // four distances in 0..16 instead. Adjacent bytes never carry/borrow.
    #[inline(always)]
    unsafe fn distances<const TABLE: bool>(
        &self,
        slot: u32,
        l: u32,
        table: *const u16,
        shared: u32,
        signs: bool,
    ) -> [u32; 2] {
        if !TABLE && !signs {
            return [parity::h16(self.a, self.b, self.c, slot, table), 0];
        }
        let code = match slot {
            0 => self.a,
            1 => self.b,
            2 => self.c,
            _ => (self.a >> 22) | ((self.b >> 22) << 10) | (((self.c >> 22) & 3) << 20),
        };
        if signs {
            let a = pattern(shared, code & 2047);
            let b = pattern(shared, (code >> 11) & 2047);
            return [a | (b << 16), 0];
        }
        let direct = self.mode == 0;
        let base = (if direct { 8192 } else { 0 }) + l;
        let a = ld(table.cast::<u32>(), base + (code & 2047) * 4);
        let b = ld(table.cast::<u32>(), base + ((code >> 11) & 2047) * 4);
        if direct {
            [a, b]
        } else {
            [a + b, a + 0x10101010 - b]
        }
    }
    #[inline(always)]
    unsafe fn values<const TABLE: bool, const SHARED: bool>(
        &self,
        book: *const u32,
        shared: u32,
        code: [u32; 2],
        cols: u32,
        i: u32,
        l: u32,
    ) -> u32 {
        let pos = (self.digit(i) << 4) | (self.digit((i + 15) & 15) >> 2);
        let x;
        if SHARED {
            asm!("ld.shared.b32 {x},[{p}];",x=out(reg32)x,p=in(reg32)shared+4*pos,options(readonly,nostack));
        } else {
            x = ld(book, pos);
        }
        let c0 = half(cols as u16);
        let c1 = half((cols >> 16) as u16);
        if TABLE || SHARED {
            // Keep the two BF16 roundings. In SM121 driver JITs the
            // consecutive packed mul/add in the correction can contract.
            // Split one of them into explicit scalar RN instructions.
            let j = (i % 4) * 8 + l * 2;
            let (f0, f1) = if TABLE {
                let pair = code[(i / 2 % 2) as usize] >> (16 * (i % 2));
                let flip = self.diag >> j;
                let first = pair & 255;
                let second = (pair >> 8) & 255;
                let a = if flip & 1 != 0 { 32 - first } else { first };
                let b = if flip & 2 != 0 { 32 - second } else { second };
                let f0 = 8388640.0 - f32::from_bits(0x4b000000 + 2 * a);
                let f1 = 8388640.0 - f32::from_bits(0x4b000000 + 2 * b);
                (f0, f1)
            } else {
                (
                    basis::<32>(code[0], self.diag, self.mode, j),
                    basis::<32>(code[0], self.diag, self.mode, j + 1),
                )
            };
            let out: u32;
            asm!("{{ .reg .b64 a,c,s,p,r,b,step;",
             ".reg .b32 x0,x1,y0,y1,base,z0,z1,sum;",
             ".reg .b16 l0,l1;",
             ".reg .pred disable;",
             "mov.b32 {{l0,l1}},{x};",
             "cvt.f32.f16 x0,l0;",
             "cvt.f32.f16 x1,l1;",
             "mov.b64 a, {{x0,x1}};",
             "mov.b64 c, {{{c0},{c1}}};",
             "mov.b64 s, {{{f0},{f1}}};",
             "mov.b64 step, {{{scale},{scale}}};",
             "mul.rn.f32x2 p,a,step;",
             "mul.rn.f32x2 p,p,c;",
             "mul.rn.f32x2 r,s,c;",
             "mov.b64 {{x0,x1}},r;",
             "mul.rn.f32 x0,x0,{gain};",
             "mul.rn.f32 x1,x1,{gain};",
             "mov.b64 r, {{x0,x1}};",
             "mov.b64 {{y0,y1}},p;",
             "cvt.rn.bf16x2.f32 base,y1,y0;",
             "shl.b32 z0,base,16; and.b32 z1,base,0xffff0000;",
             "mov.b64 b, {{z0,z1}};",
             "add.rn.f32x2 p,b,r;",
             "mov.b64 {{y0,y1}},p;",
             "cvt.rn.bf16x2.f32 sum,y1,y0;",
             "setp.eq.f32 disable,{gain},0f00000000;",
             "selp.b32 {out},base,sum,disable; }}",
             x=in(reg32)x,c0=in(reg32)c0,c1=in(reg32)c1,
             f0=in(reg32)f0,f1=in(reg32)f1,gain=in(reg32)self.gain,scale=in(reg32)self.step,
             out=out(reg32)out,options(nomem,nostack,pure));
            return out;
        }
        let code = code[0];
        let base = pack(
            mul(mul(half(x as u16), self.step), c0),
            mul(mul(half((x >> 16) as u16), self.step), c1),
        );
        let j = (i % 4) * 8 + l * 2;
        let f0 = basis::<32>(code, self.diag, self.mode, j);
        let f1 = basis::<32>(code, self.diag, self.mode, j + 1);
        let s = add(f32::from_bits(base << 16), mul(self.gain, mul(f0, c0)));
        let t = add(
            f32::from_bits(base & 0xffff0000),
            mul(self.gain, mul(f1, c1)),
        );
        if self.gain == 0.0 {
            base
        } else {
            pack(s, t)
        }
    }
}

#[inline(always)]
unsafe fn apply<const K: u32, const M: u32, const TABLE: bool, const SHARED: bool>(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    scale: *const u16,
    column: *const u32,
    book: *const u32,
    code: *const u32,
    dict: *const u16,
    labels: *const i32,
    y: *mut u16,
    control: u64,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t & 31;
    let row = t / 32 * 16 + lane / 4;
    let l = lane % 4;
    let slot = _block_idx_y();
    let mapped = control & 1 != 0;
    let cap = control >> 1;
    let meta = labels.add((slot * if mapped { 9 } else { 2 }) as usize);
    let id = if mapped {
        ld(meta, 0) as i64
    } else {
        ld(meta.cast::<i64>(), 0)
    };
    if (id as u64) >= cap {
        if !mapped && l == 0 {
            let out = (slot * M + row) as usize;
            *y.add(out) = 0;
            *y.add(out + 8) = 0;
        }
        return;
    }
    let signs = SHARED && K == 2048;
    let shared = if SHARED { stage(book, dict, signs) } else { 0 };
    let e = id as u32;
    let ix = if mapped {
        ld(meta, 1 + lane / 4) as u32
    } else {
        slot
    };
    let index = if ix < _grid_dim_y() { ix } else { 0 };
    let input = if K == 2048 { index / 8 } else { index };
    let mut acc = [0f32; 4];
    for panel in 0..K / 128 {
        let g = (e * M + row) * (K / 128) + panel;
        let at = ((e * M + row) / 16 * (K / 128) + panel) * 128 + lane;
        let u = Panel::load::<TABLE>(low, high, scale, code, g, at);
        let v = Panel::load::<TABLE>(low, high, scale, code, g + 8 * (K / 128), at + 32);
        let col = e * K / 2 + panel * 64 + l;
        let ix = input * K / 2 + panel * 64 + l;
        macro_rules! issue {
            ($pos:literal) => {{
                let h = u.distances::<TABLE>($pos, l, dict, shared, signs);
                let z = v.distances::<TABLE>($pos, l, dict, shared, signs);
                macro_rules! step {
                    ($delta:literal) => {{
                        let t = $pos * 4 + $delta;
                        let c0 = ld(column, col + 4 * t);
                        let c1 = ld(column, col + 4 * t + 4);
                        let a = u.values::<TABLE, SHARED>(book, shared, h, c0, t, l);
                        let b = v.values::<TABLE, SHARED>(book, shared, z, c0, t, l);
                        let c = u.values::<TABLE, SHARED>(book, shared, h, c1, t + 1, l);
                        let d = v.values::<TABLE, SHARED>(book, shared, z, c1, t + 1, l);
                        acc = mma([a, b, c, d], ld(x, ix + 4 * t), ld(x, ix + 4 * t + 4), acc);
                    }};
                }
                step!(0);
                step!(2);
            }};
        }
        issue!(0);
        issue!(1);
        issue!(2);
        issue!(3);
    }

    if mapped {
        for i in 0..2 {
            let z = ld(meta, 1 + l * 2 + i) as u32;
            if z < _grid_dim_y() {
                let off = (z * M + row) as usize;
                *y.add(off) = bf(acc[i as usize]);
                *y.add(off + 8) = bf(acc[2 + i as usize]);
            }
        }
    } else if l == 0 {
        let off = (slot * M + row) as usize;
        *y.add(off) = bf(acc[0]);
        *y.add(off + 8) = bf(acc[2]);
    }
}
macro_rules! entry {
    ($name:ident,$k:literal,$m:literal,$table:literal,$shared:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            scale: *const u16,
            column: *const u32,
            book: *const u32,
            code: *const u32,
            dict: *const u16,
            labels: *const i32,
            y: *mut u16,
            control: u64,
        ) {
            apply::<$k, $m, $table, $shared>(
                x, low, high, scale, column, book, code, dict, labels, y, control,
            )
        }
    };
}
entry!(ph_up, 2048, 1024, false, false);
entry!(ph_down, 512, 2048, false, false);
entry!(pw_up, 2048, 1024, true, false);
entry!(pw_down, 512, 2048, true, false);

entry!(ps_up, 2048, 1024, false, true);
entry!(ps_down, 512, 2048, false, true);

// Offline audit only. Emit the BF16 pairs before MMA so a cancellation in
// the projection cannot hide a single changed weight. The grid covers
// E*M*4 threads in x and K/128 panels in y. The output holds E*M*K/2 words.
#[inline(always)]
unsafe fn decode<const TABLE: bool, const SHARED: bool>(
    low: *const u32,
    high: *const u32,
    scale: *const u16,
    column: *const u32,
    book: *const u32,
    code: *const u32,
    dict: *const u16,
    y: *mut u32,
) {
    let thread = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = thread % 64;
    let row = thread / 4;
    let l = thread % 4;
    let panels = _grid_dim_y();
    let panel = _block_idx_y();
    let signs = SHARED && panels == 16;
    let shared = if SHARED { stage(book, dict, signs) } else { 0 };
    let at = (thread / 64 * panels + panel) * 128 + lane;
    let group = row * panels + panel;
    let w = Panel::load::<TABLE>(low, high, scale, code, group, at);
    let m = if panels == 16 { 1024 } else { 2048 };
    let col = (row / m * panels + panel) * 64 + l;
    for slot in 0..4 {
        let word = w.distances::<TABLE>(slot, l, dict, shared, signs);
        for delta in 0..4 {
            let i = 4 * slot + delta;
            let pair = w.values::<TABLE, SHARED>(book, shared, word, ld(column, col + 4 * i), i, l);
            *y.add((group * 64 + 4 * i + l) as usize) = pair;
        }
    }
}

macro_rules! audit {
    ($name:ident,$table:literal,$shared:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            low: *const u32,
            high: *const u32,
            scale: *const u16,
            column: *const u32,
            book: *const u32,
            code: *const u32,
            dict: *const u16,
            y: *mut u32,
        ) {
            decode::<$table, $shared>(low, high, scale, column, book, code, dict, y)
        }
    };
}
audit!(ph_restore, false, false);
audit!(pw_restore, true, false);
audit!(ps_restore, false, true);
