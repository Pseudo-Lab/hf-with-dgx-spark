//! Cyclic W2 and W3 experts. The 256 or 1024 FP16 pairs are shared across one CTA.
//! Each lane consumes 16 pairs in order per 128 inputs. Keep both
//! FP32 roundings, the BF16 cast and the target's MMA reduction order.
//!
//! SAFETY: w3.py validates GB10, shapes, alignments and private buffers.
//! For E<=256, M*K is 1024*2048 or 2048*512. Every 16x128 tile
//! has 128 low and 0 (W2) or 64 (W3) high words. The x grid covers M/16 warps including both down passes. Grid y
//! indexes the router's int64 labels or the private scheduler's groups
//! of nine int32 values. Each live output slot has exactly one writer.
//! Control bits 0 and 1 indicate mapped jobs and sorted activations,
//! bits 2..11 store E, and the remaining bits count output slots.
//! Every thread of a block sees the same expert ID, even for empty jobs.

use super::experts::{bf, mma};
use super::refine::half;
use super::{ld, vector};
use core::arch::{asm, nvptx::*};

#[inline(always)]
pub(super) unsafe fn stage<const TWO: bool, const PLANAR: bool>(book: *const u32) -> u32 {
    let shared: u32;
    // Only the W3 tiled reader selects PLANAR.
    if TWO {
        asm!("{{.shared .align 16 .b8 pairs[1024];mov.u32 {p},pairs;}}",
            p=out(reg32)shared,options(nostack));
    } else if PLANAR {
        // Each half converts once. Keep the two 1024-word planes
        // contiguous for two corresponding scalar loads.
        asm!("{{.shared .align 16 .b8 planes[8192];mov.u32 {p},planes;}}",
            p=out(reg32)shared,options(nostack));
    } else {
        asm!("{{.shared .align 16 .b8 pairs[4096];mov.u32 {p},pairs;}}",
            p=out(reg32)shared,options(nostack));
    }
    let mut i = _thread_idx_x();
    while i < (if TWO { 256 } else { 1024 }) {
        let word = ld(book, i);
        if PLANAR {
            let a = half(word as u16);
            let b = half((word >> 16) as u16);
            asm!("st.shared.f32 [{p}],{a}; st.shared.f32 [{p}+4096],{b};",
                p=in(reg32)shared+4*i,a=in(reg32)a,b=in(reg32)b,options(nostack));
        } else {
            asm!("st.shared.b32 [{p}],{w};", p=in(reg32)shared+i*4,
                 w=in(reg32)word, options(nostack));
        }
        i += _block_dim_x();
    }
    asm!("bar.sync 0;", options(nostack));
    shared
}

#[derive(Copy, Clone)]
pub(super) struct Panel<const TWO: bool, const PLANAR: bool = false> {
    sym: [u32; 3],
    step: f32,
}

impl<const TWO: bool, const PLANAR: bool> Panel<TWO, PLANAR> {
    #[inline(always)]
    pub(super) unsafe fn load(
        low: *const u32,
        high: *const u32,
        scale: *const u16,
        tile: u32,
        lane: u32,
        group: u32,
        stride: u32,
    ) -> [Self; 2] {
        let ab = vector(low, tile * 128 + lane * 4);
        let c = if TWO {
            0
        } else {
            ld(high.cast::<u64>(), tile * 32 + lane)
        };
        Self::unpack(ab, c, scale, group, stride)
    }
    #[inline(always)]
    pub(super) unsafe fn unpack(
        ab: [u32; 4],
        c: u64,
        scale: *const u16,
        group: u32,
        stride: u32,
    ) -> [Self; 2] {
        [
            Self {
                sym: [ab[0], ab[2], c as u32],
                step: half(ld(scale, group)),
            },
            Self {
                sym: [ab[1], ab[3], (c >> 32) as u32],
                step: half(ld(scale, group + stride)),
            },
        ]
    }
    // W3: 15 six-bit pairs and the six bits of the final pair distributed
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
    #[inline(always)]
    pub(super) fn index(&self, i: u32) -> u32 {
        if TWO {
            // W2 has eight consecutive nibbles per word. The preceding
            // state is the last nibble of the other word at i=0 and i=8.
            let current = self.sym[(i / 8) as usize];
            if i % 8 == 0 {
                ((current & 15) << 4) | (self.sym[(1 - i / 8) as usize] >> 28)
            } else {
                (current >> (4 * (i % 8) - 4)) & 255
            }
        } else if i % 5 != 0 {
            (self.sym[(i / 5) as usize] >> (6 * (i % 5) - 4)) & 1023
        } else {
            (self.digit(i) << 4) | (self.digit((i + 15) & 15) >> 2)
        }
    }
    #[inline(always)]
    pub(super) unsafe fn values(&self, shared: u32, i: u32, cols: u32) -> u32 {
        let p = shared + 4 * self.index(i);
        let x0: f32;
        let x1: f32;
        if PLANAR {
            asm!("ld.shared.f32 {a},[{p}]; ld.shared.f32 {b},[{p}+4096];",
                p=in(reg32)p,a=out(reg32)x0,b=out(reg32)x1,options(readonly,nostack));
        } else {
            let word: u32;
            asm!("ld.shared.b32 {w},[{p}];",w=out(reg32)word,
                p=in(reg32)p,options(readonly,nostack));
            x0 = half(word as u16);
            x1 = half((word >> 16) as u16);
        }
        let c0 = half(cols as u16);
        let c1 = half((cols >> 16) as u16);
        let out: u32;
        asm!(
            "{{ .reg .b64 a,c,s,p; .reg .b32 y0,y1;",
            "mov.b64 a, {{{x0},{x1}}};",
            "mov.b64 c, {{{c0},{c1}}};",
            "mov.b64 s, {{{step},{step}}};",
            "mul.rn.f32x2 p,a,s;",
            "mul.rn.f32x2 p,p,c;",
            "mov.b64 {{y0,y1}},p;",
            "cvt.rn.bf16x2.f32 {out},y1,y0; }}",
            x0=in(reg32)x0,x1=in(reg32)x1, c0=in(reg32)c0,c1=in(reg32)c1,
            step=in(reg32)self.step,out=out(reg32)out,options(nomem,nostack,pure)
        );
        out
    }
}
impl<const TWO: bool> Panel<TWO, false> {
    // FP16 inputs are finite. A product of two has at most 22 significant
    // bits and fits the FP32 exponent range. Both orders therefore round
    // the same three-factor real product once, before the final BF16 cast.
    // Adding -0 preserves negative zero when the product is exactly zero.
    #[inline(always)]
    pub(super) unsafe fn column_first(&self, shared: u32, i: u32, cols: u32) -> u32 {
        self.column_key(shared, self.index(i), cols)
    }

    #[inline(always)]
    pub(super) unsafe fn column_key(&self, shared: u32, key: u32, cols: u32) -> u32 {
        let p = shared + 4 * key;
        let word: u32;
        asm!("ld.shared.b32 {w},[{p}];",w=out(reg32)word,p=in(reg32)p,options(readonly,nostack));
        let out: u32;
        asm!(
            "{{ .reg .b64 r,s; .reg .b32 x,y;",
            "fma.rn.f32.f16 x,{x0},{c0},0f80000000;",
            "fma.rn.f32.f16 y,{x1},{c1},0f80000000;",
            "mov.b64 r, {{x,y}}; mov.b64 s, {{{step},{step}}};",
            "mul.rn.f32x2 r,r,s;mov.b64 {{x,y}},r;",
            "cvt.rn.bf16x2.f32 {out},y,x; }}",
            x0=in(reg16)word as u16,x1=in(reg16)(word>>16) as u16,
            c0=in(reg16)cols as u16,c1=in(reg16)(cols>>16)as u16,
            step=in(reg32)self.step, out=out(reg32)out, options(nomem,nostack,pure)
        );
        out
    }
}

// One table per block. Issue aligned sixteen-byte transfers before the
// first weights are fetched, then publish the table to the whole CTA.
// The caller ensures all threads in any active block take this path.
#[inline(always)]
pub(super) unsafe fn prefetch(book: *const u32) -> u32 {
    let shared: u32;
    asm!("{{.shared .align 16 .b8 pairs[4096];mov.u32 {p},pairs;}}",
        p=out(reg32)shared,options(nostack));
    let mut i = _thread_idx_x() * 4;
    while i < 1024 {
        asm!("cp.async.ca.shared.global [{dst}],[{src}],16;",
            dst=in(reg32)shared+4*i,src=in(reg64)book.add(i as usize),options(nostack));
        i += _block_dim_x() * 4;
    }
    asm!("cp.async.commit_group;", options(nostack));
    shared
}

// A private eight-slot job maps each live route to exactly one output.
// The gate and value must both undergo their original BF16 rounding.
// Transpose 4x4 BF16 pairs as in the activation kernel before the down MMA.
#[inline(always)]
unsafe fn lookup(acc: [f32; 4], silu: *const u16) -> [u16; 4] {
    let mut out = [0u16; 4];
    for i in 0..4 {
        out[i] = ld(silu, bf(acc[i]) as u32);
    }
    out
}

#[inline(always)]
unsafe fn emit_gate(
    y: *mut u16,
    meta: *const i32,
    slots: u32,
    row: u32,
    l: u32,
    gate: [u16; 4],
    up: [f32; 4],
) {
    for i in 0..2 {
        let dest = ld(meta, 1 + 2 * l + i) as u32;
        if dest < slots {
            for j in 0..2 {
                let col = row + j * 8;
                let packed = (col / 32) * 32 + (col % 8) / 2 * 8 + (col % 32) / 8 * 2 + col % 2;
                let k = (i + 2 * j) as usize;
                let a = f32::from_bits((gate[k] as u32) << 16);
                let b = f32::from_bits((bf(up[k]) as u32) << 16);
                *y.add((dest * 512 + packed) as usize) = bf(a * b);
            }
        }
    }
}

// Half of the CTA computes each projection. Its matching lane in the
// other half uses exactly the same slots and accumulator element order.
#[inline(always)]
unsafe fn exchange(
    y: *mut u16,
    meta: *const i32,
    slots: u32,
    row: u32,
    l: u32,
    acc: [f32; 4],
    silu: *const u16,
) {
    let address: u32;
    asm!("{{ .shared .align 16 .b8 gate_words[1024]; mov.u32 {p},gate_words; }}",p=out(reg32)address,options(nostack));
    let i = _thread_idx_x();
    let half = _block_dim_x() / 2;
    if i < half {
        let [a, b, c, d] = lookup(acc, silu);
        let left = (a as u32) | ((b as u32) << 16);
        let right = (c as u32) | ((d as u32) << 16);
        asm!("st.shared.v2.b32 [{p}],{{{a},{b}}};",p=in(reg32)address+8*i,a=in(reg32)left,b=in(reg32)right,options(nostack));
    }
    // Read the consumer lane at the barrier. Otherwise LLVM may fold the
    // two tests together and duplicate bar.sync into disjoint branches.
    let i: u32;
    asm!("bar.sync 0;mov.u32 {i}, %tid.x;",i=out(reg32)i,options(nostack));
    if i >= half {
        let a: u32;
        let b: u32;
        asm!("ld.shared.v2.b32 {{{a},{b}}},[{p}];",p=in(reg32)address+8*(i-half),a=out(reg32)a,b=out(reg32)b,options(nostack));
        emit_gate(
            y,
            meta,
            slots,
            row - 512,
            l,
            [a as u16, (a >> 16) as u16, b as u16, (b >> 16) as u16],
            acc,
        );
    }
}

#[inline(always)]
unsafe fn apply<
    const K: u32,
    const M: u32,
    const TWO: bool,
    const VECTORS: bool,
    const NARROW: bool,
    const MODE: u32,
>(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    scale: *const u16,
    column: *const u32,
    book: *const u32,
    labels: *const i32,
    y: *mut u16,
    control: u64,
    silu: *const u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t & 31;
    let row = if MODE == 2 {
        let half = _block_dim_x() / 2;
        let i = _thread_idx_x();
        (_block_idx_x() * half + i % half) / 32 * 16 + lane / 4 + (i / half) * 512
    } else {
        t / 32 * 16 + lane / 4
    };
    let l = lane % 4;
    let slot = _block_idx_y();
    let mapped = control & 1 != 0;
    let sorted = control & 2 != 0;
    if MODE != 0 && (!mapped || sorted) {
        return;
    }
    let cap = (control >> 2) & 1023;
    let slots = (control >> 12) as u32;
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
    let shared = if VECTORS {
        prefetch(book)
    } else {
        stage::<TWO, false>(book)
    };
    let e = id as u32;
    let ix = if mapped {
        ld(meta, 1 + lane / 4) as u32
    } else {
        slot
    };
    let index = if ix < slots { ix } else { 0 };
    let input = if K == 2048 && !sorted {
        index / 8
    } else {
        index
    };
    // The short down projection spans just four K panels. Reuse the
    // 4 KiB book for the other half of its output rows in the same CTA.
    // The up projection keeps all sixteen K panels and one row tile.
    let passes = if (NARROW && K == 512) || MODE == 1 {
        2
    } else {
        1
    };
    let mut gates = [0u16; 4];
    for pass in 0..passes {
        let row = row + pass * (M / 2);
        let mut acc = [0f32; 4];
        let mut other = [0f32; 4];
        for panel in 0..K / 128 {
            let g = (e * M + row) * (K / 128) + panel;
            let tile = (e * M + row) / 16 * (K / 128) + panel;
            let [u, v] = Panel::<TWO>::load(low, high, scale, tile, lane, g, 8 * (K / 128));
            let [r, s] = if MODE == 3 {
                Panel::<TWO>::load(
                    low,
                    high,
                    scale,
                    tile + (512 / 16) * (K / 128),
                    lane,
                    g + 512 * (K / 128),
                    8 * (K / 128),
                )
            } else {
                [
                    Panel::<TWO> {
                        sym: [0; 3],
                        step: 0.0,
                    },
                    Panel::<TWO> {
                        sym: [0; 3],
                        step: 0.0,
                    },
                ]
            };
            let col = e * K / 2 + panel * 64 + l;
            let ix = input * K / 2 + panel * 64 + l;
            if VECTORS && pass == 0 && panel == 0 {
                asm!("cp.async.wait_group 0; bar.sync 0;", options(nostack));
            }
            macro_rules! issue {
                ($pos:literal) => {{
                    // Each activation tile of 16 paired BF16 words has already
                    // been transposed by the router or the SiLU epilogue.
                    let xv = if VECTORS {
                        vector(x, ix - l + 4 * l + 16 * $pos)
                    } else {
                        [0; 4]
                    };
                    // ColumnPlan uses the same 4x4 transpose as the inputs.
                    let cv = if NARROW {
                        vector(column, col + 3 * l + 16 * $pos)
                    } else {
                        [0; 4]
                    };
                    macro_rules! step {
                        ($delta:literal) => {{
                            let t = $pos * 4 + $delta;
                            macro_rules! weights {
                                ($left:ident,$right:ident) => {{
                                    if NARROW {
                                        let c0 = cv[$delta as usize];
                                        let c1 = cv[$delta as usize + 1];
                                        [
                                            $left.column_first(shared, t, c0),
                                            $right.column_first(shared, t, c0),
                                            $left.column_first(shared, t + 1, c1),
                                            $right.column_first(shared, t + 1, c1),
                                        ]
                                    } else {
                                        let c0 = ld(column, col + 4 * t);
                                        let c1 = ld(column, col + 4 * t + 4);
                                        let a = $left.values(shared, t, c0);
                                        let b = $right.values(shared, t, c0);
                                        let c = $left.values(shared, t + 1, c1);
                                        let d = $right.values(shared, t + 1, c1);
                                        [a, b, c, d]
                                    }
                                }};
                            }
                            let [a, b, c, d] = weights!(u, v);
                            let (x0, x1) = if VECTORS {
                                (xv[$delta as usize], xv[$delta as usize + 1])
                            } else {
                                (ld(x, ix + 4 * t), ld(x, ix + 4 * t + 4))
                            };
                            acc = mma([a, b, c, d], x0, x1, acc);
                            if MODE == 3 {
                                other = mma(weights!(r, s), x0, x1, other);
                            }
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

        if MODE == 1 {
            if pass == 0 {
                gates = lookup(acc, silu);
            } else {
                emit_gate(y, meta, slots, row - 512, l, gates, acc);
            }
        } else if MODE == 2 {
            exchange(y, meta, slots, row, l, acc, silu);
        } else if MODE == 3 {
            emit_gate(y, meta, slots, row, l, lookup(acc, silu), other);
        } else if mapped {
            for i in 0..2 {
                let z = ld(meta, 1 + l * 2 + i) as u32;
                if z < slots {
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
}
macro_rules! entry {
    ($name:ident,$k:literal,$m:literal,$two:literal,$vec:literal,$narrow:literal) => {
        const _: () = assert!((!$two || !$vec) && (!$narrow || $vec));
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            scale: *const u16,
            column: *const u32,
            book: *const u32,
            labels: *const i32,
            y: *mut u16,
            control: u64,
        ) {
            apply::<$k, $m, $two, $vec, $narrow, 0>(
                x,
                low,
                high,
                scale,
                column,
                book,
                labels,
                y,
                control,
                core::ptr::null(),
            )
        }
    };
}
entry!(w3_up, 2048, 1024, false, false, false);
entry!(w3_down, 512, 2048, false, false, false);
entry!(w2_up, 2048, 1024, true, false, false);
entry!(w2_down, 512, 2048, true, false, false);

// SAFETY: x and book must be 16-byte aligned. The x rows contain one
// transposed 4x4 word tile per 32 BF16 inputs. Only eight-slot jobs use it.
entry!(w3_vectors_up, 2048, 1024, false, true, false);
entry!(w3_vectors_down, 512, 2048, false, true, false);

// SAFETY: also requires mapped, unsorted jobs, 16-byte aligned
// transposed finite column factors, and two output tiles
// per warp in the down projection. Each pass writes disjoint rows.
entry!(w3_narrow_up, 2048, 1024, false, true, true);
entry!(w3_narrow_down, 512, 2048, false, true, true);

// SAFETY: eight-slot mapped, unsorted private jobs only. All requests
// are active. Launch 2, 4 or 8 complete warps per CTA, 32 warps/slot
// for serial and twin or 64 for shared. Provide 65536 BF16 SiLU entries,
// 512 BF16 outputs per slot and the same operands as the vector up path.
// Narrow uses validated transposed FP16 column factors.
macro_rules! gated {
    ($name:ident,$narrow:literal,$mode:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            scale: *const u16,
            column: *const u32,
            book: *const u32,
            labels: *const i32,
            y: *mut u16,
            silu: *const u16,
            control: u64,
        ) {
            apply::<2048, 1024, false, true, $narrow, $mode>(
                x, low, high, scale, column, book, labels, y, control, silu,
            )
        }
    };
}
gated!(w3_vectors_gate_serial, false, 1);
gated!(w3_vectors_gate_shared, false, 2);
gated!(w3_vectors_gate_twin, false, 3);
gated!(w3_narrow_gate_serial, true, 1);
gated!(w3_narrow_gate_shared, true, 2);
gated!(w3_narrow_gate_twin, true, 3);

// Offline bit check. Reuse the actual vector loads, index extraction
// and two multiply steps. Emit every BF16 pair immediately before MMA.
// Grid x covers E*M*4 threads, grid y enumerates K/128 panels.
#[inline(always)]
unsafe fn restore<const TWO: bool>(
    low: *const u32,
    high: *const u32,
    scale: *const u16,
    column: *const u32,
    book: *const u32,
    y: *mut u32,
) {
    let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = tid % 32;
    let r = tid / 64 * 16 + lane / 4;
    let l = lane % 4;
    let panels = _grid_dim_y();
    let panel = _block_idx_y();
    let tile = tid / 64 * panels + panel;
    let group = r * panels + panel;
    let row = tid / 32 % 2;
    let two = Panel::<TWO>::load(low, high, scale, tile, lane, group, 8 * panels);
    let w = two[row as usize];
    let m = if panels == 16 { 1024 } else { 2048 };
    let col = (r / m * panels + panel) * 64 + l;
    let shared = stage::<TWO, false>(book);
    for i in 0..16 {
        let pair = w.values(shared, i, ld(column, col + 4 * i));
        let p = (group + row * 8 * panels) * 64 + 4 * i + l;
        *y.add(p as usize) = pair;
    }
}

macro_rules! audit {
    ($name:ident,$two:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            low: *const u32,
            high: *const u32,
            scale: *const u16,
            column: *const u32,
            book: *const u32,
            y: *mut u32,
        ) {
            restore::<$two>(low, high, scale, column, book, y)
        }
    };
}
audit!(w3_restore, false);
audit!(w2_restore, true);
