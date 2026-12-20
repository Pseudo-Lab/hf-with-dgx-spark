//! Eight output channels per warp in the 128-position BF16 verifier.
//!
//! SAFETY: bf16_panel.py checks the original exponent tiles and side indices
//! before capture. An alternative has its own immutable BF16 permutation.
//! Do not mix them. Both read X[8,K,16] at 32-byte alignment. Y is disjoint
//! and row-major by position. Launch exactly (sum(M)/8)*(8/G) warps with
//! K=2048 for M=8192 (+4096 for Z) or K=4096 for M=2048. G=1 or 2.
//! The host supplies shifts in 3..=7, with M/8 divisible by 2^shift.
use super::{
    exponent::{codes4, expand, expand_four, interleave, Data, LITERAL},
    int8_panel::wide,
    ld,
    paired_panel::mixed2,
    rows::{each, each2, each4, finish8},
    vector,
};
use core::arch::{asm, nvptx::*};

// A warp owns eight adjacent outputs at 16*G positions. The two half
// warps follow disjoint rows and advance in the original k mod 16 order.
type Sums<const G: usize> = [[[[f32; 2]; 8]; G]; 4];

#[inline(always)]
unsafe fn layout<const K: u32, const G: usize, T: Copy>(
    x: *const u32,
    main: T,
    gate: T,
    y: *mut u16,
    shift: u64,
) -> (*const u32, T, *mut u16, u32, u32, u32) {
    let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let warp = tid / 32;
    let panels = 8 / G as u32;
    let mask = (1u32 << shift as u32) - 1;
    let group = (warp & mask) | ((warp / panels) & !mask);
    let panel = (warp >> shift as u32) & (panels - 1);
    let start = panel * 16 * G as u32;
    let first = group * 8;
    let (weights, out, row, rows) = if K == 2048 && first >= 8192 {
        (gate, y.add(8192 * 128), first - 8192, 4096)
    } else {
        (main, y, first, if K == 2048 { 8192 } else { 2048 })
    };
    (
        x.add((start * K / 2) as usize),
        weights,
        out.add((start * rows) as usize),
        row,
        rows,
        tid % 32,
    )
}

// Four consecutive BF16 pairs are split across sixteen lanes. Only the
// storage order changes. Leave every individual mixed2 and finish8 intact.
#[inline(always)]
unsafe fn accumulate<const K: u32, const G: usize, const WIDE: bool>(
    x: *const u32,
    first: u32,
    words: [[u32; 4]; 4],
    sums: &mut Sums<G>,
) {
    each4!(4, b, {
        each2!(2, i, {
            let q = first + b as u32 * 32 + i as u32 * 16;
            each2!(G, g, {
                let offset = (g as u32 * K + q) * 8;
                let vals = if WIDE {
                    wide(x, offset)
                } else {
                    let [a, b, c, d] = vector(x, offset);
                    let [e, f, g, h] = vector(x, offset + 4);
                    [a, b, c, d, e, f, g, h]
                };
                each!(8, h, {
                    each4!(4, c, {
                        let weight = (words[c][b] >> (i * 16)) as u16;
                        let [s, t] = sums[c][g][h];
                        let (a, b) = mixed2(vals[h], weight, s, t);
                        sums[c][g][h] = [a, b];
                    });
                });
            });
        });
    });
}

#[inline(always)]
unsafe fn write<const G: usize>(dst: *mut u16, row: u32, rows: u32, lane: u32, sums: &Sums<G>) {
    let col = lane % 16;
    each4!(4, c, {
        each2!(G, g, {
            each2!(2, h, {
                let mut v = [0f32; 8];
                each4!(4, j, {
                    let [a, b] = sums[c][g][h * 4 + j];
                    v[2 * j] = a;
                    v[2 * j + 1] = b;
                });
                let word = finish8(v, col);
                let pos =
                    (((g * 2 + h) * 8) as u32 + col / 2) * rows + row + lane / 16 + 2 * c as u32;
                asm!("{{ .reg .pred wr; setp.eq.u32 wr,{odd},0;",
                    "@wr st.global.b16 [{p}],{v}; }}",
                    odd=in(reg32)(col&1),p=in(reg64)dst.add(pos as usize),
                    v=in(reg16)word, options(nostack));
            });
        });
    });
}

// Four adjacent row pairs share each input load. Consume a piece of
// every exponent group in lockstep to avoid a stack of restored rows.
// Each lane carries its own escape index into the next half.
#[inline(always)]
unsafe fn compact<const K: u32, const G: usize, const NIBBLES: bool>(
    x: *const u32,
    main: Data,
    gate: Data,
    y: *mut u16,
    shift: u64,
) {
    let (base, w, dst, row, rows, lane) = layout::<K, G, _>(x, main, gate, y, shift);
    let mut sums = [[[[0f32; 2]; 8]; G]; 4];
    let step = K / 1024;
    for tile in 0..step {
        let index = row / 2 * step + tile;
        let mut raw = [0u32; 4];
        let mut extra = [[0u32; 2]; 4];
        let mut start = [0u32; 4];
        each4!(4, c, {
            let word = ld(w.high, (index + c as u32 * step) * 224 + lane + 192);
            raw[c] = word;
            extra[c] = [expand_four(word), expand_four(word >> 16)];
        });
        macro_rules! half {
            ($half:expr) => {{
                let h = $half;
                let mut codes = [[0u32; 3]; 4];
                each4!(4, c, {
                    let p = (index + c as u32 * step) * 224 + lane + h * 96;
                    codes[c] = [ld(w.high, p), ld(w.high, p + 32), ld(w.high, p + 64)];
                });
                each4!(4, j, {
                    let mut decoded = [[0u32; 4]; 4];
                    each4!(4, c, {
                        each2!(2, b, {
                            let local = j * 2 + b;
                            let pos = h * 8 + local as u32;
                            let off = (index + c as u32 * step) * 512 + pos * 32 + lane;
                            let lo = ld(w.low, off);
                            let q = codes4(codes[c], local);
                            let hi = expand::<NIBBLES>(q, extra[c], &mut start[c]);
                            let hi = if raw[c] >= LITERAL {
                                ld(w.side, (raw[c] & 0x00ffffff) * 16 + pos)
                            } else {
                                hi
                            };
                            let z = interleave(lo, hi);
                            decoded[c][b] = z[0];
                            decoded[c][2 + b] = z[1];
                        });
                    });
                    let first = tile * 1024 + (h * 4 + j as u32) * 128 + lane % 16;
                    accumulate::<K, G, true>(base, first, decoded, &mut sums);
                });
            }};
        }
        if G == 1 {
            half!(0u32);
            half!(1u32);
        } else {
            for h in 0..2 {
                half!(h);
            }
        }
    }
    write(dst, row, rows, lane, &sums);
}

macro_rules! compact_entry {
    ($name:ident, $k:literal, $g:literal, $nib:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            low: *const u32,
            high: *const u32,
            side: *const u32,
            low_z: *const u32,
            high_z: *const u32,
            side_z: *const u32,
            y: *mut u16,
            shift: u64,
        ) {
            compact::<$k, $g, $nib>(
                x,
                Data { low, high, side },
                Data {
                    low: low_z,
                    high: high_z,
                    side: side_z,
                },
                y,
                shift,
            );
        }
    };
}
compact_entry!(bf16_compact_in128, 2048, 2, false);
compact_entry!(bf16_compact_out128, 4096, 1, true);

// Each 128-k block consists of [4 row pairs, 32 lanes, 4 words].
// The whole record is filled on the device once, before graph capture.
#[inline(always)]
unsafe fn prepared<const K: u32>(
    x: *const u32,
    main: *const u32,
    gate: *const u32,
    y: *mut u16,
    shift: u64,
) {
    let (base, w, dst, row, rows, lane) = layout::<K, 1, _>(x, main, gate, y, shift);
    let table = w.add((row * K / 2) as usize);
    let mut sums = [[[[0f32; 2]; 8]; 1]; 4];
    for j in 0..K / 128 {
        let mut decoded = [[0u32; 4]; 4];
        each4!(4, c, {
            decoded[c] = vector(table, ((j * 4 + c as u32) * 32 + lane) * 4);
        });
        let first = j * 128 + lane % 16;
        if K == 2048 {
            accumulate::<K, 1, true>(base, first, decoded, &mut sums);
        } else {
            accumulate::<K, 1, false>(base, first, decoded, &mut sums);
        }
    }
    write(dst, row, rows, lane, &sums);
}

macro_rules! prepared_entry {
    ($name:ident, $k:literal) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            x: *const u32,
            main: *const u32,
            gate: *const u32,
            y: *mut u16,
            shift: u64,
        ) {
            prepared::<$k>(x, main, gate, y, shift);
        }
    };
}
prepared_entry!(bf16_prepared_in128, 2048);
prepared_entry!(bf16_prepared_out128, 4096);

// SAFETY: launch rows/8 blocks of four warps.
// Rows is 2560*n, 1<=n<=97. The 128 packed inputs have 2048 channels.
// Matrix is [rows/8,16,4,2,16,4,2] BF16. Pairs of adjacent 16-position
// panels share the same sixteen loads of each eight-channel weight group.
// Shift the position pair after 64 groups. 2560/8 is divisible by 64.
#[no_mangle]
pub unsafe extern "ptx-kernel" fn vocab_prepared_d128(
    x: *const u32,
    matrix: *const u32,
    y: *mut u16,
    rows: u64,
) {
    let tid = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let warp = tid / 32;
    let group = (warp & 63) | ((warp >> 2) & !63);
    let start = ((warp >> 6) & 3) * 32;
    let lane = tid % 32;
    let base = x.add((start * 1024) as usize);
    let words = matrix.add((group * 8 * 1024) as usize);
    let mut sums = [[[[0f32; 2]; 8]; 2]; 4];
    for step in 0..8 {
        let mut all = [[[0u32; 4]; 4]; 2];
        each2!(2, s, {
            let j = step * 2 + s as u32;
            each4!(4, c, {
                all[s][c] = vector(words, ((j * 4 + c as u32) * 32 + lane) * 4);
            });
        });
        each2!(2, s, {
            let first = (step * 2 + s as u32) * 128 + lane % 16;
            accumulate::<2048, 2, true>(base, first, all[s], &mut sums);
        });
    }
    let stride = rows as u32;
    write(
        y.add((start * stride) as usize),
        group * 8,
        stride,
        lane,
        &sums,
    );
}
