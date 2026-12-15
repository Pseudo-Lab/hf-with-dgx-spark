//! Tiled Qwen 4 index scores for a single unpadded GB10 prefill.
//!
//! q is stored as [16, 8, rows, 4] and k as [16, 8, cols]. Input padding
//! is zeroed. The selector never reads an unwritten tile. Each CTA uses
//! 128 threads for a 32 x 32 tile with four heads per query.
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn fma(x: f32, y: f32, z: f32) -> f32 {
    let r: f32;
    asm!("fma.rn.f32 {r}, {x}, {y}, {z};",r=out(reg32)r,x=in(reg32)x,y=in(reg32)y,z=in(reg32)z,options(pure,nomem,nostack));
    r
}
#[inline(always)]
unsafe fn load(p: *const f32, i: u32) -> [f32; 4] {
    let a: f32;
    let b: f32;
    let c: f32;
    let d: f32;
    asm!("ld.global.v4.f32 {{{a},{b},{c},{d}}}, [{addr}];",addr=in(reg64)p.add(i as usize),a=out(reg32)a,b=out(reg32)b,c=out(reg32)c,d=out(reg32)d,options(readonly,nostack));
    [a, b, c, d]
}
#[inline(always)]
unsafe fn save(p: *mut f32, i: u32, y: [f32; 4]) {
    asm!("st.global.v4.f32 [{addr}], {{{a},{b},{c},{d}}};",addr=in(reg64)p.add(i as usize),a=in(reg32)y[0],b=in(reg32)y[1],c=in(reg32)y[2],d=in(reg32)y[3],options(nostack));
}

// Load four adjacent head values and eight keys. Advancing b within
// one group advances the original reduction index by 16, not by one.
#[inline(always)]
unsafe fn advance(
    q: *const f32,
    k: *const f32,
    rows: u32,
    cols: u32,
    i: u32,
    x: u32,
    r: u32,
    part: &mut [[f32; 8]; 4],
) {
    let left = load(q, (r * rows + i) * 4);
    let first = load(k, r * cols + x);
    let second = load(k, r * cols + x + 16);
    for h in 0..4 {
        for j in 0..4 {
            part[h][j] = fma(left[h], first[j], part[h][j]);
            part[h][j + 4] = fma(left[h], second[j], part[h][j + 4]);
        }
    }
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn score(q: *const f32, k: *const f32, out: *mut f32) {
    let row = _block_idx_y() * 32;
    let col = _block_idx_x() * 32;
    // Rows up to 2048 tokens have no lossy cutoff. Later rows
    // cannot use a complete group beyond the end of this tile.
    if row < 2048 || (row + 32) / 4 <= col {
        return;
    }
    let rows = _grid_dim_y() * 32;
    let cols = _grid_dim_x() * 32;
    let i = row + _thread_idx_x() / 4;
    let x = col + _thread_idx_x() % 4 * 4;
    let mut sums = [[0.0f32; 8]; 4];
    for a in 0..16 {
        let mut part = [[0.0f32; 8]; 4];
        // Keep eight independent loads in flight without unrolling
        // all sixteen partial sums. Explicit FMA prevents reassociation.
        macro_rules! step {
            ($b:literal) => {
                advance(q, k, rows, cols, i, x, 8 * a + $b, &mut part)
            };
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        step!(4);
        step!(5);
        step!(6);
        step!(7);
        for h in 0..4 {
            for j in 0..8 {
                sums[h][j] += part[h][j];
            }
        }
    }
    for bank in 0..2 {
        let mut values = [0.0; 4];
        for j in 0..4 {
            let mut sum = 0.0f32;
            for h in 0..4 {
                let v = sums[h][bank * 4 + j];
                sum += if v < 0.0 { 0.0 } else { v };
            }
            values[j] = sum * 0.08838834764831843f32;
        }
        save(out, i * cols + x + bank as u32 * 16, values);
    }
}
