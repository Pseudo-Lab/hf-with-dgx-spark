//! W3 prefill for a single token routed to a particular expert.
//!
//! SAFETY: see prefill.rs. The private scheduler issues one block row
//! per singleton with a disjoint BF16 result, or an unused sentinel.
//! Each of the 32 blocks has four full warps. X, column, low, and the
//! pair book are 16-byte aligned. Each row contains 512 BF16 inputs.
//! The job is uniform for all threads at the shared-memory barrier.

use super::{
    experts::bf,
    ld, vector,
    w3::{prefetch, Panel},
};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn peer(a: u32, mask: u32) -> u32 {
    let y: u32;
    asm!("shfl.sync.bfly.b32 {v},{x},{lane},31,0xffffffff;",v=out(reg32)y,x=in(reg32)a,lane=in(reg32)mask,options(nostack));
    y
}

#[inline(always)]
fn rotate(mut v: [u32; 4], l: u32) -> [u32; 4] {
    if l & 1 != 0 {
        v = [v[1], v[0], v[3], v[2]];
    }
    if l & 2 != 0 {
        v = [v[2], v[3], v[0], v[1]];
    }
    v
}

// Within four lanes, thread l holds the two adjacent pair codes
// at offsets 2*l and 8+2*l of each 16-input group. Each word packs
// the two lookup indices. Transpose them before any rounding. At
// step q, source s sends word s XOR q to lane s XOR q. The final
// rotation restores ascending source order for the serial sum.
#[inline(always)]
unsafe fn transpose(v: [u32; 4], l: u32) -> [u32; 4] {
    let a = rotate(v, l);
    rotate([a[0], peer(a[1], 1), peer(a[2], 2), peer(a[3], 3)], l)
}

#[inline(always)]
unsafe fn dot(a: u32, b: u32, sum: f32) -> f32 {
    use super::prefill::mac;
    let acc = mac(a as u16, b as u16, sum);
    mac((a >> 16) as u16, (b >> 16) as u16, acc)
}

#[inline(always)]
unsafe fn partial(
    p: Panel<false, false>,
    shared: u32,
    x: *const u32,
    column: *const u32,
    start: u32,
    expert: u32,
    tile: u32,
    section: u32,
    l: u32,
) -> f32 {
    let pair = |j: u32| {
        let k = section * 8 + 2 * j;
        p.index(k) | (p.index(k + 1) << 16)
    };
    let keys = transpose([pair(0), pair(1), pair(2), pair(3)], l);
    let first = tile * 64 + section * 32 + l * 8;
    let mut acc = 0f32;
    for z in 0..2 {
        let at = first + z * 4;
        let b = vector(x, start * 256 + at);
        let c = vector(column, expert * 256 + at);
        for j in 0..4 {
            let key = (keys[j] >> (16 * z)) & 1023;
            let w = p.column_key(shared, key, c[j]);
            acc = dot(w, b[j], acc);
        }
    }
    acc
}

#[no_mangle]
pub unsafe extern "ptx-kernel" fn w3_one_down(
    x: *const u32,
    low: *const u32,
    high: *const u32,
    scale: *const u16,
    column: *const u32,
    book: *const u32,
    offs: *const u32,
    labels: *const u32,
    y: *mut u16,
) {
    let t = _block_idx_x() * _block_dim_x() + _thread_idx_x();
    let lane = t % 32;
    let row = lane / 4;
    let l = lane % 4;
    let r = t / 32;
    let slot = ld(labels, _block_idx_y());
    if slot == u32::MAX {
        return;
    }
    let start = if slot == 0 { 0 } else { ld(offs, slot - 1) };
    let e = slot % 256;
    let shared = prefetch(book);
    let mut down = [[0f32; 8]; 2];
    for i in 0..4 {
        let g = (e * 128 + r) * 4 + i;
        let base = ((e * 128 + r) * 16 + row) * 4 + i;
        let panels = Panel::<false, false>::load(low, high, scale, g, lane, base, 32);
        if i == 0 {
            asm!("cp.async.wait_group 0;bar.sync 0;", options(nostack));
        }
        let a = [
            [
                partial(panels[0], shared, x, column, start, e, i, 0, l),
                partial(panels[0], shared, x, column, start, e, i, 1, l),
            ],
            [
                partial(panels[1], shared, x, column, start, e, i, 0, l),
                partial(panels[1], shared, x, column, start, e, i, 1, l),
            ],
        ];
        // Keep constant register indexes even with a rolled tile loop.
        macro_rules! put {
            ($p:literal) => {
                if i == $p {
                    down[0][$p * 2] = a[0][0];
                    down[0][$p * 2 + 1] = a[0][1];
                    down[1][$p * 2] = a[1][0];
                    down[1][$p * 2 + 1] = a[1][1];
                }
            };
        }
        put!(0);
        put!(1);
        put!(2);
        put!(3);
    }
    for h in 0..2 {
        // The pinned GEMV halves 32 partials at distances 16,8,4,2,1.
        let p = down[h];
        let a = (p[0] + p[4]) + (p[2] + p[6]);
        let b = (p[1] + p[5]) + (p[3] + p[7]);
        let part = a + b;
        let c = part + f32::from_bits(peer(part.to_bits(), 2));
        let result = c + f32::from_bits(peer(c.to_bits(), 1));
        if l == 0 {
            *y.add((start * 2048 + r * 16 + row) as usize + h * 8) = bf(result);
        }
    }
}
