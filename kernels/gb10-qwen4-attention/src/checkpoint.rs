//! Lossless checkpoint storage for contiguous private BF16 rows.
//! An 8-value group uses two low-byte words plus eight nibbles (sign
//! and low three magnitude bits of the high byte). Exceptions retain
//! all four missing bits and the absolute position in one u32.
//!
//! SAFETY: pack, unpack, match operate on N=2048*grid.x BF16 values,
//! 256 threads per block and N <= 2^28. BF16 sources/dests and compact
//! arrays (3*N/8 words) are 16-byte aligned and disjoint. The high-byte
//! window starts in 0..=120. Counters start at zero. Pack never writes
//! past N/32 exception words. Only the private, complete list returned
//! by a successful pack is used to recover or compare exception bits.
//! fix and test take ceil(count/256) blocks of 256 threads, with N in
//! the high half and the valid side length in the low half of control.
//! Match and test share an aligned [count, mismatch] u32 result pair.
use super::tiles::global;
use core::arch::{asm, nvptx::*};
#[inline(always)]
unsafe fn perm<const CODE: u32>(x: u32, y: u32) -> u32 {
    let z: u32;
    asm!("prmt.b32 {z},{x},{y},{code};",x=in(reg32)x,y=in(reg32)y,z=out(reg32)z,code=const CODE,options(nostack,nomem,pure));
    z
}
#[inline(always)]
fn nibbles(v: u32) -> u32 {
    (v & 0x07070707) | ((v >> 4) & 0x08080808)
}
#[inline(always)]
unsafe fn compact(w: [u32; 4]) -> [u32; 3] {
    let a = perm::<0x7531>(w[0], w[1]);
    let b = perm::<0x7531>(w[2], w[3]);
    [
        perm::<0x6420>(w[0], w[1]),
        perm::<0x6420>(w[2], w[3]),
        nibbles(a) | (nibbles(b) << 4),
    ]
}
#[inline(always)]
unsafe fn read(src: *const u32, i: u32, n: u32) -> [u32; 3] {
    let x: u32;
    let y: u32;
    asm!("ld.global.v2.u32 {{{x},{y}}},[{p}];",x=out(reg32)x,y=out(reg32)y,p=in(reg64)src.add((2*i)as usize),options(nostack,pure,readonly));
    [x, y, *src.add((2 * n + i) as usize)]
}
#[inline(always)]
unsafe fn lane() -> (u32, u32) {
    (_block_idx_x() * 256 + _thread_idx_x(), _grid_dim_x() * 256)
}
#[inline(always)]
unsafe fn write(p: *mut u32, i: u32, v: [u32; 3], n: u32) {
    asm!("st.global.v2.u32 [{p}],{{{a},{b}}};",p=in(reg64)p.add((2*i)as usize),a=in(reg32)v[0],b=in(reg32)v[1],options(nostack));
    *p.add((2 * n + i) as usize) = v[2];
}
#[inline(always)]
fn outside(raw: u32, bias: u32) -> bool {
    ((raw >> 8) & 127).wrapping_sub(bias) >= 8
}
#[inline(always)]
unsafe fn mark(p: *mut u32) {
    asm!("red.global.or.b32 [{p}],1;",p=in(reg64)p,options(nostack));
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn save_bf12(
    x: *const u32,
    data: *mut u32,
    side: *mut u32,
    count: *mut u32,
    control: u64,
) {
    let (i, n) = lane();
    let w = global(x, i * 4);
    write(data, i, compact(w), n);
    let bias = control as u32;
    for j in 0..8u32 {
        let v = w[(j / 2) as usize] >> (16 * (j % 2));
        if outside(v, bias) {
            let target: u32;
            asm!("atom.global.add.u32 {dst},[{p}],1;",p=in(reg64)count,dst=out(reg32)target,options(nostack));
            if target < n / 4 {
                *side.add(target as usize) = ((8 * i + j) << 4) | ((v >> 11) & 15);
            }
        }
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn match_bf12(
    x: *const u32,
    data: *const u32,
    status: *mut u32,
    control: u64,
) {
    let (i, n) = lane();
    let w = global(x, i * 4);
    let a = compact(w);
    let b = read(data, i, n);
    let mut changed = 0;
    for j in 0..3 {
        changed |= a[j] ^ b[j];
    }
    let mut votes: u32;
    asm!("{{.reg .pred p;setp.ne.u32 p,{x},0;vote.sync.ballot.b32 {v},p,0xffffffff;}}",x=in(reg32)changed,v=out(reg32)votes,options(nostack));
    if i % 32 == 0 && votes != 0 {
        mark(status.add(1));
    }
    // The saved coordinates are distinct. Equal low bits, equal high
    // bits there, and the same exception count prove set equality.
    let bias = control as u32;
    let mut count = 0;
    for j in 0..8u32 {
        let v = w[(j / 2) as usize] >> (16 * (j % 2));
        count += outside(v, bias) as u32;
    }
    if count != 0 {
        asm!("red.global.add.u32 [{p}],{x};",p=in(reg64)status,x=in(reg32)count,options(nostack));
    }
}
#[inline(always)]
fn reconstruct(p: u32, base: u32) -> u32 {
    let start = base * 0x01010101;
    let mag = (((p & 0x07070707) | 0x80808080) - start) & 0x07070707;
    (mag + start) | ((p & 0x08080808) << 4)
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn read_bf12(data: *const u32, dest: *mut u32, control: u64) {
    let (i, n) = lane();
    let [a, b, c] = read(data, i, n);
    let v = reconstruct(c, control as u32);
    let z = reconstruct(c >> 4, control as u32);
    let out = [
        perm::<0x5140>(a, v),
        perm::<0x7362>(a, v),
        perm::<0x5140>(b, z),
        perm::<0x7362>(b, z),
    ];
    let [p, q, r, s] = out;
    asm!("st.global.v4.u32 [{ptr}],{{{p},{q},{r},{s}}};",ptr=in(reg64)dest.add((4*i)as usize),p=in(reg32)p,q=in(reg32)q,r=in(reg32)r,s=in(reg32)s,options(nostack));
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn fix_bf12(data: *mut u16, entries: *const u32, control: u64) {
    let i = _block_idx_x() * 256 + _thread_idx_x();
    if i < control as u32 {
        let encoded = *entries.add(i as usize);
        if (encoded >> 4) >= (control >> 32) as u32 {
            return;
        }
        let addr = data.add((encoded >> 4) as usize);
        *addr = (*addr & 0x87ff) | ((encoded as u16 & 15) << 11);
    }
}
#[no_mangle]
pub unsafe extern "ptx-kernel" fn test_bf12(
    x: *const u16,
    entries: *const u32,
    status: *mut u32,
    control: u64,
) {
    let i = _block_idx_x() * 256 + _thread_idx_x();
    if i < control as u32 {
        let encoded = *entries.add(i as usize);
        if (encoded >> 4) >= (control >> 32) as u32 {
            mark(status.add(1));
            return;
        }
        let v = *x.add((encoded >> 4) as usize);
        if ((v as u32 >> 11) & 15) != (encoded & 15) {
            mark(status.add(1));
        }
    }
}
