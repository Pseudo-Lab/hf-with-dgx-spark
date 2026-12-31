//! Lane-independent W4A8 and W8A8 operators for the MTP draft.
//! No target-model projection or KV cache uses these weights.
use super::{
    bf16,
    block::{fetch, packed, shared},
    load, mma,
};
use core::arch::{asm, nvptx::*};

#[inline(always)]
unsafe fn vector<const K: u32, const M: u32, const B: u32, const NW: u32, const EXPERT: bool>(
    w: *const u32,
    sw: *const f32,
    x: *const u32,
    sx: *const f32,
    y: *mut u16,
    ids: *const u64,
) {
    // Tile the rows of the selected projections only. Eight routes read
    // the same input for gate/up and distinct 512-vectors for down.
    let groups = K / 128;
    let block = _block_idx_x();
    let dst = block * 16;
    let slot = block / (M / 16);
    let expert = if EXPERT {
        load(ids, slot) as u32 & 255
    } else {
        0
    };
    let tile = expert * (M / 16) + block % (M / 16);
    // Preserve the original eight routes per lane. The up projections
    // share one activation per lane. Each down route owns its activation.
    let source = if !EXPERT {
        0
    } else if K == 512 {
        slot * groups
    } else {
        (slot / 8) * groups
    };
    let tid = _thread_idx_x();
    let warp = tid / 32;
    let lane = tid % 32;
    let pos = lane / 4;
    let mut a = 0.0f32;
    let mut b = 0.0f32;
    // Duplicate the activation column in the operand registers. No
    // padded input or dummy output in device memory.
    for i in 0..groups / NW {
        let g = warp + i * NW;
        let row = tile * groups + g;
        let base = (source + g) * 32 + lane % 4;
        let mut acc = [0i32; 4];
        macro_rules! dot {
            ($j:expr) => {{
                let weight = packed::<B>(w, (row * 4 + $j) * 32 + lane);
                let p = load(x, base + $j * 8);
                let q = load(x, base + $j * 8 + 4);
                acc = mma(weight, p, q, acc);
            }};
        }
        dot!(0);
        dot!(1);
        dot!(2);
        dot!(3);
        let step = load(sx, source + g);
        a += acc[0] as f32 * (load(sw, row * 16 + pos) * step);
        b += acc[2] as f32 * (load(sw, row * 16 + pos + 8) * step);
    }
    let sm: u32;
    asm!("{{.shared .align 16 .b8 lanes[{bytes}];mov.u32 {p},lanes;}}",bytes=const NW*64,p=out(reg32)sm,options(nostack));
    if lane % 4 == 0 {
        shared(sm + warp * 64 + pos * 4, a);
        shared(sm + warp * 64 + pos * 4 + 32, b);
    }
    asm!("bar.sync 0;", options(nostack));
    if tid < 16 {
        let mut v = fetch(sm + tid * 4);
        for j in 1..NW {
            v += fetch(sm + j * 64 + tid * 4);
        }
        *y.add((dst + tid) as usize) = bf16(v);
    }
}

// SAFETY: (EXPERT ? 8*N : 1)*M/16 blocks, 32*NW threads. The packed
// matrix has (EXPERT ? 256 : 1)*M rows by K signed B-bit weights.
// x INT8[N,K], or [8*N,512] on the routed down projection. N=1 for
// Q/O, N=1,4,8 for experts. Separate
// FP32 scales per 128 elements. With experts, ids is a device buffer of
// 8*N int64 route IDs. The address uses only their low byte. y has 16 BF16
// elements per block. Weights aligned to 16 bytes and no aliasing.
macro_rules! emit {
    ($name:ident,$k:expr,$m:expr,$b:expr,$nw:expr,$routed:expr) => {
        #[no_mangle]
        pub unsafe extern "ptx-kernel" fn $name(
            w: *const u32,
            sw: *const f32,
            x: *const u32,
            sx: *const f32,
            y: *mut u16,
            ids: *const u64,
        ) {
            vector::<$k, $m, $b, $nw, $routed>(w, sw, x, sx, y, ids)
        }
    };
}
emit!(vec_q_4_4, 2048, 8192, 4, 4, false);
emit!(vec_q_8_4, 2048, 8192, 8, 4, false);
emit!(vec_o_4_8, 4096, 2048, 4, 8, false);
emit!(vec_o_8_8, 4096, 2048, 8, 8, false);
emit!(vec_up_4_4, 2048, 1024, 4, 4, true);
emit!(vec_up_8_4, 2048, 1024, 8, 4, true);
emit!(vec_down_4_2, 512, 2048, 4, 2, true);
emit!(vec_down_8_2, 512, 2048, 8, 2, true);
