//! One full warp for each 128-channel Qwen4 gate.
//! See the Python wrapper for the supported input and stream contract.
use cuda_core::simt::LaunchConfig;
use cuda_device::cuda_module;
use kernels_cuda_oxide::cuda_error;
use tvm_ffi::{Error, Result, Tensor, VALUE_ERROR};

#[cuda_module]
mod kernels {
    use cuda_device::convert::cvt_bf16x2_f32 as pack;
    use cuda_device::float::{add_rn_f32 as add, mul_rn_f32 as mul, rsqrt_approx_f32};
    use cuda_device::warp::shuffle_xor_f32 as xor;
    use cuda_device::{DisjointSlice, kernel, thread};

    #[inline(always)]
    fn lo(x: u32) -> f32 {
        f32::from_bits(x << 16)
    }

    #[inline(always)]
    fn hi(x: u32) -> f32 {
        f32::from_bits(x & 0xffff_0000)
    }

    #[inline(always)]
    fn scale(x: u32, g: u32, w: u32, inv: f32, lut: &[f32]) -> u32 {
        // SAFETY: Both indices are zero extended 16-bit values and
        // the only launcher requires a table of exactly 65,536 entries.
        let ga = unsafe { *lut.get_unchecked((g & 65535) as usize) };
        let gb = unsafe { *lut.get_unchecked((g >> 16) as usize) };
        let n = pack(mul(lo(x), inv), mul(hi(x), inv));
        let p = pack(mul(lo(w), lo(n)), mul(hi(w), hi(n)));
        pack(mul(lo(p), ga), mul(hi(p), gb))
    }

    #[kernel]
    pub fn norm(x: &[i64], g: &[i64], w: &[i64], lut: &[f32], mut out: DisjointSlice<i64>) {
        let lane = thread::threadIdx_x() as usize;
        let i = (32 * thread::blockIdx_x() + lane as u32) as usize;
        // SAFETY: The sole launcher below always covers n words with n/32
        // full 1D warps. The checked lengths imply i < n, lane < 32.
        // The lane owns word i exclusively for the duration of the launch.
        unsafe {
            let dest = out.get_unchecked_mut(i);
            let v = *x.get_unchecked(i) as u64;
            let gate = *g.get_unchecked(i) as u64;
            let wt = *w.get_unchecked(lane) as u64;
            let first = v as u32;
            let second = (v >> 32) as u32;
            let a = lo(first);
            let b = hi(first);
            let c = lo(second);
            let d = hi(second);
            let s = add(add(add(mul(a, a), mul(b, b)), mul(c, c)), mul(d, d));
            let s = add(s, xor(s, 16));
            let s = add(s, xor(s, 8));
            let s = add(s, xor(s, 4));
            let s = add(s, xor(s, 2));
            let s = add(s, xor(s, 1));
            let inv = rsqrt_approx_f32(add(mul(s, 0.0078125), 0.000001));
            let a = scale(first, gate as u32, wt as u32, inv, lut);
            let b = scale(second, (gate >> 32) as u32, (wt >> 32) as u32, inv, lut);
            *dest = ((a as u64) | ((b as u64) << 32)) as i64;
        }
    }
}

fn norm_gated(x: Tensor, gate: Tensor, weight: Tensor, lookup: Tensor, out: Tensor) -> Result<()> {
    let n = x.numel();
    if n == 0
        || n > (1 << 29) - 32
        || n % 32 != 0
        || gate.numel() != n
        || out.numel() != n
        || weight.numel() != 32
        || lookup.numel() != 65536
    {
        return Err(Error::new(
            VALUE_ERROR,
            "expected complete 128-channel BF16 rows",
            "",
        ));
    }
    let addr = out.data_ptr() as usize;
    for (arg, length, align) in [
        (&x, n * 8, 8),
        (&gate, n * 8, 8),
        (&weight, 256, 8),
        (&lookup, 262144, 4),
    ] {
        let ptr = arg.data_ptr() as usize;
        if ptr % align != 0
            || addr % 8 != 0
            || ptr == 0
            || addr == 0
            || (ptr < addr.saturating_add(n * 8) && addr < ptr.saturating_add(length))
        {
            return Err(Error::new(
                VALUE_ERROR,
                "expected aligned inputs and a separate output",
                "",
            ));
        }
    }
    let gpu = kernels_cuda_oxide::load(x.device(), kernels::from_module)?;
    let x = gpu.view::<i64>(&x)?;
    let gate = gpu.view::<i64>(&gate)?;
    let weight = gpu.view::<i64>(&weight)?;
    let lookup = gpu.view::<f32>(&lookup)?;
    let mut out = gpu.view::<i64>(&out)?;
    let config = LaunchConfig {
        grid_dim: ((n as u32) / 32, 1, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: shapes above give each warp 32 aligned, disjoint output
    // words. All four input tensors are immutable on this stream.
    unsafe {
        gpu.module
            .norm(&gpu.stream, config, &x, &gate, &weight, &lookup, &mut out)
    }
    .map_err(cuda_error)
}
tvm_ffi::tvm_ffi_dll_export_typed_func!(norm_gated, norm_gated);
