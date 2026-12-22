"""CUDA Rust membership for one unpadded Qwen 4 prefix on the pinned GB10 build."""

import ctypes
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from .runtime import supported, tensor

# Capacity is measured in groups, never tokens. Threads must match T in
# src/device.rs. Decode writes four bytes per group, prefill one bit.
_PREFILL = {1024: 256, 2048: 512, 4096: 1024, 8192: 1024}
_DECODE = _PREFILL
_ready = set()


def _checked(result):
    from cuda.bindings import driver as cu

    status, *values = result
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"GB10 CUDA driver failed with {status!r}")
    return values[0] if values else None


@cache
def _functions(context, device):
    from cuda.bindings import driver as cu

    if not context or device != torch.cuda.current_device():
        raise RuntimeError("Load the Rust selector on the current device")
    ptx = Path(__file__).with_name("device.ptx").read_bytes()
    module = _checked(cu.cuModuleLoadData(ptx + b"\0"))
    names = [
        method + str(w)
        for method, widths in (
            ("prefill", _PREFILL),
            ("decode", _DECODE),
            ("merged", _PREFILL),
        )
        for w in widths
    ]
    names.extend(
        (
            "score",
            "index4",
            "index8",
            "attend",
            "common_qsa",
            "delta_equal",
            "batch_delta4",
            "batch_delta8",
            "batch_delta16",
            "batch_delta16_l8",
            "batch_delta16_v8",
            "batch_delta_restore",
            "batch_delta16_e8",
            "batch_delta_restore_e8",
            "batch_delta_pack_e8",
            "batch_delta4_e8",
            "batch_delta_restore_e8_w4",
            "batch_delta_pack_e8_w4",
            "batch_delta16_l16",
            "defer4",
            "defer8",
            "defer_flex",
            "defer_leaves",
            "verify8",
            "verify_leaves",
            "verify16",
            "carry16",
            "save_bf12",
            "match_bf12",
            "read_bf12",
            "fix_bf12",
            "test_bf12",
            "attend_tail",
            "attend_short_tail",
            "attend_sparse_tail",
            "attend_prefetch",
            "attend_sparse",
            "attend_grouped",
            "attend_channels",
            "attend_bands",
            "attend_pairs",
            "attend_bands8",
            "attend_pairs8",
            "fused_delta_prepare",
            "fused_delta_inline",
            "fused_delta_panels",
            "delta_exp_bits",
            "prefill_rates",
            "prefill_rates_rows",
            "equations",
            "solve",
            "delta_scan",
            "delta_scan_heads",
            "delta_scan_rows",
            "delta_scan_start",
            "delta_scan_flat",
            "query_tiles",
            "query_pairs",
            "value_pairs",
            "query_striped",
            "query_gather2",
            "query_gather4",
            "query_transpose4",
            "value_tiles",
            "group_value",
            "group_long_first",
        )
    )
    return module, {
        k: _checked(cu.cuModuleGetFunction(module, k.encode("ascii"))) for k in names
    }


def _loaded(device):
    try:
        from cuda.bindings import driver as cu
    except ImportError:
        return None
    context = int(_checked(cu.cuCtxGetCurrent()))
    if not context and not torch.cuda.is_current_stream_capturing():
        # A non-allocating query can leave the caller without a context.
        torch.zeros(1, device=device)
        context = int(_checked(cu.cuCtxGetCurrent()))
    if not context:
        return None
    key = (context, device.index)
    if key not in _ready and torch.cuda.is_current_stream_capturing():
        return None
    functions = _functions(*key)[1]
    _ready.add(key)
    return functions


def _launch(function, blocks, threads, *tensors, rows=1, planes=1, control=None):
    from cuda.bindings import driver as cu

    values = [t.data_ptr() for t in tensors]
    if control is not None:
        values.append(control)
    args = (ctypes.c_uint64 * len(values))(*values)
    ptrs = (ctypes.c_void_p * len(args))(
        *(ctypes.addressof(args) + 8 * i for i in range(len(args)))
    )
    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    _checked(
        cu.cuLaunchKernel(
            function,
            blocks,
            rows,
            planes,
            threads,
            1,
            1,
            0,
            stream,
            ctypes.addressof(ptrs),
            0,
        )
    )


@triton.jit(do_not_specialize=["length", "stride", "start"])
def _spread(Bits, Y, length, stride, start, Q: tl.constexpr):
    t = tl.program_id(0)
    col = t % tl.cdiv(length, Q) * Q + tl.arange(0, Q)
    row = t // tl.cdiv(length, Q)
    w = tl.load(Bits + (start + row) * stride + col // 128, mask=col < length, other=0)
    # The last group can contain up to three keys, never future keys.
    use = (((w >> ((col // 4) % 32)) & 1) != 0) & (col <= start + row)
    tl.store(Y + row * length + col, use, mask=col < length)


@dataclass(frozen=True)
class Membership:
    bits: torch.Tensor

    def matches(self, n, device):
        return tensor(self.bits, device, torch.int32, (n, triton.cdiv(n, 128)))

    def expand(self, start, end, length):
        n = self.bits.size(0)
        if not (
            0 <= start < end <= n
            and 0 < length <= n
            and self.matches(n, self.bits.device)
        ):
            raise ValueError("Invalid prefix slice")
        out = self.bits.new_empty((1, 1, end - start, length), dtype=torch.bool)
        _spread[((end - start) * triton.cdiv(length, 512),)](
            self.bits, out, length, self.bits.size(1), start, 512, num_warps=4
        )
        return out


def prefix(dot, mask):
    """Return None for packed sequences, padding, hooks' nonstandard shapes or capture."""
    if dot.ndim != 4 or not supported(dot):
        return None
    n = dot.size(1)
    w = (n + 3) // 4
    if not (
        2048 < n <= 32768
        and tensor(dot, dot.device, torch.float32, (1, n, 4, w))
        and tensor(mask, dot.device, torch.int64, (1, n + 1))
        and not torch.cuda.is_current_stream_capturing()
        and not torch.are_deterministic_algorithms_enabled()
        and torch.equal(mask[0], torch.arange(n + 1, device=dot.device))
    ):
        return None
    fns = _loaded(dot.device)
    if fns is None:
        return None
    cap = triton.next_power_of_2(w)
    bits = dot.new_empty((n, triton.cdiv(w, 32)), dtype=torch.int32)
    _launch(fns[f"prefill{cap}"], n, _PREFILL[cap], dot, bits)
    return Membership(bits)


def decode(dot, positions):
    if dot.ndim != 3 or not supported(dot):
        return None
    d, _, w = dot.shape
    if not (
        (1 <= d <= 8 or d == 16)
        and w in _DECODE
        and tensor(dot, dot.device, torch.float32, (d, 4, w))
        and tensor(positions, dot.device, torch.int64, (d,))
    ):
        return None
    fns = _loaded(dot.device)
    if fns is None:
        return None
    out = dot.new_empty((d, w), dtype=torch.int32)
    _launch(fns[f"decode{w}"], d, _DECODE[w], dot, out, positions)
    return out.view(torch.bool)
