"""Lossless BF16 import on SM 12.1, including the exact ordering of escapes."""

from itertools import pairwise

import torch

from . import checks, front

# Hold the prefix sum and literal table for a bounded piece of the input.
# Each warp handles one block and needs an integer flag and a prefix.
PIECE = 1 << 28


def binding(device):
    if not checks.supported(device) or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("The CUDA Rust lossless encoder needs an eager GB10 load")
    from cuda.bindings import driver as cu

    status, ctx = cu.cuCtxGetCurrent()
    if status == cu.CUresult.CUDA_SUCCESS and (ctx is None or not int(ctx)):
        # A cold file-backed load can reach us before any CUDA tensor.
        # Let PyTorch establish its usual context on the checked device.
        # Never retain a raw context, switch devices or bypass capture guards.
        torch.empty(1, dtype=torch.uint8, device=device)
        status, ctx = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or ctx is None or not int(ctx):
        raise RuntimeError("No current CUDA context")
    return front._functions(int(ctx), device.index)[1]


def _validate(x, low, high, tags, prior, *, mapped=False):
    n = x.numel()
    blocks = n // 128
    if not (
        0 < n <= PIECE
        and n % 128 == 0
        and type(prior) is int
        and 0 <= prior <= 2**31 - 1 - blocks
        and low.device.type == "cuda"
        and low.device.index == torch.cuda.current_device()
        and (x.device.type == "cpu" if mapped else x.device == low.device)
        and not torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("Invalid lossless segment, side offset or device")
    intervals = []
    for t, dtype, length in (
        (x, torch.bfloat16, n),
        (low, torch.uint8, n),
        (high, torch.int32, n // 8),
        (tags, torch.int32, blocks),
    ):
        if not (
            t.layout == torch.strided
            and t.device == (x.device if t is x else low.device)
            and t.dtype == dtype
            and t.numel() == length
            and t.is_contiguous()
            and not t.is_neg()
            and t.data_ptr() % 4 == 0
        ):
            raise ValueError("Expected aligned, contiguous lossless buffers")
        intervals.append((t.data_ptr(), t.data_ptr() + t.nbytes))
    intervals.sort()
    if any(a[1] > b[0] for a, b in pairwise(intervals)):
        raise ValueError("Overlapping lossless buffers")
    return blocks


def write(x, low, high, tags, prior, functions):
    blocks = _validate(x, low, high, tags, prior)
    return _emit(x, low, high, tags, prior, functions, blocks)


def _emit(x, low, high, tags, prior, functions, blocks):
    grid = (blocks + 3) // 4
    flags = tags.new_empty(blocks)
    front._launch(
        functions["bf12_pack"], grid, 128, x, low, high, tags, flags, control=blocks
    )
    # A scan over flags, not atomics, preserves on-disk order even when
    # different blocks finish in different orders. There is one host read.
    prefix = flags.cumsum(0, dtype=torch.int32)
    count = int(prefix[-1].item())
    if not 0 <= count <= blocks:
        raise RuntimeError("Invalid lossless literal count")
    raw = low.new_empty((count, 128))
    if count:
        front._launch(
            functions["bf12_literals"],
            grid,
            128,
            x,
            prefix,
            tags,
            raw,
            control=(prior << 32) | blocks,
        )
    return raw
