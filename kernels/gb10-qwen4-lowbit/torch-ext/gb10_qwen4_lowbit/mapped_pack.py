"""Pack exact Qwen4 experts from private file mappings on GB10.

A bounded queue prefaults the next matrices while the Rust encoder works
on one matrix. No mapped pointer is visible to the decoder. A mapping can
be dropped after both passes have completed on the current CUDA stream.
"""

import ctypes
import mmap
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version

import torch

from . import lossless, mapped_grams, pack_lossless
from .checks import PROJECTIONS
from .model import PackedExperts

DEPTH = 4
NAMES = ("gate_up_proj", "down_proj")


def _views(reader, prefix, layers):
    if version("safetensors") != "0.8.0":
        raise RuntimeError("Use the tested safetensors 0.8.0 mmap backend")
    views, files, shapes = deque(), [], []
    for i in range(layers):
        for name, shape in zip(NAMES, PROJECTIONS, strict=True):
            k = f"{prefix}{i}.mlp.experts.{name}"
            x = reader.tensor(k, shape, torch.bfloat16, backend="mmap")
            views.append(x)
            shapes.append(shape)
            files.append(mapped_grams._identity(reader.root / reader.files[k]))
    mapped_grams._check_views(views, files, shapes)
    return views


def _populate(x):
    # Linux arm64 MADV_POPULATE_READ, available since Linux 5.14. A
    # blocking read hint on the worker, never a write or page lock.
    page = os.sysconf("SC_PAGE_SIZE")
    p = x.data_ptr()
    head = p % page
    lib = ctypes.CDLL(None, use_errno=True)
    advise = lib.madvise
    advise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    advise.restype = ctypes.c_int
    if advise(p - head, x.nbytes + head, getattr(mmap, "MADV_POPULATE_READ", 22)) != 0:
        raise OSError(ctypes.get_errno(), "Failed to prefault an expert mapping")
    return x


def _touch(x):
    """Read one byte from every mapped CPU page, including unaligned tails.

    MADV_POPULATE_READ can report resident pages without paying the
    first access costs of the CUDA reader. Consume a small strided slice
    on the worker, without writing to the checkpoint or touching CUDA.
    The sampled data is discarded. It is not input to the encoder.
    """
    if (
        x.device.type != "cpu"
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not x.numel()
    ):
        raise ValueError("Expected a nonempty contiguous BF16 CPU mapping")
    raw = x.view(-1).view(torch.uint8)
    raw[:: mmap.PAGESIZE].clone()
    raw[-1:].clone()
    return x


def _prepare_pages(x):
    return _touch(_populate(x))


def _encode(w, device, functions):
    if tuple(w.shape) not in PROJECTIONS:
        raise ValueError("Expected a complete Qwen4 expert projection")
    table = lossless.Verbatim(w.shape, device)
    sections = []
    prior = offset = 0
    try:
        for x in w.view(-1).split(pack_lossless.PIECE):
            end = offset + x.numel()
            views = (
                x,
                table.low[offset:end],
                table.high[offset // 8 : end // 8],
                table.tags[offset // 128 : end // 128],
            )
            blocks = pack_lossless._validate(*views, prior, mapped=True)
            raw = pack_lossless._emit(*views, prior, functions, blocks)
            sections.append(raw)
            prior += len(raw)
            offset = end
        table.literals = (
            sections[0] if len(sections) == 1 else torch.cat(sections, dim=0)
        ).flatten()
    finally:
        # This includes any asynchronous literal-copy pass, even on error.
        torch.cuda.current_stream(device).synchronize()
    return table


def install(reader, prefix, layers, device, *, pages=None):
    if pages is not None and not (
        type(pages) is str and pages in ("read", "populate-read")
    ):
        raise ValueError("Unexpected expert page preparation")
    stage = {None: _populate, "read": _touch, "populate-read": _prepare_pages}[pages]
    if len(layers) != 40:
        raise ValueError("Expected 40 Qwen4 layers")
    mapped_grams._device(device)
    functions = pack_lossless.binding(device)
    inputs = _views(reader, prefix, len(layers))
    waiting = deque()
    with ThreadPoolExecutor(max_workers=DEPTH) as workers:
        for _ in range(DEPTH):
            waiting.append(workers.submit(stage, inputs.popleft()))
        for layer in layers:
            matrices = []
            for _ in NAMES:
                x = waiting.popleft().result()
                if inputs:
                    waiting.append(workers.submit(stage, inputs.popleft()))
                matrices.append(_encode(x, device, functions))
                del x
            layer.mlp.experts = PackedExperts(layer.mlp.experts, *matrices)
    if inputs or waiting:
        raise RuntimeError("Did not consume every expert matrix")
