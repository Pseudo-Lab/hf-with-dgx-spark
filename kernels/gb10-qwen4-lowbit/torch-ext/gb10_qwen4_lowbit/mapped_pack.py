"""Pack exact Qwen4 experts from private file mappings on GB10.

The CPU reads the mapping into bounded staging memory. No file pointer
reaches a CUDA kernel. Each packed segment is checked once at load time
against a bounded copy of the original. Inference performs no reference pass.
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


# Reuse at most 64 MiB of pinned host storage and 64 MiB of device input
# per matrix. A new CUDA load may never dereference the file-backed view.
STAGE_ELEMENTS = 1 << 25


def _compare(inputs, low, high, tags, raw, failure, prior, functions):
    """Compare all BF16 words, including signed zero, before returning a table."""
    blocks = pack_lossless._validate(inputs, low, high, tags, prior)
    if not (
        raw.device == failure.device == inputs.device
        and raw.dtype == torch.uint8
        and raw.shape == (len(raw), 128)
        and raw.is_contiguous()
        and raw.data_ptr() % 4 == 0
        and failure.dtype == torch.int32
        and failure.shape == (blocks,)
        and failure.is_contiguous()
        and 0 <= len(raw) <= blocks < 1 << 20
        and 0 <= prior < 1 << 24
    ):
        raise ValueError("Incorrect BF16 check buffers")
    pack_lossless.front._launch(
        functions["bf12_compare"],
        (blocks + 3) // 4,
        128,
        inputs,
        low,
        high,
        tags,
        raw if len(raw) else low,
        failure,
        control=blocks | (len(raw) << 20) | (prior << 40),
    )


def _encode(w, device, functions, *, pinned=False):
    if type(pinned) is not bool:
        raise ValueError("Expected a boolean pinned staging mode")
    if not (
        tuple(w.shape) in PROJECTIONS
        and w.device.type == "cpu"
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and not w.is_neg()
    ):
        raise ValueError("Expected a complete Qwen4 expert projection on CPU")
    table = lossless.Verbatim(w.shape, device)
    sections = []
    prior = offset = 0
    step = min(STAGE_ELEMENTS, pack_lossless.PIECE, w.numel())
    if pinned:
        if w.numel() % step:
            raise ValueError("Pinned input needs full segments")
        source = pack_lossless._PinnedInput(step, device)
        host = source.host
    else:
        host = torch.empty(step, device="cpu", dtype=w.dtype, pin_memory=True)
        staged = torch.empty(step, device=device, dtype=w.dtype)
    status = torch.full((w.numel() // 128,), -1, device=device, dtype=torch.int32)
    try:
        for src in w.view(-1).split(step):
            # The CPU reads each input byte. CUDA sees an independent
            # allocation even when page cache entries are being reclaimed.
            n = src.numel()
            cpu = host[:n]
            cpu.view(torch.int16).copy_(src.view(torch.int16))
            if pinned:
                x = source
            else:
                x = staged[:n]
                x.copy_(cpu, non_blocking=True)
            end = offset + n
            views = (
                x,
                table.low[offset:end],
                table.high[offset // 8 : end // 8],
                table.tags[offset // 128 : end // 128],
            )
            blocks = pack_lossless._validate(*views, prior)
            # _emit reads its scan count on this stream before returning,
            # so the next host write cannot race the asynchronous transfer.
            raw = pack_lossless._emit(*views, prior, functions, blocks)
            _compare(*views, raw, status[offset // 128 : end // 128], prior, functions)
            if pinned:
                # The scan alone does not fence the subsequent literal scatter
                # or the comparison. Do not recycle the CPU bytes until both finish.
                torch.cuda.current_stream(device).synchronize()
            sections.append(raw)
            prior += len(raw)
            offset = end
        if status.any().item():
            raise RuntimeError("Expert packed bytes differ from the staged BF16 input")
        table.literals = (
            sections[0] if len(sections) == 1 else torch.cat(sections, dim=0)
        ).flatten()
    finally:
        torch.cuda.current_stream(device).synchronize()
    return table


def install(reader, prefix, layers, device, *, pages=None, pinned=False):
    if type(pinned) is not bool:
        raise ValueError("Use a boolean pinned flag")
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
                matrices.append(
                    _encode(x, device, functions, pinned=True)
                    if pinned
                    else _encode(x, device, functions)
                )
                del x
            layer.mlp.experts = PackedExperts(layer.mlp.experts, *matrices)
    if inputs or waiting:
        raise RuntimeError("Did not consume every expert matrix")
