"""GB10 only. Stage original n-gram rows on the CPU for CUDA graphs.

A mapping outlives Python model objects and CUDA graphs that captured its
host callbacks. Keep one immutable local checkpoint per worker process, with no
in-process eviction. Never register or pin the 41 GB table. Do not modify
or truncate checkpoint files while a worker is running.
"""

import atexit
import ctypes
import mmap
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import version
from pathlib import Path
from threading import Lock

import torch

from . import pack_lossless
from .gram_transfer import _Transfer

PARTS = 128
HEIGHT = 1_250_028
TOTAL = HEIGHT * PARTS
_BYTES = HEIGHT * 128 * 2
_LOCK = Lock()
_LIVE = None
_HINTS = ContextVar("gb10_gram_hints", default=None)
_GRAPH = ContextVar("gb10_graph_gram_hints", default=None)


@contextmanager
def graph_gram_reads(mode="recent"):
    """Choose read-ahead only while recording host-staged CUDA graph nodes.

    'recent' tries to avoid duplicate hint requests. 'always' always requests
    the pages. Both modes finish by reading the original bytes on the host.
    Leaving this scope affects future capture only, never an existing graph.
    """
    if mode not in ("recent", "always", None):
        raise ValueError("Use recent or always for graph read-ahead")
    token = _GRAPH.set(mode)
    try:
        yield
    finally:
        _GRAPH.reset(token)


@contextmanager
def prefetch_grams(enabled=True):
    """Request batched read-ahead on large, eager mapped BF16 n-gram lookups.

    Counts page requests accepted by the OS, not disk reads. On systems
    without process_madvise the ordinary page touches still run.
    """
    if type(enabled) is not bool:
        raise TypeError("Pass a boolean to prefetch_grams")
    stats = Counter()
    token = _HINTS.set(stats if enabled else None)
    try:
        yield stats
    finally:
        _HINTS.reset(token)


@contextmanager
def _reader(enabled):
    # Only this process, only the duration of one lookup. Linux 6.13+
    # can advise a vector of our own mapped ranges without extra privileges.
    if not enabled or ctypes.sizeof(ctypes.c_void_p) != 8:
        yield None
        return
    try:
        fn = ctypes.CDLL(None).process_madvise
        fn.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_uint,
        ]
        fn.restype = ctypes.c_ssize_t
        pidfd = os.pidfd_open(os.getpid())
    except (AttributeError, OSError):
        yield None
        return
    try:
        yield fn, pidfd
    finally:
        os.close(pidfd)


def _advise(reader, part, offsets, page):
    if reader is None:
        return 0
    fn, pidfd = reader
    # offsets is a sorted CPU int64 vector for this verified file view.
    # The first selected byte may lie inside an already mapped page.
    # On AArch64 each iovec is two 64-bit words (base, byte count).
    addresses = (offsets + part.data_ptr()).bitwise_and_(-page)
    iov = torch.stack((addresses, torch.full_like(addresses, page)), dim=1)
    accepted = 0
    for v in iov.split(256):
        done = fn(pidfd, v.data_ptr(), len(v), mmap.MADV_WILLNEED, 0)
        if done <= 0:
            break
        accepted += done // page
        if done != len(v) * page:
            break
    return accepted


def _device(device):
    from cuda.bindings import driver as cu

    pack_lossless.binding(device)
    status, ctx = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or not ctx or not int(ctx):
        raise RuntimeError("Could not get the GB10 worker context")
    return int(ctx)


def _identity(path):
    s = path.stat()
    return os.major(s.st_dev), os.minor(s.st_dev), s.st_ino, s.st_size, s.st_mtime_ns


def _check_mappings(tensors, files):
    if len(tensors) != PARTS or len(files) != PARTS:
        raise ValueError("Expected 128 n-gram views")
    _check_views(tensors, files, [(HEIGHT, 128)] * PARTS)


def _check_views(tensors, files, shapes):
    # Confirm that safetensors supplied file views, not anonymous copies.
    spans = []
    for line in Path("/proc/self/maps").read_text().splitlines():
        region, mode, offset, device, ino, *_ = line.split(maxsplit=5)
        if mode != "rw-p" or int(ino) == 0:
            continue
        a, b = (int(x, 16) for x in region.split("-"))
        major, minor = (int(x, 16) for x in device.split(":"))
        spans.append((a, b, int(offset, 16), (major, minor, int(ino))))
    for x, file, shape in zip(tensors, files, shapes, strict=True):
        if not (
            x.device.type == "cpu"
            and x.dtype is torch.bfloat16
            and x.shape == shape
            and x.layout == torch.strided
            and x.is_contiguous()
            and not x.is_neg()
            and x.data_ptr() % 8 == 0
        ):
            raise ValueError("Invalid mapped BF16 view")
        ptr = x.data_ptr()
        if not any(
            key == file[:3]
            and a <= ptr
            and ptr + x.nbytes <= b
            and offset + ptr - a + x.nbytes <= file[3]
            for a, b, offset, key in spans
        ):
            raise RuntimeError("Expected a private mapping of the checkpoint")


def _read(root, names, paths, files):
    from safetensors import safe_open

    parts = [None] * PARTS
    for path in dict.fromkeys(paths):
        with safe_open(root / path, framework="pt", device="cpu", backend="mmap") as f:
            for i, src in enumerate(paths):
                if src != path:
                    continue
                view = f.get_slice(names[i])
                if (
                    tuple(view.get_shape()) != (HEIGHT, 128)
                    or view.get_dtype() != "BF16"
                ):
                    raise ValueError("Unexpected n-gram checkpoint signature")
                parts[i] = f.get_tensor(names[i])
    _check_mappings(parts, files)
    return tuple(parts)


def _advice(parts):
    # Each private mapping is dedicated to this worker. Avoid reading
    # neighbors speculatively on random page faults. No pages are pinned.
    page = os.sysconf("SC_PAGE_SIZE")
    advise = ctypes.CDLL(None, use_errno=True).madvise
    advise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    advise.restype = ctypes.c_int
    for part in parts:
        p = part.data_ptr()
        head = p % page
        if advise(p - head, part.nbytes + head, mmap.MADV_RANDOM) != 0:
            raise OSError(
                ctypes.get_errno(), "Could not set random access on the n-gram mapping"
            )
    return page


def _offsets(rows, head, page):
    # View offsets can be 8-byte aligned without being page aligned.
    # Include both ends of straddling rows, then touch one byte per page.
    first = torch.unique_consecutive(rows) * 256 + head
    ends = torch.stack((first, first + 255), 1).flatten()
    pages = torch.unique_consecutive(ends // page)
    return (pages * page - head).clamp_min_(0)


def _prefault(ids, parts, page):
    # Resolve pages in parallel before the host gathers individual rows.
    rows = ids.reshape(-1).cpu().sort().values
    cuts = torch.arange(PARTS + 1, dtype=torch.long, device="cpu") * HEIGHT
    bound = torch.searchsorted(rows, cuts).tolist()

    def touch(i):
        part = parts[i]
        local = rows[bound[i] : bound[i + 1]] - i * HEIGHT
        ix = _offsets(local, part.data_ptr() % page, page)
        count = _advise(reader, part, ix, page)
        # Advice is asynchronous and may fail or be partial. Always
        # resolve every page on the host before gathering rows.
        part.view(torch.uint8).view(-1).index_select(0, ix)
        return ix.numel(), count

    tasks = [i for i in range(PARTS) if bound[i] < bound[i + 1]]
    if tasks:
        stats = _HINTS.get()
        with (
            _reader(stats is not None) as reader,
            ThreadPoolExecutor(max_workers=min(12, len(tasks))) as pool,
        ):
            for n, advised in pool.map(touch, tasks):
                if stats is not None:
                    stats["pages"] += n
                    stats["advised"] += advised
        if stats is not None:
            stats["lookups"] += 1


def _prepare_prefill(table, tokens):
    if type(table) is not _Rows:
        return
    with _LOCK:
        if (
            _LIVE is None
            or _LIVE[0][0] != os.getpid()
            or _LIVE[1] is not table._fetch
            or _LIVE[0][1] != table._device
            or _LIVE[0][2] != _device(table._device)
        ):
            raise RuntimeError("Expected the active host table in its original worker")
        _LIVE[2].prepare_prefill(tokens)


def graph_counters():
    """Process cumulative hints. A stream sync is required before sampling."""
    from .gram_transfer import counters

    if _LIVE is None or _LIVE[0][0] != os.getpid():
        raise RuntimeError("Expected attached host rows in the current process")
    return counters(_LIVE[2].lib)


def _release(device, owner):
    # Keep references until outstanding kernels (including graph replays)
    # have completed at process exit, even if module globals are cleared.
    torch.cuda.synchronize(device)


def _test(lookup, parts, device):
    # Resolve both ends of each view on the CPU before testing the GPU.
    expected = torch.stack([x[i] for x in parts for i in (0, -1)]).view(torch.int16)
    bounds = [r for i in range(PARTS) for r in (i * HEIGHT, (i + 1) * HEIGHT - 1)]
    ids = torch.tensor(bounds + [-1, TOTAL, 1 << 32], device=device, dtype=torch.int64)
    actual = lookup(ids).view(torch.int16).cpu()
    if not torch.equal(expected, actual[:-3]) or actual[-3:].any().item():
        raise RuntimeError("Mapped n-gram qualification failed")


def attach(reader, prefix, device):
    """Attach only the fixed model's verified n-gram table. No raw pointer API."""
    global _LIVE

    if version("safetensors") != "0.8.0":
        raise RuntimeError("Use the tested safetensors 0.8.0 mmap backend")
    context = _device(device)
    names = tuple(f"{prefix}.shard_{i}.weight" for i in range(PARTS))
    paths = tuple(reader.files[k] for k in names)
    if any(Path(p).name != p or not p.endswith(".safetensors") for p in paths):
        raise ValueError("Expected local n-gram shard basenames")
    files = tuple(_identity(reader.root / p) for p in paths)
    key = (os.getpid(), device, context, files)
    with _LOCK:
        if _LIVE is None:
            parts = _read(reader.root, names, paths, files)
            page = _advice(parts)
            transfer = _Transfer(parts)

            def lookup(ids):
                if not (
                    type(ids) is torch.Tensor
                    and key[0] == os.getpid()
                    and ids.dtype is torch.int64
                    and ids.layout == torch.strided
                    and ids.numel() < 2**24
                    and ids.is_cuda
                    and ids.device == device
                    and ids.device.index == torch.cuda.current_device()
                    and not ids.is_neg()
                    and (not ids.numel() or ids.data_ptr() % 8 == 0)
                ):
                    raise ValueError(
                        "Expected CUDA int64 n-gram indices in the owning process"
                    )
                out = torch.empty(
                    (*ids.shape, 128), device=device, dtype=torch.bfloat16
                )
                n = ids.numel()
                if n:
                    flat = ids.contiguous().view(-1)
                    if torch.cuda.is_current_stream_capturing():
                        transfer.capture(flat, out, hints=_GRAPH.get())
                    else:
                        host = flat.cpu()
                        if 512 <= n <= 16 * 32768:
                            _prefault(host, parts, page)
                        transfer.eager(host, out)
                return out

            try:
                _test(lookup, parts, device)
            finally:
                torch.cuda.current_stream(device).synchronize()
            _LIVE = (key, lookup, transfer)
            atexit.register(_release, device, transfer)
        elif _LIVE[0] != key:
            raise RuntimeError("Use a fresh worker for another checkpoint or context")
        fetch = _LIVE[1]
    for k in names:
        reader.remaining.remove(k)
    return _Rows(fetch, device)


class _Rows(torch.nn.Module):
    num_embeddings = TOTAL
    embedding_dim = 128

    def __init__(self, fetch, device):
        super().__init__()
        self._fetch = fetch
        self._device = device

    @property
    def weight(self):
        # Qwen4 queries only .device. Never expose the address table here.
        return torch.empty(0, device=self._device, dtype=torch.bfloat16)

    def forward(self, ids):
        if self.training:
            raise ValueError("Mapped n-grams support inference only")
        return self._fetch(ids)
