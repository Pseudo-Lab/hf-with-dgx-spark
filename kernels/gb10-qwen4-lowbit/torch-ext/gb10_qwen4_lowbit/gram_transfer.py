"""Stream-ordered CPU reads for the opt-in Qwen4 file-backed n-gram table.

A CUDA host node must never call CUDA. It must also be independent of the GIL,
since a Python caller may hold it while waiting on completion. Keep the small
C11 function below independent of Python, CUDA and the checkpoint format.
"""

import ctypes
import os
import subprocess
from contextvars import ContextVar
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import torch

_LINKED = ContextVar("gb10_linked_gram_node", default=False)

_SOURCE = r"""
#define _GNU_SOURCE
#include <stdint.h>
#include <string.h>

struct request {
    const uint64_t *ids;
    const unsigned char *const *bases;
    unsigned char *rows;
    size_t n;
};

void read_rows(void *user) {
    const struct request *r = user;
    for (size_t i = 0; i < r->n; ++i) {
        /* Signed negative IDs are also out of range as uint64_t. */
        const uint64_t k = r->ids[i];
        unsigned char *dst = r->rows + 256 * i;
        if (k < 128 * 1250028)
            memcpy(dst, r->bases[k / 1250028] + 256 * (k % 1250028), 256);
        else
            memset(dst, 0, 256);
    }
}

// Fixed-size storage only. Cache page numbers, never weights or replies.
// All host callbacks still copy every original row. Even stale hints,
// partial submission and a missing syscall only change the cost of faults.
#include <stdatomic.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>

enum { RECENT = 1 << 17 };
static _Atomic uint64_t seen[RECENT];
static _Atomic uint64_t totals[5];

struct hinted {
    struct request rows;
    uint64_t page;
    uint64_t recent;
};

uint64_t gram_counter(unsigned i) {
    return i < 5 ? atomic_load_explicit(&totals[i], memory_order_relaxed) : 0;
}

static int cold(uintptr_t p, uint64_t page) {
    uint64_t key = p / page;
    size_t index = (key ^ (key >> 17)) & (RECENT - 1);
    return atomic_exchange_explicit(&seen[index], key, memory_order_relaxed) != key;
}

static void advise(const struct hinted *h) {
#if defined(SYS_process_madvise) && defined(SYS_pidfd_open) && defined(MADV_WILLNEED)
    const struct request *r = &h->rows;
    const uint64_t page = h->page;
    // One range per row at most, even when its two ends straddle pages.
    if (r->n > 256 || page < 4096 || page > 65536 || (page & (page-1))) return;
    struct iovec vec[256];
    size_t n = 0, pages = 0;
    for (size_t i = 0; i < r->n; ++i) {
        const uint64_t k = r->ids[i];
        if (k >= 128 * 1250028) continue;
        uintptr_t addr = (uintptr_t)(r->bases[k / 1250028] + 256 * (k % 1250028));
        uintptr_t a = addr & ~(page - 1);
        uintptr_t b = (addr + 255) & ~(page - 1);
        if (h->recent) {
            int missing = cold(a, page);
            if (a != b) missing |= cold(b, page);
            if (!missing) continue;
        }
        vec[n].iov_base = (void *)a;
        vec[n].iov_len = b - a + page;
        ++n;
        pages += (a == b ? 1 : 2);
    }
    atomic_fetch_add_explicit(&totals[0], 1, memory_order_relaxed);
    if (!n) return;
    atomic_fetch_add_explicit(&totals[1], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&totals[2], pages, memory_order_relaxed);
    // Only the caller's own process. Never retain or inherit a descriptor.
    int fd = (int)syscall(SYS_pidfd_open, getpid(), 0u);
    long result = -1;
    if (fd >= 0) {
        result = syscall(SYS_process_madvise, fd, vec, n, MADV_WILLNEED, 0u);
        close(fd);
    }
    if (result > 0)
        atomic_fetch_add_explicit(&totals[3], (uint64_t)result / page, memory_order_relaxed);
    if (result < 0 || (uint64_t)result != pages * page)
        atomic_fetch_add_explicit(&totals[4], 1, memory_order_relaxed);
#else
    (void)h;
#endif
}

void hint_rows(void *user) {
    struct hinted *h = user;
    // One host function may serve all 1024 tokens (16 indices each).
    // Bound each syscall to 256 ranges. Submit all hints before touching
    // the first byte. The original request is never adjusted or truncated.
    if (h->rows.n <= 16384) {
        struct hinted part = *h;
        for (size_t i = 0; i < h->rows.n; i += 256) {
            size_t left = h->rows.n - i;
            part.rows.ids = h->rows.ids + i;
            part.rows.n = left < 256 ? left : 256;
            advise(&part);
        }
    }
    read_rows(&h->rows);
}
"""


class _Request(ctypes.Structure):
    _fields_ = (
        ("ids", ctypes.c_void_p),
        ("bases", ctypes.c_void_p),
        ("rows", ctypes.c_void_p),
        ("n", ctypes.c_size_t),
    )


class _Hinted(ctypes.Structure):
    _fields_ = (
        ("rows", _Request),
        ("page", ctypes.c_uint64),
        ("recent", ctypes.c_uint64),
    )


_COUNTERS = ("lookups", "requests", "pages", "accepted", "partial_or_failed")


def counters(lib):
    """Read the per-worker hint counts after synchronizing its only stream."""
    return {k: int(lib.gram_counter(i)) for i, k in enumerate(_COUNTERS)}


def _native():
    # Only constant source and flags. No model data, shell, network, or
    # shared library cache. The loader keeps the unlinked file alive on Linux.
    try:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.so"
            subprocess.run(
                [
                    "cc",
                    "-std=c11",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    "-x",
                    "c",
                    "-",
                    "-o",
                    path,
                ],
                input=_SOURCE.encode("ascii"),
                check=True,
            )
            lib = ctypes.CDLL(str(path))
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError(
            "Use --mapped-grams with a working C11 cc and an executable temporary directory"
        ) from e
    lib.read_rows.argtypes = [ctypes.c_void_p]
    lib.read_rows.restype = None
    lib.hint_rows.argtypes = [ctypes.c_void_p]
    lib.hint_rows.restype = None
    lib.gram_counter.argtypes = [ctypes.c_uint]
    lib.gram_counter.restype = ctypes.c_uint64
    return lib


def _driver():
    cu = ctypes.CDLL("libcuda.so.1")
    cu.cuLaunchHostFunc.argtypes = [ctypes.c_void_p] * 3
    cu.cuLaunchHostFunc.restype = ctypes.c_int
    for func in (cu.cuMemcpyDtoHAsync_v2, cu.cuMemcpyHtoDAsync_v2):
        func.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        func.restype = ctypes.c_int
    return cu


def _check(status):
    if status != 0:
        raise RuntimeError(f"CUDA n-gram transfer failed with driver status {status}")


# Extra, per-prompt CPU transfer slots past the initial 16 MiB.
# The cap is for requested payload bytes, before allocator rounding.
_EXTRA_BYTES = 64 << 20


def _bytes(n):
    return (n * 264 + 255) & -256


class _Transfer:
    """One per worker. Only the CPU callback receives file addresses."""

    def __init__(self, parts):
        if len(parts) != 128 or any(
            x.shape != (1_250_028, 128)
            or x.dtype != torch.bfloat16
            or x.device.type != "cpu"
            or not x.is_contiguous()
            for x in parts
        ):
            raise ValueError("Expected 128 checked CPU views")
        self.parts = parts
        self.bases = (ctypes.c_void_p * 128)(*(x.data_ptr() for x in parts))
        self.lib = _native()
        self.cu = _driver()
        self.lock = Lock()
        # Host allocation is outside stream capture. Never alias or recycle
        # captured nodes, even after the Python graph object disappears.
        self.storage = torch.empty(
            16 << 20, dtype=torch.uint8, device="cpu", pin_memory=True
        )
        self.used = 0
        self._extra = []
        self._unused = {}
        self.nodes = []
        self.page = os.sysconf("SC_PAGE_SIZE")

    def prepare_prefill(self, tokens):
        """Reserve host rows outside capture, preserving all earlier addresses."""
        if type(tokens) is not int or not 13 <= tokens <= 2048:
            raise ValueError("Expected 13 to 2048 prompt tokens")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare n-gram buffers outside graph capture")
        n = tokens * 16
        length = _bytes(n)
        with self.lock:
            if self.used + length <= self.storage.numel() or n in self._unused:
                return
            if length + sum(t.numel() for t in self._extra) > _EXTRA_BYTES:
                raise RuntimeError(
                    "Mapped n-gram graph storage exhausted. Use a fresh worker"
                )
            # One additional span per capture. Hold it in this process
            # even after the Python graph and model have been discarded.
            buf = torch.empty(length, dtype=torch.uint8, device="cpu", pin_memory=True)
            self._extra.append(buf)
            self._unused[n] = buf

    def _reserve(self, n):
        length = _bytes(n)
        with self.lock:
            if self.used + length > self.storage.numel():
                extra = self._unused.pop(n, None)
                if extra is None:
                    raise RuntimeError(
                        "Mapped n-gram graph storage exhausted. Use a fresh worker"
                    )
                base = extra.data_ptr()
            else:
                base = self.storage.data_ptr() + self.used
                self.used += length
            node = _Request(base, ctypes.addressof(self.bases), base + n * 8, n)
            self.nodes.append(node)
        return node

    @staticmethod
    def _validate(ids, out, capture):
        if not (
            type(ids) is torch.Tensor
            and type(out) is torch.Tensor
            and ids.dtype == torch.int64
            and ids.device == (out.device if capture else torch.device("cpu"))
            and ids.layout == torch.strided
            and ids.is_contiguous()
            and not ids.is_neg()
            and 0 < ids.numel() < 2**24
            and ids.data_ptr() % 8 == 0
            and out.dtype == torch.bfloat16
            and out.numel() == ids.numel() * 128
            and out.layout == torch.strided
            and out.is_contiguous()
            and not out.is_neg()
            and out.is_cuda
            and out.device.index == torch.cuda.current_device()
            and torch.cuda.is_current_stream_capturing() is capture
        ):
            raise ValueError("Unexpected n-gram transfer buffers")

    def capture(self, ids, out, *, hints=None):
        # D2H -> CPU host node -> H2D on the capture stream. Both transfers
        # use anonymous pinned memory. No CUDA operation reads a file view.
        self._validate(ids, out, True)
        n = ids.numel()
        node = self._reserve(n)
        stream = torch.cuda.current_stream(ids.device).cuda_stream
        cu = self.cu
        _check(cu.cuMemcpyDtoHAsync_v2(node.ids, ids.data_ptr(), n * 8, stream))
        if hints is not None and (n <= 256 or (_LINKED.get() and n <= 16384)):
            request = _Hinted(node, self.page, int(hints == "recent"))
            self.nodes.append(request)
            func = self.lib.hint_rows
        else:
            request = node
            func = self.lib.read_rows
        _check(cu.cuLaunchHostFunc(stream, func, ctypes.byref(request)))
        _check(cu.cuMemcpyHtoDAsync_v2(out.data_ptr(), node.rows, n * 256, stream))

    def eager(self, ids, out):
        # Bound pinned scratch even on an exhaustive scan. Reading into an
        # integer view also preserves NaN payloads and both signs of zero.
        self._validate(ids, out, False)
        n = ids.numel()
        size = min(n, 1 << 18)
        rows = torch.empty(
            (size, 128), dtype=torch.int16, device="cpu", pin_memory=True
        )
        dst = out.view(torch.int16).view(n, 128)
        for i in range(0, n, size):
            count = min(n - i, size)
            request = _Request(
                ids.data_ptr() + 8 * i,
                ctypes.addressof(self.bases),
                rows.data_ptr(),
                count,
            )
            self.lib.read_rows(ctypes.byref(request))
            # Complete the copy before overwriting any scratch space.
            dst[i : i + count].copy_(rows[:count])
