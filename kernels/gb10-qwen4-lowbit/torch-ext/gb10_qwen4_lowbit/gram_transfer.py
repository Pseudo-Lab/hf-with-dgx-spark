"""Stream-ordered CPU reads for the opt-in Qwen4 file-backed n-gram table.

A CUDA host node must never call CUDA. It must also be independent of the GIL,
since a Python caller may hold it while waiting on completion. Keep the small
C11 function below independent of Python, CUDA and the checkpoint format.
"""

import ctypes
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import torch

_SOURCE = r"""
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
"""


class _Request(ctypes.Structure):
    _fields_ = (
        ("ids", ctypes.c_void_p),
        ("bases", ctypes.c_void_p),
        ("rows", ctypes.c_void_p),
        ("n", ctypes.c_size_t),
    )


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
        self.nodes = []

    def _reserve(self, n):
        length = (n * 264 + 255) & -256
        with self.lock:
            if self.used + length > self.storage.numel():
                raise RuntimeError(
                    "Mapped n-gram graph storage exhausted. Use a fresh worker"
                )
            base = self.storage.data_ptr() + self.used
            node = _Request(base, ctypes.addressof(self.bases), base + n * 8, n)
            self.nodes.append(node)
            self.used += length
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

    def capture(self, ids, out):
        # D2H -> CPU host node -> H2D on the capture stream. Both transfers
        # use anonymous pinned memory. No CUDA operation reads a file view.
        self._validate(ids, out, True)
        n = ids.numel()
        node = self._reserve(n)
        stream = torch.cuda.current_stream(ids.device).cuda_stream
        cu = self.cu
        _check(cu.cuMemcpyDtoHAsync_v2(node.ids, ids.data_ptr(), n * 8, stream))
        _check(cu.cuLaunchHostFunc(stream, self.lib.read_rows, ctypes.byref(node)))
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
