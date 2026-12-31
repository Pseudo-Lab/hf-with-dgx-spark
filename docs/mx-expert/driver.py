"""Narrow launchers for a private replay in a single CUDA stream.

Internal harness, not a general-purpose tensor API. All allocations and
layouts are constructed by replay.py. Fixed M and one CUDA context only.
"""

import ctypes
import hashlib
import subprocess
import tempfile
from pathlib import Path

import torch
from cuda.bindings import driver as cu

HERE = Path(__file__).resolve().parent
PTX = "2edfbacf8a02b72a92f5de3904b62bf661fa9f7633f7be35480e85ba18e070ea"
CUBIN = "d23b9aae3993b8ad5b4739152360130f58898b8868cabec8f5c41397ecbcf042"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def require(condition, text):
    if not condition:
        raise ValueError(text)


def checked(reply):
    if reply[0] != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(str(reply[0]))
    return reply[1] if len(reply) > 1 else None


def build(assembler):
    """Consume only the reviewed sm_121a image with the matching assembler."""
    source = HERE / "device.ptx"
    require(digest(source.read_bytes()) == PTX, "Changed PTX")
    with tempfile.TemporaryDirectory() as d:
        obj = Path(d) / "device.cubin"
        version = subprocess.check_output([assembler, "--version"], text=True)
        require("V13.3.33" in version, "Use ptxas 13.3.33")
        subprocess.run([assembler, "-arch=sm_121a", source, "-o", obj], check=True)
        image = obj.read_bytes()
    require(digest(image) == CUBIN, "Assembler mismatch")
    return image


class Device:
    def __init__(self, assembler):
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.stream = torch.cuda.current_stream()
        require(
            torch.cuda.get_device_capability() == (12, 1)
            and "GB10" in torch.cuda.get_device_name(),
            "Use the measured GB10",
        )
        self.module = checked(cu.cuModuleLoadData(build(assembler)))
        self.table = torch.nn.functional.silu(
            torch.arange(65536, device=self.device, dtype=torch.int32)
            .to(torch.int16)
            .view(torch.bfloat16)
        )
        self.functions = {}

    def close(self):
        self.stream.synchronize()
        checked(cu.cuModuleUnload(self.module))

    def launch(self, name, gx, gy, threads, *arrays):
        require(
            len(arrays) == 4
            and len({v.data_ptr() for v in arrays}) == 4
            and all(
                v.is_contiguous() and v.device == self.device and v.data_ptr() % 16 == 0
                for v in arrays
            ),
            "Unsafe buffers",
        )
        if name not in self.functions:
            self.functions[name] = checked(
                cu.cuModuleGetFunction(self.module, name.encode())
            )
        f = self.functions[name]
        args = (ctypes.c_uint64 * 4)(*(v.data_ptr() for v in arrays))
        ptrs = (ctypes.c_void_p * 4)(
            *(ctypes.addressof(args) + i * 8 for i in range(4))
        )
        stream = cu.CUstream(self.stream.cuda_stream)

        def run():
            # Hold tensors and pointer storage for the private graph lifetime.
            _ = (arrays, args)
            checked(
                cu.cuLaunchKernel(
                    f, gx, gy, 1, threads, 1, 1, 0, stream, ctypes.addressof(ptrs), 0
                )
            )

        return run

    def convert(self, part, x, y, scale, *, expand=False):
        m = x.shape[0]
        k = {"up": 2048, "down": 512, "gate": 512}[part]
        width = 1024 if part == "gate" else k
        require(
            m in (64, 128, 512, 1024)
            and x.shape == (m, width)
            and x.dtype == torch.bfloat16,
            "Bad input",
        )
        require(
            scale.shape == (m, k // 32) and scale.dtype == torch.uint8, "Bad scales"
        )
        if expand:
            require(y.shape == (m, k) and y.dtype == torch.bfloat16, "Bad BF16 output")
        else:
            require(
                y.shape == (m, k // 2) and y.dtype == torch.uint8, "Bad packed output"
            )
        require(
            self.table.shape == (65536,) and self.table.dtype == torch.bfloat16,
            "Bad SiLU table",
        )
        return self.launch(
            ("round_" if expand else "encode_") + part,
            m if k == 2048 else m // 4,
            1,
            128,
            x,
            y,
            scale,
            self.table,
        )

    def project(self, bits, a, b, s, out, *, h):
        m, half = a.shape
        k = half * 2
        name, n = {2048: ("up", 1024), 512: ("down", 2048)}[k]
        require(
            bits in (3, 4)
            and h in (1, 4)
            and m in (64, 128, 512, 1024)
            and m % (16 * h) == 0,
            "Bad plan",
        )
        require(
            a.dtype == b.dtype == s.dtype == torch.uint8
            and b.numel() * 8 == n * k * bits
            and s.shape == (m, k // 32),
            "Bad packed weights or scales",
        )
        require(
            out.shape == (m, n) and out.dtype in (torch.bfloat16, torch.float32),
            "Bad matrix output",
        )
        suffix = "fp" if out.dtype == torch.float32 else "bf"
        return self.launch(
            f"{name}{bits}_h{h}_{suffix}", n // 64, m // (16 * h), 64, a, b, s, out
        )


def pack_bytes(numpy):
    return (
        torch.from_numpy(numpy.copy()).view(torch.uint8).contiguous().flatten().cuda()
    )
