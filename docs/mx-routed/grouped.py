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
PTX = "175e384e42cc9b22f99bb870b12929e57e11c13bd396f562f2d6c913759dbd08"
CUBIN = "0a9ebb8ab30f843d1e5c2b5c8e51abe3e22ae1606e0379cb75ff93caa3f9bad5"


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
        self.identity = torch.arange(256, device=self.device, dtype=torch.int64)
        self.single = (self.identity << 32) | 256
        for name in [
            "compress_up",
            "compress_down",
            *[f"vector_{p}_{w}" for p in ("up", "down") for w in (1, 2, 4, 8)],
            "jobs16",
            "jobs64",
            *[
                f"{k}_{p}{t}"
                for k in ("pack", "gemm")
                for p in ("up", "down")
                for t in (16, 64)
            ],
            *[f"{k}_{p}" for k in ("expand", "round") for p in ("up", "down")],
        ]:
            self.functions[name] = checked(
                cu.cuModuleGetFunction(self.module, name.encode())
            )

    def close(self):
        self.stream.synchronize()
        checked(cu.cuModuleUnload(self.module))

    def launch(self, name, gx, gy, threads, *arrays):
        require(
            len({v.data_ptr() for v in arrays}) == len(arrays)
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
        args = (ctypes.c_uint64 * len(arrays))(*(v.data_ptr() for v in arrays))
        ptrs = (ctypes.c_void_p * len(arrays))(
            *(ctypes.addressof(args) + i * 8 for i in range(len(arrays)))
        )
        stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)

        def run():
            # Hold tensors and pointer storage for the private graph lifetime.
            _ = (arrays, args)
            checked(
                cu.cuLaunchKernel(
                    f, gx, gy, 1, threads, 1, 1, 0, stream, ctypes.addressof(ptrs), 0
                )
            )

        return run

    def apply(self, name, gx, gy, threads, *tensors):
        self.launch(name, gx, gy, threads, *tensors)()

    def expand(self, w, key, index=None):
        n, k = projection(key)
        ids = self.identity if index is None else index.reshape(-1).long()
        require(
            w.dtype == torch.uint8
            and w.numel() == 256 * n * k // 2
            and 1 <= len(ids) <= 256,
            "Bad weight expansion",
        )
        y = torch.empty((len(ids), n, k), dtype=torch.bfloat16, device=self.device)
        self.apply("expand_" + key, n * k // 4096, len(ids), 128, w, ids, y)
        return y

    def round(self, key, x):
        slots = len(x)
        _, k = projection(key)
        require(
            slots % 8 == 0
            and x.shape == (slots, 2048 if key == "up" else 1024)
            and x.dtype == torch.bfloat16,
            "Bad activation",
        )
        out = x.new_empty((slots, k))
        self.apply(
            "round_" + key,
            slots if k == 2048 else slots // 4,
            1,
            128,
            x,
            out,
            self.table,
        )
        return out

    def plan(self, ends, slots, tile):
        require(
            ends.shape == (256,) and ends.dtype == torch.int32 and tile in (16, 64),
            "Bad schedule",
        )
        jobs = torch.zeros(
            ((slots + tile - 1) // tile + 256,), dtype=torch.int64, device=self.device
        )
        self.apply(f"jobs{tile}", 1, 1, 256, ends, jobs)
        return jobs

    def pair(self, x, weights, order, jobs, tile):
        require(
            tile in (16, 64)
            and order.dtype == jobs.dtype == torch.int64
            and len(order) == x.shape[0] * 8,
            "Bad dispatch",
        )
        require(
            x.shape[1:] == (2048,)
            and 1 <= len(x) <= 32768
            and x.dtype == torch.bfloat16,
            "Bad token vectors",
        )
        total = len(jobs) * tile
        v = x
        for name, raw in zip(("up", "down"), weights, strict=True):
            n, k = projection(name)
            require(
                raw.dtype == torch.uint8 and raw.numel() == n * k * 128,
                "Malformed raw bank",
            )
            codes = raw.new_empty((total, k // 2))
            scales = raw.new_empty((total, k // 32))
            self.apply(
                f"pack_{name}{tile}",
                total if k == 2048 else total // 4,
                1,
                128,
                v,
                codes,
                scales,
                self.table,
                jobs,
                order,
            )
            v = x.new_empty((total if name == "up" else len(order), n))
            self.apply(
                f"gemm_{name}{tile}",
                n // 64,
                len(jobs),
                64,
                codes,
                raw,
                scales,
                v,
                jobs,
            )
        return v

    def vector(self, x, weights, ids, split):
        count = len(x)
        require(
            x.shape == (count, 2048)
            and 1 <= count <= 16
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and ids.shape == (count, 8)
            and ids.dtype == torch.int64
            and ids.is_contiguous(),
            "Bad decode",
        )
        v = x
        for key, raw, w in zip(("up", "down"), weights, split, strict=True):
            n, k = projection(key)
            require(
                w in (1, 2, 4, 8)
                and raw.numel() == n * k * 128
                and raw.dtype == torch.uint8,
                "Bad payload",
            )
            codes = raw.new_empty((len(v), k // 2))
            scales = raw.new_empty((len(v), k // 32))
            self.apply(
                "compress_" + key,
                len(v) if key == "up" else len(v) // 4,
                1,
                128,
                v,
                codes,
                scales,
                self.table,
            )
            v = x.new_empty((count * 8, n))
            self.apply(
                f"vector_{key}_{w}", n // 32, len(v), w * 32, codes, raw, scales, v, ids
            )
        return v

    def shadow(self, x, weights, order, ends=None, *, labels=None, dense=None):
        if ends is not None:

            def proj(key, w, values):
                full = (
                    self.expand(w, key)
                    if dense is None
                    else dense[0 if key == "up" else 1]
                )
                return torch.nn.functional.grouped_mm(
                    values, full.transpose(1, 2), offs=ends
                )
        else:

            def proj(key, w, values):
                full = self.expand(w, key, labels)
                return torch.bmm(values.unsqueeze(1), full.transpose(1, 2)).squeeze(1)

        z = proj("up", weights[0], self.round("up", x[order // 8]))
        return proj("down", weights[1], self.round("down", z))

    def sorted(self, x, weights, ids, *, reference=False, dense=None, tile=None):
        labels, order = ids.reshape(-1).sort()
        counts = torch.histc(labels.int(), bins=256, min=0, max=255)
        ends = torch.cumsum(counts, dim=0, dtype=torch.int32)
        if reference:
            return self.shadow(x, weights, order, ends, dense=dense), order
        tile = tile or 16
        jobs = self.plan(ends, len(order), tile)
        return self.pair(x, weights, order, jobs, tile), order

    def single_token(self, x, weights, ids, *, reference=False):
        labels = ids.reshape(-1).long()
        require(len(labels) == 8 * len(x) and 1 <= len(x) <= 16, "Wrong decode labels")
        order = self.identity[: len(labels)]
        if reference:
            return self.shadow(x, weights, order, labels=labels)
        jobs = self.single[: len(labels)] | labels
        return self.pair(x, weights, order, jobs, 16)


def projection(k):
    return {"up": (1024, 2048), "down": (2048, 512)}[k]


def bank(path, layer):
    import json

    doc = json.loads((path / f"layer-{layer:02}.json").read_text())
    require(doc["layer"] == layer and doc["bits"] == 4, "Wrong bank")
    raw = bytearray(384 * 1024**2)
    with (path / f"layer-{layer:02}.bin").open("rb") as f:
        require(
            f.readinto(raw) == len(raw)
            and not f.read(1)
            and digest(raw) == doc["sha256"],
            "Wrong bytes",
        )
    w = torch.frombuffer(raw, dtype=torch.uint8).cuda()
    return w[: 2**28], w[2**28 :]
