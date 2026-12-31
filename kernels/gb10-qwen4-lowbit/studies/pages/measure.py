"""GB10 synthetic file diagnostic. No model files, raw data dumps, or system changes."""

import argparse
import ctypes
import hashlib
import json
import mmap
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from cuda.bindings import driver as cu

PTX = "192efc3bcf64a6fd906ccc0c41ad58ef1e46e9c1ff9e98e692a4f5e39585f55b"
CHUNK = 64 << 20
PAGE = 4096
SEGMENT = 256
ORDER = "SPTF"


def require(ok, what):
    if not ok:
        raise ValueError(what)


def tag(start, n):
    x = np.arange(start, start + n, dtype="<u4")
    x ^= 0xA5A5A5A5
    x *= 0x9E3779B1
    x ^= x >> 16
    x *= 0x7FEB352D
    x ^= x >> 16
    return x


def populate(file, n):
    digest = hashlib.sha256()
    for i in range(0, n, CHUNK):
        data = tag(i // 4, CHUNK // 4)
        digest.update(data)
        require(file.write(data) == CHUNK, "Short synthetic write")
    file.flush()
    os.fdatasync(file.fileno())
    # Limit the hint to our anonymous scratch file. Never flush system caches.
    os.posix_fadvise(file.fileno(), 0, n, os.POSIX_FADV_DONTNEED)
    verify = hashlib.sha256()
    file.seek(0)
    for _ in range(n // CHUNK):
        verify.update(file.read(CHUNK))
    require(verify.digest() == digest.digest(), "Bad CPU preparation")
    return digest.hexdigest()


def unwrap(call):
    status, *out = call
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA diagnostic failed with {status!r}")
    return out[0] if out else None


def checked_device():
    require(
        platform.system() == "Linux"
        and platform.machine() == "aarch64"
        and mmap.PAGESIZE == PAGE
        and torch.cuda.get_device_name(0) == "NVIDIA GB10"
        and torch.cuda.get_device_capability(0) == (12, 1)
        and torch.cuda.current_device() == 0,
        "Requires Linux GB10, CUDA device zero, 4 KiB pages",
    )
    torch.empty(1, device="cuda")
    device = unwrap(cu.cuDeviceGet(0))
    for name in (
        "UNIFIED_ADDRESSING",
        "CONCURRENT_MANAGED_ACCESS",
        "PAGEABLE_MEMORY_ACCESS",
        "PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES",
        "INTEGRATED",
    ):
        key = getattr(cu.CUdevice_attribute, "CU_DEVICE_ATTRIBUTE_" + name)
        require(unwrap(cu.cuDeviceGetAttribute(key, device)) == 1, "Missing " + name)


def room():
    free = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    require(free >= 20 << 20, "Need 20 GiB of available memory")


def schedule(i):
    s = ORDER[i % 4 :] + ORDER[: i % 4]
    return s if (i // 4) % 2 == 0 else s[::-1]


def result(counts):
    raw = counts.cpu().numpy()
    pos = np.flatnonzero(raw)
    bad = (raw[pos] & 255).astype(np.int64)
    match = (raw[pos] >> 8).astype(np.int64)
    require(
        np.all((bad > 0) & (bad <= 64) & (match >= 0) & (match <= bad)),
        "Invalid counters",
    )
    # Truncate detail. Report only the synthetic offset and two word counts.
    return {
        "words": int(bad.sum()),
        "prior": int(match.sum()),
        "pieces": len(pos),
        "pages": len(np.unique(pos // 16)),
        "complete": int((bad == 64).sum()),
        "locations": [
            [int(p) * SEGMENT, int(n), int(k)]
            for p, n, k in zip(pos[:32], bad[:32], match[:32], strict=True)
        ],
    }


class Probe:
    def __init__(self, size):
        ptx = Path("pages.ptx").read_bytes()
        require(hashlib.sha256(ptx).hexdigest() == PTX, "Different diagnostic PTX")
        self.module = unwrap(cu.cuModuleLoadData(ptx + b"\0"))
        self.fn = unwrap(cu.cuModuleGetFunction(self.module, b"check_pages"))
        self.stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        self.staging = torch.empty(
            CHUNK, device="cpu", pin_memory=True, dtype=torch.uint8
        )
        self.scratch = torch.empty(CHUNK, device="cuda", dtype=torch.uint8)
        self.counts = torch.empty(size // SEGMENT, device="cuda", dtype=torch.int32)
        self.size = size

    def launch(self, ptr, start, n):
        require(
            ptr % 16 == 0
            and start % CHUNK == 0
            and n % CHUNK == 0
            and 0 <= start < start + n <= self.size,
            "Bad test layout",
        )
        args = (ctypes.c_uint64 * 3)(
            ptr, self.counts.data_ptr() + start // SEGMENT * 4, start // 4
        )
        slots = (ctypes.c_void_p * 3)(
            *(ctypes.addressof(args) + 8 * i for i in range(3))
        )
        unwrap(
            cu.cuLaunchKernel(
                self.fn,
                n // PAGE,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                ctypes.addressof(slots),
                0,
            )
        )

    def run(self, ptr, arm, inject=False):
        self.counts.zero_()
        if arm == "S":
            for start in range(0, self.size, CHUNK):
                host = self.staging.data_ptr()
                ctypes.memmove(host, ptr + start, CHUNK)
                if inject and not start:
                    # Corrupt scratch only. No write to the mapping or file.
                    ctypes.c_uint32.from_address(host).value ^= 1
                    ctypes.memmove(
                        host + 3 * PAGE + 5 * SEGMENT, host + 5 * SEGMENT, SEGMENT
                    )
                self.scratch.copy_(self.staging)
                self.launch(self.scratch.data_ptr(), start, CHUNK)
        else:
            require(arm in ("P", "T", "F") and not inject, "Invalid direct probe")
            self.launch(ptr, 0, self.size)
        torch.cuda.synchronize()
        data = result(self.counts)
        if inject:
            require(
                data["words"] == 65
                and data["prior"] == 64
                and data["locations"] == [[0, 1, 0], [3 * PAGE + 5 * SEGMENT, 64, 64]],
                "Missed injected changes",
            )
        elif arm == "S":
            require(data["words"] == 0, "Staged data changed")
        return data


def trial(file, probe, arm, signature, *, inject=False):
    room()
    info = os.fstat(file.fileno())
    require(info.st_nlink == 0 and info.st_size == probe.size, "Private test file only")
    with mmap.mmap(file.fileno(), probe.size, access=mmap.ACCESS_COPY) as buf:
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        if arm in ("P", "T"):
            buf.madvise(getattr(mmap, "MADV_POPULATE_READ", 22))
        if arm == "T":
            touches = buf[::PAGE] + buf[-1:]
            require(len(touches) == probe.size // PAGE + 1, "Incomplete page touches")
        try:
            first = probe.run(ptr, arm, inject=inject)
            repeat = probe.run(ptr, arm)
        finally:
            torch.cuda.synchronize()
        require(hashlib.sha256(buf).hexdigest() == signature, "CPU file changed")
    return {"arm": arm, "first": first, "repeat": repeat}


@torch.inference_mode()
def main(a):
    room()
    checked_device()
    require(0 < a.rounds <= 32, "Use between 1 and 32 rounds")
    size = a.mib << 20
    require(shutil.disk_usage(".").free > size + (8 << 30), "Leave 8 GiB free")
    fs = subprocess.check_output(
        ["findmnt", "-n", "-o", "FSTYPE", "-T", "."], text=True
    ).strip()
    require(fs == "ext4", "This study uses an ext4 scratch directory")
    probe = Probe(size)
    with (
        tempfile.TemporaryFile(dir=".", buffering=0) as file,
        Path("pages.jsonl").open("x") as log,
    ):
        signature = populate(file, size)
        header = {
            "mib": a.mib,
            "rounds": a.rounds,
            "direct": a.probe_private,
            "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(0),
            "kernel": platform.release(),
            "page": mmap.PAGESIZE,
            "driver_api": unwrap(cu.cuDriverGetVersion()),
            "cuda": torch.version.cuda,
            "fs": fs,
            "ptx": PTX,
            "file_sha256": signature,
            "sources": {
                name: hashlib.sha256(
                    Path(__file__).with_name(name).read_bytes()
                ).hexdigest()
                for name in ("build.sh", "measure.py", "device.rs")
            },
            "injected": trial(file, probe, "S", signature, inject=True),
        }
        print(json.dumps(header, sort_keys=True), file=log, flush=True)
        for i in range(a.rounds):
            for arm in schedule(i) if a.probe_private else "S":
                r = trial(file, probe, arm, signature)
                print(
                    json.dumps({"round": i, **r}, sort_keys=True), file=log, flush=True
                )
                print(i, arm, r["first"]["words"], r["repeat"]["words"], flush=True)
    unwrap(cu.cuModuleUnload(probe.module))
    print("complete", a.mib, a.rounds, a.probe_private)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mib", type=int, choices=(64, 256, 1024, 2048, 4096), default=256)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument(
        "--probe-private",
        action="store_true",
        help="Also exercise direct file reads on synthetic bytes only",
    )
    main(p.parse_args())
