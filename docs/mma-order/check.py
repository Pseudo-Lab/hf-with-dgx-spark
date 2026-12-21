"""Compare two K=8 operations and K=16 on SM 12.1. Use --collect for a GPU run."""

import argparse
import ctypes
import hashlib
import json
import re
import struct
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "device.ptx"
RECORD = HERE.parents[1] / "reports/qwen4-gb10/gb10-01/mma-order.json"
BUNDLED = ("driver", "13.0.88", "13.3.33")
PATHS = ("two8", "one16", "swap16")
SHAPES = ("1688", "16816")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(d):
    return sha(
        json.dumps(
            {k: v for k, v in d.items() if k != "verified"},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    )


def word(f):
    return struct.unpack("<I", struct.pack("<f", f))[0]


def hex32(x):
    return f"{x & 0xFFFFFFFF:08x}"


def controls():
    """Dense integer control and basis vectors on both sides of the split."""
    for t in range(3):
        a = [
            [(i * 5 + k * 7 + i * k + 1) % 19 - 9 for k in range(16)] for i in range(16)
        ]
        b = [
            [(j * 2 + k * 3 + j * k + 4) % 17 - 8 for k in range(16)] for j in range(8)
        ]
        if t == 1:
            a = [[int(i == k) for k in range(16)] for i in range(16)]
        if t == 2:
            b = [[int(j * 2 + (j % 2) == k) for k in range(16)] for j in range(8)]
        # All scalar products, partial sums and accumulators are exact integers.
        c = [4096 + 16 * i + j for i in range(16) for j in range(8)]
        ref = [
            word(c[i * 8 + j] + sum(a[i][k] * b[j][k] for k in range(16)))
            for i in range(16)
            for j in range(8)
        ]
        yield [x for row in a for x in row], [x for row in b for x in row], c, ref


def cases():
    """For each output, the exact real result equals the incoming accumulator."""
    for p in range(18, 34):
        for s in (1, -1):
            for offset in (0, 1, 7):
                a = [0] * 16
                a[offset] = s
                a[15 - offset] = -s
                c = 2.0**-p
                yield p, s, offset, a * 16, [1] * 128, [c] * 128


def inputs():
    x = list(controls())
    y = list(cases())
    rows = ([*v[:3]] for v in x)
    all_rows = list(rows) + [list(v[3:]) for v in y]
    a, b, c = ([v for row in all_rows for v in row[col]] for col in (0, 1, 2))
    return a, b, c


def metadata():
    files = (
        "device.rs",
        "device.ptx",
        "Cargo.toml",
        "Cargo.lock",
        "build.sh",
        "check.py",
    )
    a, b, c = inputs()
    check(all(word(x) & 65535 == 0 for x in a + b), "Lossy BF16 inputs")
    payload = b"".join(struct.pack("<H", word(x) >> 16) for x in a + b) + b"".join(
        struct.pack("<f", v) for v in c
    )
    return {
        "sources": {f: sha((HERE / f).read_bytes()) for f in files},
        "inputs": sha(payload),
    }


def gpu_run(torch, cu, code):
    def get(result):
        status, handle = result
        check(status == cu.CUresult.CUDA_SUCCESS, f"Cannot load kernel {status}")
        return handle

    a, b, c = inputs()
    count = len(c) // 128
    t = [
        torch.tensor(v, dtype=dtype, device="cuda")
        for v, dtype in ((a, torch.bfloat16), (b, torch.bfloat16), (c, torch.float32))
    ]
    output = [
        torch.full((count, 128), float("nan"), device="cuda", dtype=torch.float32)
        for _ in PATHS
    ]
    args = (ctypes.c_uint64 * 6)(*(x.data_ptr() for x in t + output))
    ptrs = (ctypes.c_void_p * 6)(*(ctypes.addressof(args) + i * 8 for i in range(6)))
    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    mod = get(cu.cuModuleLoadData(code))
    try:
        fn = get(cu.cuModuleGetFunction(mod, b"compare"))
        (status,) = cu.cuLaunchKernel(
            fn, count, 1, 1, 32, 1, 1, 0, stream, ctypes.addressof(ptrs), 0
        )
        check(status == cu.CUresult.CUDA_SUCCESS, f"Launch failed {status}")
        records = {}
        nc = len(list(controls()))
        for name, x in zip(PATHS, output, strict=True):
            raw = x.view(torch.int32).tolist()
            check(all(len(set(v)) == 1 for v in raw[nc:]), "Repeated outputs disagree")
            check(bool(x.isfinite().all()), "Non-finite output")
            records[name] = {
                "control": [[hex32(v) for v in row] for row in raw[:nc]],
                "result": [hex32(row[0]) for row in raw[nc:]],
            }
        return records
    finally:
        (status,) = cu.cuModuleUnload(mod)
        check(status == cu.CUresult.CUDA_SUCCESS, "Unload failed")


def collect(paths):
    import torch
    from cuda.bindings import driver as cu

    torch.zeros(1, device="cuda")
    sm = torch.cuda.get_device_capability()
    check(sm == (12, 1), "Use an SM 12.1 GPU")
    status, version = cu.cuDriverGetVersion()
    check(status == cu.CUresult.CUDA_SUCCESS, "Unknown driver")
    ptx = SOURCE.read_bytes()
    runs = [
        {
            "build": "driver",
            "sha256": sha(ptx),
            "instructions": None,
            "output": gpu_run(torch, cu, ptx + b"\0"),
        }
    ]
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp) / "check.cubin"
        for path in paths:
            out = subprocess.check_output([path, "--version"], text=True)
            tool = re.search(r"V(\d+\.\d+\.\d+)", out).group(1)
            subprocess.run([path, "-arch=sm_121", SOURCE, "-o", binary], check=True)
            asm = subprocess.check_output(
                ["cuobjdump", "--dump-sass", binary], text=True
            )
            stats = [asm.count("HMMA." + s + ".F32.BF16 ") for s in SHAPES]
            code = binary.read_bytes()
            runs.append(
                {
                    "build": tool,
                    "sha256": sha(code),
                    "instructions": stats,
                    "output": gpu_run(torch, cu, code),
                }
            )
    data = metadata() | {
        "gpu": torch.cuda.get_device_name(),
        "sm": list(sm),
        "driver_api": version,
        "runs": runs,
    }
    data["verified"] = digest(data)
    return data


def validate(d, *, recorded=False):
    check(
        set(d) == {"verified", "sources", "inputs", "gpu", "sm", "driver_api", "runs"}
        and digest(d) == d["verified"],
        "Changed proof",
    )
    check(all(d[k] == v for k, v in metadata().items()), "Changed sources or inputs")
    check(
        d["sm"] == [12, 1]
        and d["gpu"] == "NVIDIA GB10"
        and type(d["driver_api"]) is int
        and d["driver_api"] >= 13000,
        "Wrong device or driver",
    )
    builds = [r["build"] for r in d["runs"]]
    check(
        len(builds) > 1 and builds[0] == "driver" and len(set(builds)) == len(builds),
        "Duplicate or missing builds",
    )
    if recorded:
        check(tuple(builds) == BUNDLED, "Different release versions")
    integers = [[hex32(x) for x in row[3]] for row in controls()]
    probes = list(cases())
    for item in d["runs"]:
        check(
            set(item) == {"build", "sha256", "instructions", "output"},
            "Wrong run fields",
        )
        if item["build"] == "driver":
            check(
                item["instructions"] is None
                and item["sha256"] == d["sources"]["device.ptx"],
                "JIT record",
            )
        else:
            check(
                re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", item["build"])
                and re.fullmatch("[0-9a-f]{64}", item["sha256"])
                and item["instructions"] == [2, 2]
                and all(type(i) is int for i in item["instructions"]),
                "Missing HMMA instructions",
            )
        result = item["output"]
        check(set(result) == set(PATHS), "Missing path")
        for row in result.values():
            check(
                set(row) == {"result", "control"} and row["control"] == integers,
                "Incorrect integer products",
            )
            check(
                len(row["result"]) == len(probes)
                and all(
                    re.fullmatch("[0-9a-f]{8}", x)
                    and int(x, 16) & 0x7F800000 != 0x7F800000
                    for x in row["result"]
                ),
                "Missing or nonfinite output",
            )
    first = d["runs"][0]["output"]
    if recorded:
        check(all(r["output"] == first for r in d["runs"]), "Builds disagree")
        check(
            any(first["two8"]["result"] != first[p]["result"] for p in PATHS[1:]),
            "Counterexample lost",
        )
    return [
        [*case[:3], hex32(word(case[-1][0])), *(first[k]["result"][i] for k in PATHS)]
        for i, case in enumerate(probes)
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", nargs="+", type=Path, metavar="PTXAS")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.collect:
        check(a.output is not None and not a.output.exists(), "Use a fresh output path")
        data = collect(a.collect)
        rows = validate(data)
        with a.output.open("x") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    else:
        check(a.output is None, "Specify --collect to write")
        rows = validate(json.loads(RECORD.read_text()), recorded=True)
    print("p sign position exact two8 one16 swap16")
    for row in rows:
        if row[1:3] == [1, 0]:
            print(*row)
    print(
        "Mismatched tiles vs two8",
        *(sum(r[4] != r[i] for r in rows) for i in (5, 6)),
        "of",
        len(rows),
    )


if __name__ == "__main__":
    main()
