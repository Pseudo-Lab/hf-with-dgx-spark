"""Reproduce paired FP32 contraction with two lanes and a single GPU thread.

Run with --collect /path/to/ptxas [/path/to/another/ptxas] --output new.json
to assemble and launch. With no options, verify the recorded experiment on CPU.
"""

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
SOURCE = HERE / "f32x2.ptx"
RECORD = HERE.parent / "reports/qwen4-gb10/gb10-01/f32x2.json"
MODES = ("scalar", "paired", "fused")
INPUT = [1 + 2**-23, 1 + 2**-12, 1 - 2**-23, 1 + 2**-12, -1.0, -1.0 - 2**-11]


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def words(values):
    return [f"{struct.unpack('<I', struct.pack('<f', v))[0]:08x}" for v in values]


def expected():
    # The six inputs and the exact products and residuals used here
    # are representable in Python binary64. Check them by construction.
    assert all(f32(v) == v for v in INPUT)
    separate, fused = [], []
    for i in (0, 1):
        p = INPUT[i] * INPUT[i + 2]
        separate.append(f32(f32(p) + INPUT[i + 4]))
        fused.append(f32(p + INPUT[i + 4]))
    assert separate == [0.0, 0.0] and fused == [-(2**-46), 2**-24]
    return {"separate": words(separate), "fused": words(fused)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    return {p.name: sha(p.read_bytes()) for p in (Path(__file__).resolve(), SOURCE)}


def digest(data):
    return sha(
        json.dumps(
            {k: v for k, v in data.items() if k != "verified"},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )


def validate(data, *, recorded=False):
    oracle = expected()
    require(
        data["verified"] == digest(data)
        and data["sources"] == sources()
        and data["input"] == words(INPUT)
        and data["expected"] == oracle,
        "Source, inputs or digest changed",
    )
    require(
        data["gpu"] == "NVIDIA GB10"
        and data["sm"] == [12, 1]
        and type(data["driver_api"]) is int
        and data["driver_api"] >= 12000,
        "Different target",
    )
    seen = set()
    results = {}
    for item in data["runs"]:
        build = item["ptxas"]
        flag = item["fmad"]
        require((build, flag) not in seen, "Duplicate run")
        seen.add((build, flag))
        asm = item["instructions"]
        if build == "driver":
            require(
                flag is None
                and asm is None
                and item["sha256"] == data["sources"][SOURCE.name],
                "Unexpected JIT record",
            )
        else:
            require(
                re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", build)
                and type(flag) is bool
                and re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
                and set(asm) == set(MODES),
                "Wrong assembler information",
            )
        require(set(item["output"]) == set(MODES), "Missing kernel")
        for name, got in item["output"].items():
            require(got in oracle.values(), "Unexpected rounding outcome")
            result = "separate" if got == oracle["separate"] else "fused"
            if name != "paired":
                require(
                    result == ("fused" if name == "fused" else "separate"),
                    "Bad scalar or fused control",
                )
            else:
                results[(build, flag)] = result
            if asm is not None:
                counts = asm[name]
                require(
                    all(type(x) is int for x in counts.values())
                    and counts
                    == (
                        {"FFMA": 2, "FADD": 0, "FMUL": 0}
                        if result == "fused"
                        else {"FFMA": 0, "FADD": 2, "FMUL": 2}
                    ),
                    "Output contradicts disassembly",
                )
    require(
        ("driver", None) in seen
        and len(seen) >= 3
        and all((build, not flag) in seen for build, flag in seen if build != "driver"),
        "Missing assembly controls",
    )
    if recorded:
        require(
            results
            == {
                ("driver", None): "fused",
                ("13.0.88", False): "fused",
                ("13.0.88", True): "fused",
                ("13.3.33", False): "separate",
                ("13.3.33", True): "separate",
            },
            "Different pinned experiment",
        )
    return results


def launch(torch, cu, code):
    def get(result):
        status, value = result
        require(status == cu.CUresult.CUDA_SUCCESS, f"CUDA load failed {status}")
        return value

    mod = get(cu.cuModuleLoadData(code))
    src = torch.tensor(INPUT, dtype=torch.float32, device="cuda")
    dst = torch.empty(2, dtype=torch.float32, device="cuda")
    params = (ctypes.c_uint64 * 2)(src.data_ptr(), dst.data_ptr())
    args = (ctypes.c_void_p * 2)(ctypes.addressof(params), ctypes.addressof(params) + 8)
    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    output = {}
    try:
        for op in MODES:
            fn = get(cu.cuModuleGetFunction(mod, op.encode()))
            dst.fill_(float("nan"))
            (status,) = cu.cuLaunchKernel(
                fn, 1, 1, 1, 1, 1, 1, 0, stream, ctypes.addressof(args), 0
            )
            require(status == cu.CUresult.CUDA_SUCCESS, f"CUDA launch failed {status}")
            output[op] = words(dst.tolist())
    finally:
        (status,) = cu.cuModuleUnload(mod)
        require(status == cu.CUresult.CUDA_SUCCESS, "CUDA unload failed")
    return output


def collect(paths):
    import torch
    from cuda.bindings import driver as cu

    torch.zeros(1, device="cuda")
    sm = torch.cuda.get_device_capability()
    require(sm == (12, 1), "This reproducer targets SM 12.1")
    status, version = cu.cuDriverGetVersion()
    require(status == cu.CUresult.CUDA_SUCCESS, "Could not query driver")
    data = {
        "input": words(INPUT),
        "expected": expected(),
        "sources": sources(),
        "sm": list(sm),
        "driver_api": version,
        "gpu": torch.cuda.get_device_name(),
        "runs": [],
    }
    data["runs"].append(
        {
            "ptxas": "driver",
            "fmad": None,
            "sha256": sha(SOURCE.read_bytes()),
            "instructions": None,
            "output": launch(torch, cu, SOURCE.read_bytes() + b"\0"),
        }
    )
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp) / "check.cubin"
        for tool in paths:
            info = subprocess.check_output([tool, "--version"], text=True)
            version = re.search(r"V(\d+\.\d+\.\d+)", info).group(1)
            for flag in (False, True):
                subprocess.run(
                    [
                        tool,
                        "-arch=sm_121",
                        "--fmad=" + str(flag).lower(),
                        SOURCE,
                        "-o",
                        binary,
                    ],
                    check=True,
                )
                counts = {}
                for op in MODES:
                    listing = subprocess.check_output(
                        ["cuobjdump", "--dump-sass", "-fun", op, binary], text=True
                    )
                    counts[op] = {
                        m: len(re.findall(rf"\b{m}\b", listing))
                        for m in ("FMUL", "FADD", "FFMA")
                    }
                code = binary.read_bytes()
                data["runs"].append(
                    {
                        "ptxas": version,
                        "fmad": flag,
                        "sha256": sha(code),
                        "instructions": counts,
                        "output": launch(torch, cu, code),
                    }
                )
    data["verified"] = digest(data)
    validate(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--read", type=Path)
    args = parser.parse_args()
    if args.collect:
        if args.read or not args.output:
            parser.error("Specify --output for the new record")
        data = collect(args.collect)
        with args.output.open("x") as f:
            f.write(json.dumps(data, indent=2) + "\n")
    else:
        if args.output:
            parser.error("Choose --read for existing records")
        data = json.loads((args.read or RECORD).read_text())
    for (compiler, flag), mode in validate(
        data, recorded=not (args.collect or args.read)
    ).items():
        print(compiler, flag, mode, data["expected"][mode])


if __name__ == "__main__":
    main()
