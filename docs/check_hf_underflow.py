"""Check HF verification of real gate kernels using raw integer BF16 words."""

import argparse
import functools
import hashlib
import itertools
import json
import struct
import subprocess
import sys
from pathlib import Path

from check_hf_benchmark import workload_records
from hf_cli_suite import ROOT, check

LOW = ROOT / "kernels/gb10-qwen4-lowbit"
sys.path.insert(0, str(LOW))
import gate_round_check as oracle

HF = "8d5cd42b5e41fb35607737fe3f4a7df6df57f59b"
CLI = {
    "stable": [
        "82025cc6439b8380351ea43f3fa3de98fe39cba46d531d51cce8eb44cd2b40ba",
        "a5359c855940c071854a2c82454b8bf93a5c61ebaebe23953a6ea98af5ac2cf4",
    ],
    "stock": [
        "4f86f21c0aa17ea79343f1446d9ce046b6d9d17c42bded327a35618c8bd19e92",
        "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
    ],
    "single": [
        "d977018d129e07b66f5acbf374ca064bf46e8c85cfb0772942a8f44e8932c3b1",
        "a8d70a1106adcd336e9912781251a340be2b0501842063a08dbfde7087556ef6",
    ],
}
KERNELS = {
    "original": (oracle.PREVIOUS, oracle.BEFORE),
    "tuned": ("3842848e23d644a044fa76faa3f29163ac6d7d42", oracle.TUNED),
}
PATCH = "a2e8d5ff1c0a08fba59414d9f6f6de0bdb6aaba2e2733f564f9b7a7800b58973"
SOURCE = "bf491d9fb0da4294eecc7dd53791a68c71ee8b49acf2c96157baf80db4cf9b15"
OUT = ROOT / "reports/qwen4-gb10/gb10-01/hf-underflow.json"
MARK = "KREW_PROJECTION "
ERROR = "Verification failed for projection"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def tensor(rows, n):
    # Four nonzero columns in every 2048-wide input. BF16 is little endian.
    h = hashlib.sha256()
    for values in itertools.islice(itertools.cycle(rows), n):
        buf = bytearray(4096)
        for j, code in enumerate(values):
            struct.pack_into("<H", buf, j * 64, code)
        h.update(buf)
    return h.hexdigest()


@functools.cache
def expected():
    x = tensor([(v,) * 4 for v in (1, 32769, 2, 32770)], 16)
    # 2^-16, 2^-17, 1/2, -2^-16.
    terms = (111 << 7, 110 << 7, 126 << 7, (111 << 7) | 32768)
    inputs = [x] + [tensor(itertools.permutations(terms), n) for n in oracle.SIZES]
    fused, separate = oracle.values(True), oracle.values(False)
    counts = [[oracle.edge_errors(n)[0], 0] for n in oracle.SIZES]

    def output(broken):
        buf = bytearray()
        for i in (-1, *range(16)):
            row = separate[0] if i < 0 and broken else fused[max(0, i) % 4]
            for n in oracle.SIZES:
                buf.extend(struct.pack(f"<{n}h", *(row * (n // 24 + 1))[:n]))
        return digest(buf)

    ref = output(False)
    return inputs, ref, output(True), counts


def record(folder, v):
    code = int((folder / "rc").read_text())
    lines = (folder / "log").read_text().splitlines()
    out = (folder / "out").read_text()
    (trace,) = [json.loads(s[len(MARK) :]) for s in lines if s.startswith(MARK)]
    d = {"status": code, "trace": trace}
    if code:
        check(not out.strip() and ERROR in lines, "Unexpected CLI failure")
        d["error"] = ERROR
    else:
        (row,) = workload_records(out, v != "stable")
        d["verified"] = list(row[:9])
    return d


def capture(folder):
    result = {}
    for v in CLI:
        root = folder / v
        runs = {}
        for key, (rev, ptx) in KERNELS.items():
            for flag in (0, 1):
                f = root / key / str(flag)
                pkg = f / "package"
                check(
                    digest((pkg / "torch-cuda/device.ptx").read_bytes()) == ptx,
                    "Changed PTX " + rev,
                )
                check(
                    digest((pkg / "benchmarks/benchmark.py").read_bytes()) == SOURCE,
                    "Changed fixture",
                )
                runs[key + str(flag)] = record(f, v)
        result[v] = {"runner": (root / "runner").read_text().splitlines(), "runs": runs}
    return {
        "hf": HF,
        "benchmark": SOURCE,
        "patch": PATCH,
        "kernels": {k: list(x) for k, x in KERNELS.items()},
        "measurements": result,
    }


def audit(d):
    inputs, ref, broken, counts = expected()
    check(ref != broken and counts == [[384, 0], [555, 0]], "Different integer oracle")
    measurements = {}
    for v, runner in CLI.items():
        runs = {}
        for key, (rev, _) in KERNELS.items():
            for flag in (0, 1):
                old = key == "original"
                trace = {
                    "inputs": inputs,
                    "reference": ref,
                    "actual": broken if old else ref,
                    "elements": 47872,
                    "bits": bool(flag),
                    "changed": counts if old else [[0, 0], [0, 0]],
                }
                if v == "single" and old and flag:
                    r = {"status": 1, "trace": trace, "error": ERROR}
                else:
                    fields = [
                        "NVIDIA GB10",
                        "CUDA 13.0",
                        "2.14.1+cu130",
                        rev[:7],
                        SOURCE,
                        "Underflow.projection",
                        True,
                        "eager",
                        2,
                    ]
                    r = {"status": 0, "trace": trace, "verified": fields}
                runs[key + str(flag)] = r
        measurements[v] = {"runner": runner, "runs": runs}
    target = {
        "hf": HF,
        "benchmark": SOURCE,
        "patch": PATCH,
        "kernels": {k: list(x) for k, x in KERNELS.items()},
        "measurements": measurements,
    }

    def canonical(o):
        return json.dumps(o, sort_keys=True, allow_nan=False)

    check(
        canonical(d) == canonical(target),
        "Changed verification, input, kernel or result",
    )


def assets(git):
    docs = ROOT / "docs"
    for name, sha in (("benchmark-bitwise.diff", PATCH), ("underflow/gb10.py", SOURCE)):
        check(digest((docs / name).read_bytes()) == sha, "Changed " + name)
    if git:
        for rev, sha in KERNELS.values():
            path = "kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/device.ptx"
            data = subprocess.check_output(["git", "show", rev + ":" + path], cwd=ROOT)
            check(digest(data) == sha, "Unrelated kernel revision")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, metavar="RUNS")
    p.add_argument("--git", action="store_true")
    p.add_argument("--output", type=Path, default=OUT)
    a = p.parse_args()
    assets(a.git)
    data = capture(a.capture) if a.capture else json.loads(a.output.read_text())
    audit(data)
    if a.capture:
        a.output.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    print("12 decisions, each with 47,872 BF16 words")
