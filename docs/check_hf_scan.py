"""Recalculate QSA and DeltaNet timings across three local builds of the HF CLI."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-delta-scan.json"
KERNEL = "cef77da60dee70fa5708bbd579540fc1974b6543"
DEVELOPMENT = "4bba8ae1dcd4aa65b15bd0e154690f50476e1b01"
CLI = {
    "stock": "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
    "bits": "a8d70a1106adcd336e9912781251a340be2b0501842063a08dbfde7087556ef6",
}
BENCHMARK = "2d135fbe7626533a09b5f36e01c65ea7409d5b81dc21fc9a4601e902fc5a13d0"
LENGTHS = {"short": 256, "partial": 1025, "long": 8192}
TIMERS = ("wall", "device", "ref_wall", "ref_device")
DEVICES = {
    "gpu": "NVIDIA GB10",
    "backend": "CUDA 13.0",
    "torch_version": "2.14.1+cu130",
    "kernels_version": "0.20.0.dev0",
    "iterations": 25,
    "warmup": 5,
    "verified": True,
    "revision": "local",
    "benchmark_sha": BENCHMARK,
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def workloads():
    return {
        "Qwen4DecodeAttention.short": "eager",
        "Qwen4DecodeAttention.long": "eager",
        "Qwen4GroupSelection.prompt": "eager",
        **{"Qwen4DeltaScan." + tag: "cuda_graph" for tag in LENGTHS},
        **{
            f"Qwen4RankedAttention.{kind}{n}": "cuda_graph"
            for kind in ("joint", "rust", "split", "striped")
            for n in (4, 8, 16, 32)
        },
    }


def stable(data):
    """The 0.19.1 CLI reports eager wall time with no separate reference timer."""
    meta = data["machineInfo"]
    sha = data["kernelCommitSha"]
    check(
        meta["gpu"] == DEVICES["gpu"]
        and meta["backend"] == DEVICES["backend"]
        and meta["pytorchVersion"] == DEVICES["torch_version"],
        "Different device",
    )
    check(
        data["benchmarkScriptSha"] == BENCHMARK
        and len(sha) >= 7
        and KERNEL.startswith(sha),
        "Changed release build",
    )
    return stable_times(data["results"])


def stable_times(rows):
    result = {}
    for r in rows:
        name = r["workload"]
        check(
            name not in result and r["verified"] is True, "Repeated or invalid workload"
        )
        t = r["timingResults"]
        check(
            t["iterations"] == 25
            and all(
                type(t[k]) in (float, int) and math.isfinite(t[k]) and t[k] > 0
                for k in ("min_ms", "mean_ms", "max_ms")
            )
            and t["min_ms"] <= t["mean_ms"] <= t["max_ms"],
            "Bad eager timings",
        )
        result[name] = t
    check(result.keys() == workloads().keys(), "Missing eager records")
    return result


def timers(row):
    check(row.keys() == set(TIMERS), "Incomplete timing")
    mid = {}
    for k, values in row.items():
        check(
            len(values) == DEVICES["iterations"]
            and all(
                type(t) in (float, int) and math.isfinite(t) and t > 0 for t in values
            ),
            "Invalid CLI timing",
        )
        mid[k] = statistics.median(values)
    return mid


def normalize(data):
    keys = workloads()
    result = {}
    for row in data:
        name = row["benchmark"] + "." + row["workload"]
        check(
            name in keys and name not in result and row["params"] is None,
            "Missing, repeated or changed workload",
        )
        check(
            row["timing_mode"] == keys[name],
            "Unexpected fallback",
        )
        check(
            all(row[k] == v and type(row[k]) is type(v) for k, v in DEVICES.items()),
            "Unexpected software or status",
        )
        check(
            7 <= len(row["kernel_sha"]) <= 40 and KERNEL.startswith(row["kernel_sha"]),
            "Different package",
        )
        values = {k: row[k + "_samples_ms"] for k in TIMERS}
        mid = timers(values)
        for k, value in mid.items():
            check(row[k + "_median_ms"] == value, "Mismatched medians")
        for k in ("wall", "device"):
            check(
                row[k + "_speedup"] == round(mid["ref_" + k] / mid[k], 4),
                "Mismatched speedup",
            )
        result[name] = values
    check(result.keys() == keys.keys(), "Incomplete measurements")
    return result


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


def header():
    return {
        "commit": KERNEL,
        "cli": DEVELOPMENT,
        "release": "0.19.1",
        "scan_tokens": LENGTHS,
        "hashes": CLI,
        "metadata": DEVICES,
        "workloads": workloads(),
    }


def collect(root):
    release = root / "stable"
    check((release / "ok").read_text().strip() == KERNEL, "Wrong stable build")
    base = stable(json.loads((release / "timing.jsonl").read_text()))
    dump = {}
    for tag, sha in CLI.items():
        path = root / tag
        check((path / "runner").read_text().strip() == sha, "Changed HF runner")
        check((path / "ok").read_text().strip() == KERNEL, "Wrong measurement build")
        d = read(path / "timing.jsonl")
        check(d == read(path / "records.jsonl"), "Different CLI and JSON Lines results")
        dump[tag] = normalize(d)
    return {"header": header(), "samples_ms": dump, "release_ms": base}


def verify(data, git):
    check(
        data.keys() == {"header", "samples_ms", "release_ms"}
        and json.dumps(data["header"], sort_keys=True)
        == json.dumps(header(), sort_keys=True),
        "Changed measurement context",
    )
    if git:
        payload = subprocess.check_output(
            [
                "git",
                "show",
                KERNEL + ":kernels/gb10-qwen4-attention/benchmarks/benchmark.py",
            ],
            cwd=ROOT,
        )
        check(
            hashlib.sha256(payload).hexdigest() == BENCHMARK, "Changed benchmark script"
        )
    stable_times(
        [
            {"workload": name, "verified": True, "timingResults": t}
            for name, t in data["release_ms"].items()
        ]
    )
    tests = data["samples_ms"]
    check(tests.keys() == CLI.keys(), "Missing CLI")
    for name, table in tests.items():
        check(table.keys() == workloads().keys(), "Different workloads")
        times = {k: timers(v) for k, v in table.items()}
        print(name, len(times), "verified")
        for label, n in LENGTHS.items():
            path = times["Qwen4DeltaScan." + label]
            print(
                n,
                round(path["ref_device"] * 1000, 3),
                round(path["device"] * 1000, 3),
                round(path["ref_device"] / path["device"], 3),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--output", type=Path, default=REPORT)
    a = p.parse_args()
    if a.capture:
        data = collect(a.capture)
        verify(data, a.git)
        a.output.write_text(
            json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    verify(json.loads(a.output.read_text()), a.git)
