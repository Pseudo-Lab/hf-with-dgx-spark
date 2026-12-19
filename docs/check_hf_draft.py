"""Recalculate proposal timings across three local builds of the HF CLI."""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-shortlist.json"
KERNEL = "bd4ec4cbd3f25c6408ee446c879e03b10a057879"
DEVELOPMENT = "9f1bae569e546733c50e822c883962b1c8e71ba3"
CLI = {
    "stock": "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
    "exact": "a9b8d9f6576974aec1e12d7482acb23d3892d66b6711bf0cadd59504c62b908c",
    "bits": "a8d70a1106adcd336e9912781251a340be2b0501842063a08dbfde7087556ef6",
}
BENCHMARK = "9ec29d64c3d9b6787e56353720562a269388f3669a6247da8ec1c745f28569b6"
SIZES = (15296, 23488, 39840, 72480, 248320)
PHASES = ("projection", "select", "path")
EDGES = ("tie", "zero", "nan")
LEGACY = ("binary", "w4_gate_up", "w8_down", "mtp_q")
TIMERS = ("wall", "device", "ref_wall", "ref_device")
DEVICES = {
    "gpu": "NVIDIA GB10",
    "backend": "CUDA 13.0",
    "torch_version": "2.14.1+cu130",
    "kernels_version": "0.20.0.dev0",
    "iterations": 17,
    "warmup": 5,
    "verified": True,
    "revision": "local",
    "benchmark_sha": BENCHMARK,
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def workloads():
    result = {"DraftSearch." + tag: None for tag in LEGACY}
    for n in SIZES:
        for phase in (*PHASES, *(EDGES if n == SIZES[-1] else ())):
            result[f"Shortlist.{phase}_{n}"] = {"rows": n, "phase": phase, "k": 128}
    return result


def timers(row):
    check(row.keys() == set(TIMERS), "Incomplete timing")
    mid = {}
    for k, values in row.items():
        check(
            len(values) == 17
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
            name in keys and name not in result and row["params"] == keys[name],
            "Missing, repeated or changed workload",
        )
        check(
            row["timing_mode"] == ("eager" if keys[name] is None else "cuda_graph"),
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
        "hashes": CLI,
        "metadata": DEVICES,
        "workloads": workloads(),
    }


def collect(root):
    dump = {}
    for tag, sha in CLI.items():
        path = root / tag
        check((path / "runner").read_text().strip() == sha, "Changed HF runner")
        check((path / "ok").read_text().strip() == KERNEL, "Wrong measurement build")
        d = read(path / "timing.jsonl")
        check(d == read(path / "records.jsonl"), "Different CLI and JSON Lines results")
        dump[tag] = normalize(d)
    return {"header": header(), "samples_ms": dump}


def verify(data, git):
    check(
        data.keys() == {"header", "samples_ms"}
        and json.dumps(data["header"], sort_keys=True)
        == json.dumps(header(), sort_keys=True),
        "Changed measurement context",
    )
    if git:
        payload = subprocess.check_output(
            [
                "git",
                "show",
                KERNEL + ":kernels/gb10-binary-draft/benchmarks/benchmark.py",
            ],
            cwd=ROOT,
        )
        check(
            hashlib.sha256(payload).hexdigest() == BENCHMARK, "Changed benchmark script"
        )
    tests = data["samples_ms"]
    check(tests.keys() == CLI.keys(), "Missing CLI")
    for name, table in tests.items():
        check(table.keys() == workloads().keys(), "Different workloads")
        times = {k: timers(v) for k, v in table.items()}
        print(name, len(times), "verified")
        for n in SIZES:
            path = times[f"Shortlist.path_{n}"]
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
