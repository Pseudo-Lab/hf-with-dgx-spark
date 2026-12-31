"""Check the standalone shape patch on four local KREW kernels, offline."""

import argparse
import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

from check_hf_draft import BENCHMARK as DRAFT
from check_hf_draft import workloads
from check_hf_mixed import KERNEL, spec
from check_hf_restore import spec as restore
from hf_cli_suite import DEVELOPMENT, ROOT, TIMERS, Suite, check, read

REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-shape-packages.json"
CLI = "33265c736c44e0c28ef50256038c99cdd3b1f2976d8bcc8aabe08cd92597be35"
PATCH = "0b8ca0a6653cf567aa122d48e1147707be51f16e2737e428ce153694ee832b1f"
RMS = "f3232d61f3fed7cb3c82d81587796655b600dd779f74a86f8eea660e99c2ef5a"


def other(package, benchmark, params):
    modes = {
        name: "eager" if param is None else "cuda_graph"
        for name, param in params.items()
    }
    return Suite(package, "", "", REPORT, KERNEL, benchmark, {}, modes, params)


def suites():
    rms = {"Qwen4GB10GatedNorm." + x: None for x in ("decode", "prefill")}
    return (
        other("gb10-rmsnorm-gated", RMS, rms),
        replace(restore(), commit=KERNEL),
        other("gb10-binary-draft", DRAFT, workloads()),
        spec(),
    )


def metadata():
    return {"source": DEVELOPMENT, "patch": PATCH, "kernel": KERNEL, "runner": CLI}


def columns(s):
    # Keep only the measurements and the provenance fields checked below.
    return (
        set(s.environment)
        | {
            "benchmark",
            "workload",
            "kernel_sha",
            "timing_mode",
            "params",
            "wall_speedup",
            "device_speedup",
        }
        | {
            prefix + "_" + tail + "_ms"
            for prefix in TIMERS
            for tail in ("samples", "median")
        }
    )


def collect(path):
    packages = {}
    for s in suites():
        p = path / s.package
        check(
            (p / "runner").read_text().strip() == CLI
            and (p / "ok").read_text().strip() == KERNEL,
            "Changed CLI or source",
        )
        records = read(p / "records.jsonl")
        check(records == read(p / "timing.jsonl"), "Different console and file results")
        keep = columns(s)
        packages[s.package] = [{k: r[k] for k in keep} for r in records]
    return {"metadata": metadata(), "packages": packages}


def verify(data, git):
    patch = Path(__file__).with_name("benchmark-shape.diff").read_bytes()
    check(hashlib.sha256(patch).hexdigest() == PATCH, "Wrong shape patch")
    check(
        data.keys() == {"metadata", "packages"} and data["metadata"] == metadata(),
        "Wrong context",
    )
    packages = data["packages"]
    check(packages.keys() == {s.package for s in suites()}, "Wrong kernel list")
    counts = {}
    for s in suites():
        if git:
            src = subprocess.check_output(
                [
                    "git",
                    "show",
                    KERNEL + f":kernels/{s.package}/benchmarks/benchmark.py",
                ],
                cwd=ROOT,
            )
            check(
                hashlib.sha256(src).hexdigest() == s.benchmark,
                "Different benchmark source",
            )
        rows = packages[s.package]
        check(all(row.keys() == columns(s) for row in rows), "Wrong columns")
        s.normalize(rows)
        counts[s.package] = [
            len(rows),
            sum(v["timing_mode"] == "cuda_graph" for v in rows),
        ]
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--git", action="store_true")
    p.add_argument("--capture", type=Path)
    a = p.parse_args()
    if a.capture:
        raw = collect(a.capture)
        verify(raw, a.git)
        REPORT.write_text(
            json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )
    counts = verify(json.loads(REPORT.read_text()), a.git)
    print(counts)
