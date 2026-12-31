"""Check a local mixed-dtype tuple proposal against the same GB10 DeltaNet inputs."""

import argparse
import json
import math
import re
import sys
from hashlib import sha256
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import check_hf_head_scan as scan
import check_hf_proposals as proposals
from hf_cli_suite import DEVICES, TIMERS, check, read

REPORT = scan.REPORT.with_name("hf-tuples.json")
SOURCE = "8d5cd42b5e41fb35607737fe3f4a7df6df57f59b"
KERNEL = "043f89d1e3287999593c1d9db11ccad7896ce435"
WORKLOAD = "b17b687374958171b8a3e4210697ce06e05a8d7a0f4c53017fb2a59b058ae20a"
PROBE = "31c882b69605a8f1d430209d88f35c9e46de97ebd85b8c503b8552321ae357c0"
RUNNERS = {
    "stock": "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
    "plain": "50b8f96aebaa699208469bc2f30b19f0fe8a04d56c5d87b80f70ec6955de6964",
    "exact": "948178250a49db7d63cc488aaf33d14227e02a1b19b0805bb5a9ff35f0153656",
}
DIFFS = {
    "tuple": "9e6060c6f7cf6c29bf8cd4267a58198d4eefd8abad1b59ba0a6e0a0c0f5712f5",
    "tuple-exact": "a3b60ab0eb59c11a2e26eacb40177fc46cb9ec3ae958cdef89ebeae384cf1c29",
}
COUNTS = {"plain": 71, "exact": 74, "focus": 87, "bits": 90}
IDENTITY = set(DEVICES) | {
    "benchmark",
    "workload",
    "kernel_sha",
    "benchmark_sha",
    "schema_version",
    "timing_mode",
    "params",
}


def same(a, b):
    # Avoid accepting 1 for true, or false for zero.
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
        b, sort_keys=True, allow_nan=False
    )


def metadata():
    return {
        "source": SOURCE,
        "kernel": KERNEL,
        "original": scan.BENCHMARK,
        "drivers": RUNNERS,
        "patch": DIFFS,
        "workload": WORKLOAD,
        "probe": PROBE,
    }


def verdicts(cpu):
    fail = "fail" if cpu else "reject"
    stock = {"hidden": "pass", "good": "unsupported"}
    plain = {**stock, "good": "pass", "alias": fail, "missing": fail, "wrong": fail}
    if not cpu:
        plain["long"] = "pass"
    leaf = "sign" if cpu else "bit"
    return {
        "stock": stock,
        "plain": {**plain, leaf: "pass"},
        "exact": {**plain, leaf: fail},
    }


def identity(action):
    n = 32257 if action == "long" else 1025
    return {
        **DEVICES,
        "iterations": 3,
        "warmup": 1,
        "timing_mode": "cuda_graph",
        "benchmark": "SequenceAndState",
        "workload": "scan",
        "kernel_sha": KERNEL[:7],
        "benchmark_sha": WORKLOAD,
        "schema_version": 1,
        "params": {
            "case": action,
            "tokens": n,
            "symbol": "delta_scan_heads",
            **scan.INPUTS[f"p{n}"],
        },
    }


def accepted(obj, action):
    check(obj.keys() == IDENTITY | {"timers", "median_ms"}, "Unexpected CUDA record")
    check(
        same({k: obj[k] for k in IDENTITY}, identity(action)),
        "Changed setup, fixture, package or verification",
    )
    check(set(obj["timers"]) == set(TIMERS), "Missing timer")
    mids = {}
    for k, samples in obj["timers"].items():
        check(
            type(samples) is list
            and len(samples) == 3
            and all(type(t) is float and math.isfinite(t) and t > 0 for t in samples),
            "Invalid sample",
        )
        mids[k] = median(samples)
    check(same(mids, obj["median_ms"]), "Incorrect median")


def outcomes(d):
    check(same(d["cpu"], verdicts(True)), "Wrong CPU tuple outcomes")
    check(
        same(d["tests"], {k: [n, 4, n + 4, 0] for k, n in COUNTS.items()}),
        "Test totals differ",
    )
    check(d["gpu"].keys() == RUNNERS.keys(), "Missing variant")
    for tag, expected in verdicts(False).items():
        cases = d["gpu"][tag]
        check(cases.keys() == expected.keys(), "Missing injected case")
        for action, status in expected.items():
            row = cases[action]
            ok = status == "pass"
            check(
                row.keys() == {"status", "exit", "stdout_rows", "file", "row"},
                "Unexpected status fields",
            )
            check(
                row["status"] == status
                and type(row["exit"]) is int
                and row["exit"] == int(not ok)
                and type(row["stdout_rows"]) is int
                and row["stdout_rows"] == int(ok)
                and row["file"] is ok,
                "Unexpected exit status, stdout, result file or verdict",
            )
            if ok:
                accepted(row["row"], action)
            else:
                check(row["row"] is None, "Failed verification left data")


def capture_case(directory):
    rows = read(directory / "stdout.jsonl")
    result = directory / "results.jsonl"
    rc = int((directory / "rc").read_text())
    msg = (directory / "cli.log").read_text()
    data = None
    if rc == 0:
        check(
            len(rows) == 1 and result.is_file() and same(rows, read(result)),
            "CLI rows differ",
        )
        src = rows[0]
        data = {k: src[k] for k in sorted(IDENTITY)}
        data["timers"] = {k: src[k + "_samples_ms"] for k in TIMERS}
        data["median_ms"] = {k: src[k + "_median_ms"] for k in TIMERS}
        status = "pass"
    elif "Verification failed for scan" in msg:
        status = "reject"
    else:
        check("tuple" in msg and "allclose" in msg, "Unrelated CLI failure")
        status = "unsupported"
    return {
        "exit": rc,
        "stdout_rows": len(rows),
        "file": result.exists(),
        "status": status,
        "row": data,
    }


def capture(folder):
    d = {"meta": metadata(), "gpu": {}, "cpu": {}, "tests": {}}
    for tag in COUNTS:
        tests = []
        for suffix in ("cpu", "allgpu"):
            line = (folder / f"{tag}.{suffix}").read_text().splitlines()[-1]
            m = re.fullmatch(r"(\d+) passed(?:, (\d+) skipped)? in [0-9.]+s.*", line)
            check(m is not None, "Test failure")
            tests.extend([int(m[1]), int(m[2] or "0")])
        d["tests"][tag] = tests
    for tag, cases in verdicts(False).items():
        tree = folder / "runs" / tag
        check(
            (tree / "runner").read_text().strip() == RUNNERS[tag], "Unexpected runner"
        )
        bench = tree / "package/benchmarks"
        for src, digest in (
            ("original.py", scan.BENCHMARK),
            ("benchmark.py", WORKLOAD),
        ):
            check(
                sha256((bench / src).read_bytes()).hexdigest() == digest,
                "Unexpected CUDA fixture",
            )
        d["cpu"][tag] = json.loads((folder / (tag + ".probe")).read_text())
        gpu = d["gpu"][tag] = {}
        for action in cases:
            sub = tree / action
            check((sub / "ok").read_text().strip() == KERNEL, "Incomplete CLI process")
            gpu[action] = capture_case(sub)
    return d


def audit(d, git=False):
    check(
        d.keys() == {"meta", "tests", "cpu", "gpu"} and same(d["meta"], metadata()),
        "Unknown run",
    )
    check(scan.KERNEL == KERNEL and proposals.SOURCE == SOURCE, "Mixed revisions")
    files = {HERE / "benchmark.py": WORKLOAD, HERE / "probe.py": PROBE}
    for name, value in DIFFS.items():
        check(proposals.PATCHES[name] == value, "Different tuple patch")
        files[HERE.parent / f"benchmark-{name}.diff"] = value
    for file, digest in files.items():
        check(
            sha256(file.read_bytes()).hexdigest() == digest, "Changed driver or patch"
        )
    scan.verify(json.loads(scan.REPORT.read_text()), git)
    outcomes(d)
    return {
        tag: {k: v["status"] for k, v in cases.items()}
        for tag, cases in d["gpu"].items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--git", action="store_true")
    p.add_argument("--capture", type=Path)
    p.add_argument("--output", type=Path, default=REPORT)
    a = p.parse_args()
    if a.capture:
        data = capture(a.capture)
        audit(data, a.git)
        a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(audit(json.loads(a.output.read_text()), a.git), indent=2))


if __name__ == "__main__":
    main()
