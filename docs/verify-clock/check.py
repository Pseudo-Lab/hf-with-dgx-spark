"""Recheck CUDA graph outcomes and the time spent in the local HF CLI."""

import argparse
import json
import math
import re
import subprocess
import sys
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import itertools

import check_hf_expert_prefill as expert
import check_hf_focus as cli
import check_hf_grouped_prefill as qsa
from hf_cli_suite import DEVICES, ROOT, TIMERS, check, read

REPORT = cli.REPORT.with_name("hf-clock.json")
PATCH = "19bad6470089591ced601e68f25ae6069f9c82f1d7427e8fec280c6bda074433"
SCRIPT = "f84c75e76e14f6ffa9366b210ef2e0f01a6339749ebda31021fcb4de59ccd082"
ORIGINAL = "8e7baedcb42c2a18bf55276d127d04233d585f503f1b149b9d22c1afa2ccdeb5"
RUNNERS = {
    "time": "498c80ab0c1cb9e357798551a7a3773da0247c9ee15b95c837c1082c7e4f9563",
    "paired": "8bae29914bca4f84e285c841efa455c15798c79f9aefd21e29822d324a55bcfe",
    "focused": "1970a5b4cf8e6f67e06adc9b2bc52c3c51537a3dbe9442b9bea6e34458421586",
    "strict": "20061a4d3f5b59514ebfb659ebaa6c685ee14f6a287863b6ae5d7f6b5bb49dce",
}
COUNTS = {"time": 59, "paired": 61, "focused": 75, "strict": 77}
EXPERTS = {v + "-" + a for v in ("time", "paired") for a in ("clock", "skip")}
METRICS = (
    "mean_ms",
    "median_ms",
    "std_ms",
    "min_ms",
    "max_ms",
    "q1_ms",
    "q3_ms",
    "iqr_ms",
    "outliers",
    "samples_ms",
)
IDENTITY = set(DEVICES) | {
    "benchmark",
    "benchmark_sha",
    "kernel_sha",
    "workload",
    "params",
    "timing_mode",
    "schema_version",
}
COLUMNS = (
    IDENTITY
    | {"wall_speedup", "device_speedup"}
    | {k + "_" + field for k in TIMERS for field in METRICS}
)


PROBE = "8e40e51c5b2de6dac0cd87a3f57add0aebf1b4ee2b160a959d17934ec99c0db8"


def verify_cpu(rows):
    ok = {"checked": True, "missing": None}
    original = {"control": {"calls": 4, "verified": ok}}
    expected = {"stock": original}
    for name in RUNNERS:
        expected[name] = {
            **original,
            "skip": {"calls": 1, "verified": ok},
            "broken": {"calls": 1, "failed": "checked"},
        }
    check(
        json.dumps(rows, sort_keys=True) == json.dumps(expected, sort_keys=True),
        "Wrong CPU probe result",
    )


def metadata():
    return {
        "commit": cli.SOURCE,
        "kernel": qsa.KERNEL,
        "patch": PATCH,
        "cpu_driver": PROBE,
        "runners": RUNNERS,
        "expert_driver": SCRIPT,
        "expert_module": ORIGINAL,
        "graph_calls": 10,
        "order": list(cli.RUNS),
    }


def stats(samples, count):
    # Here (5 or 25 observations) all three quartiles are actual data points.
    check(
        type(samples) is list
        and len(samples) == count
        and count in (5, 25)
        and all(
            type(x) in (float, int) and math.isfinite(x) and x > 0 for x in samples
        ),
        "Invalid samples",
    )
    x = sorted(samples)
    q = x[(count - 1) // 4]
    r = x[3 * (count - 1) // 4]
    delta = r - q
    mean = sum(samples) / count
    return {
        "mean_ms": mean,
        "median_ms": median(samples),
        "std_ms": (sum((t - mean) ** 2 for t in samples) / count) ** 0.5,
        "min_ms": x[0],
        "max_ms": x[-1],
        "q1_ms": q,
        "q3_ms": r,
        "iqr_ms": delta,
        "outliers": sum(t < q - 1.5 * delta or t > r + 1.5 * delta for t in samples),
        "samples_ms": samples,
    }


def metrics(row, skip, count):
    for prefix in TIMERS:
        got = {field: row[prefix + "_" + field] for field in METRICS}
        if skip and prefix.startswith("ref_"):
            check(all(x is None for x in got.values()), "Unexpected reference timer")
            continue
        expected = stats(got["samples_ms"], count)
        for name, value in expected.items():
            check(
                type(got[name]) is type(value) and got[name] == value,
                "Mismatched " + prefix + " " + name,
            )
    for k in ("wall", "device"):
        reported = row[k + "_speedup"]
        if skip:
            check(reported is None, "Unexpected speedup")
        else:
            expected = round(row["ref_" + k + "_median_ms"] / row[k + "_median_ms"], 4)
            check(type(reported) is float and reported == expected, "Wrong speedup")


def table(rows, run, reference=None):
    experts = reference is None
    skip = not experts or run.endswith("-skip")
    if experts:
        names = ["p8195", "p16676"]
        count = 5
        expected = {
            **DEVICES,
            "iterations": count,
            "warmup": 1,
            "benchmark": "StagedOnly",
            "benchmark_sha": SCRIPT,
            "timing_mode": "cuda_graph" if skip else "eager",
        }
    else:
        paired = {x["workload"]: x for x in reference}
        names = paired.keys()
        count = 25
    check(
        len(rows) == len(names) and {x["workload"] for x in rows} == set(names),
        "Unexpected workloads",
    )
    result = {}
    for row in rows:
        check(row.keys() == COLUMNS, "Unexpected fields")
        name = row["workload"]
        if experts:
            n = int(name[1:])
            calls = row["params"]["cli_verifications"]
            # The counter observes calls from the runner, not the setup's own checks.
            check(
                type(calls) is int and calls == (1 if skip else 16),
                "Incorrect reference count",
            )
            params = expert.params_for(n, expert.INPUTS[name + "_staged"], "staged")
            wanted = {
                **expected,
                "workload": name,
                "params": {**params, "cli_verifications": calls},
            }
        else:
            original = paired[name]
            wanted = {key: original[key] for key in IDENTITY - {"schema_version"}}
        wanted.update(schema_version=1, kernel_sha=qsa.KERNEL[:7])
        check(
            json.dumps({k: row[k] for k in IDENTITY}, sort_keys=True)
            == json.dumps(wanted, sort_keys=True),
            "Different benchmark, package, verification, configuration or mode",
        )
        metrics(row, skip, count)
        result[name] = row["device_median_ms"]
    return result


def schedule(log):
    lines = log.read_text().splitlines()
    cuts = []
    for line in lines:
        m = re.fullmatch(
            r"(\w{3} \w{3} +\d+ \d\d:\d\d:\d\d UTC \d{4}) (measure (\S+) attention|complete (\w+))",
            line,
        )
        if m:
            cuts.append((m[3] or m[4], m[1]))
    return cuts


def durations(cuts):
    # All five timestamps are UTC and in the order seen by the same host.
    check([k for k, _ in cuts] == [*cli.RUNS, qsa.KERNEL], "Different run order")
    marks = [datetime.strptime(dt, "%a %b %d %H:%M:%S UTC %Y") for _, dt in cuts]
    spans = [(b - a).total_seconds() for a, b in itertools.pairwise(marks)]
    check(all(x > 0 for x in spans), "Nonpositive duration")
    return spans


def capture(folder, baseline):
    def gather(path, variant):
        check(
            (path / "runner").read_text().strip() == RUNNERS[variant],
            "Different runner",
        )
        rows = read(path / "records.jsonl")
        check(rows == read(path / "timing.jsonl"), "Different JSONL")
        return [{k: r[k] for k in sorted(COLUMNS)} for r in rows]

    checks = {}
    for variant in RUNNERS:
        tests = []
        for suffix in ("cpu", "gpu"):
            last = (folder / (variant + ".all" + suffix)).read_text().splitlines()[-1]
            match = re.fullmatch(
                r"(\d+) passed(?:, (\d+) skipped)? in [0-9.]+s.*", last
            )
            check(match is not None, "Test failure")
            tests.extend((int(match[1]), int(match[2] or "0")))
        checks[variant] = tests
    attention = {}
    for task in cli.RUNS:
        location = folder / task / "attention"
        check((location / "ok").read_text().strip() == qsa.KERNEL, "Missing run")
        attention[task] = gather(
            location, "focused" if task.startswith("focus") else "strict"
        )
    experts = {
        k: gather(folder / "experts" / k, k.split("-")[0]) for k in sorted(EXPERTS)
    }
    return {
        "metadata": metadata(),
        "tests": checks,
        "cpu": {
            tag: json.loads((folder / (tag + ".probe")).read_text())
            for tag in ("stock", *RUNNERS)
        },
        "attention": attention,
        "experts": experts,
        "default": schedule(baseline / "cli.log"),
        "skip": schedule(folder / "pilot.log"),
    }


def verify(d, base, git):
    check(
        d.keys()
        == {"metadata", "cpu", "tests", "attention", "experts", "default", "skip"}
        and d["metadata"] == metadata(),
        "Different clock experiment",
    )
    verify_cpu(d["cpu"])
    qsa.verify(base, git)
    expert.check_counts()
    check(
        sha256((HERE.parent / "benchmark-clock.diff").read_bytes()).hexdigest() == PATCH
        and sha256((HERE / "probe.py").read_bytes()).hexdigest() == PROBE
        and sha256((HERE / "benchmark.py").read_bytes()).hexdigest() == SCRIPT,
        "Different local patch",
    )
    if git:
        module = subprocess.check_output(
            [
                "git",
                "show",
                qsa.KERNEL + ":kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py",
            ],
            cwd=ROOT,
        )
        check(sha256(module).hexdigest() == ORIGINAL, "Different expert reference")
    check(
        d["tests"] == {k: [v, 4, v + 4, 0] for k, v in COUNTS.items()}, "Missing tests"
    )
    check(
        d["attention"].keys() == set(cli.RUNS) and d["experts"].keys() == EXPERTS,
        "Missing controls",
    )
    cases = {}
    for k in cli.RUNS:
        control = base["rows"][k]["attention"]
        compared = table(d["attention"][k], k, control)
        for row in control:
            name = row["workload"]
            cases.setdefault(name, []).append(compared[name] / row["device_median_ms"])
    return {
        "spans": {k: durations(d[k]) for k in ("default", "skip")},
        "ratios": cases,
        "experts": {k: table(v, k) for k, v in d["experts"].items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--output", type=Path, default=REPORT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    base = json.loads(qsa.REPORT.read_text())
    if a.capture:
        check(a.baseline, "Expected default log directory")
        d = capture(a.capture, a.baseline)
        verify(d, base, a.git)
        a.output.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    result = verify(json.loads(a.output.read_text()), base, a.git)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
