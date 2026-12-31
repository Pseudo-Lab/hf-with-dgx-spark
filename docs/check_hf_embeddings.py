"""Audit all graph and eager rows, including ten embedding workloads, from HF CLI."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import check_hf_draft as base
from check_hf_draft import check

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-embeddings.json"
KERNEL = "4b5022235e57b7e08fce5d69714202debbf28603"
SCRIPT = "642fe69bf9b358b9c050ce525a10315fde42c7bdc06eebd72957080742731fcc"
MODES = "7caaf79dede2a468e9a0d8ac19ac0c36d07d6d537f799ce5b138fca78b286b0d"
CLI = {
    "stock": base.CLI["stock"],
    "bits": base.CLI["bits"],
    "both": "20ce22790491f49e674d55cb817a41b70606355c3a558e0b44ec70dd250d95c1",
}
DEVICE = {**base.DEVICES, "benchmark_sha": SCRIPT}


def parameters():
    result = {}
    for family in ("token", "gram"):
        for key in ("1", "8", "128", "2048", "_edge"):
            n = 1 if key == "_edge" else int(key)
            result["EmbeddingRows." + family + key] = {
                "tokens": n,
                "rows": n * 16 if family == "gram" else n,
                "table": "ngram" if family == "gram" else "token",
                "edges": key == "_edge",
            }
    return result


def verify_modes(modes):
    check(
        hashlib.sha256(json.dumps(modes, sort_keys=True).encode()).hexdigest() == MODES,
        "Different workload names or fallback to eager",
    )


def extract(row):
    name = row["benchmark"] + "." + row["workload"]
    check(
        all(row[k] == v and type(row[k]) is type(v) for k, v in DEVICE.items())
        and 7 <= len(row["kernel_sha"]) <= 40
        and KERNEL.startswith(row["kernel_sha"]),
        "Different package, runner settings or verification result",
    )
    check(
        json.dumps(row["params"], sort_keys=True)
        == json.dumps(parameters().get(name), sort_keys=True),
        "Unexpected row count or edge case",
    )
    samples = {k: row[k + "_samples_ms"] for k in base.TIMERS}
    medians = base.timers(samples)
    check(
        all(row[k + "_median_ms"] == v for k, v in medians.items())
        and all(
            row[k + "_speedup"] == round(medians["ref_" + k] / medians[k], 4)
            for k in ("device", "wall")
        ),
        "Inconsistent CLI summaries",
    )
    return name, samples


def collect(path):
    modes = {}
    timings = {}
    for variant, digest in CLI.items():
        root = path / variant
        check(
            (root / "runner").read_text().strip() == digest
            and (root / "ok").read_text().strip() == KERNEL,
            "Build or runner mismatch",
        )
        data = base.read(root / "records.jsonl")
        check(data == base.read(root / "timing.jsonl"), "Output file differs from CLI")
        run = {}
        modes = {}
        for row in data:
            name, values = extract(row)
            check(name not in run, "Duplicate workload")
            run[name] = values
            modes[name] = row["timing_mode"]
        verify_modes(modes)
        timings[variant] = run
    return {"context": context(), "modes": modes, "samples_ms": timings}


def context():
    return {
        "kernel": KERNEL,
        "development": base.DEVELOPMENT,
        "runners": CLI,
        "environment": DEVICE,
        "parameters": parameters(),
    }


def verify(d, git):
    check(
        d.keys() == {"context", "modes", "samples_ms"}
        and json.dumps(d["context"], sort_keys=True)
        == json.dumps(context(), sort_keys=True),
        "Changed HF CLI context",
    )
    if git:
        source = subprocess.check_output(
            [
                "git",
                "show",
                KERNEL + ":kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py",
            ],
            cwd=ROOT,
        )
        check(hashlib.sha256(source).hexdigest() == SCRIPT, "Changed benchmark source")
    modes = d["modes"]
    verify_modes(modes)
    check(d["samples_ms"].keys() == CLI.keys(), "Missing variants")
    for k, samples in d["samples_ms"].items():
        check(samples.keys() == modes.keys(), "Missing workloads")
        stats = {name: base.timers(row) for name, row in samples.items()}
        print(k, len(stats), "verified")
        for name in parameters():
            row = stats[name]
            print(
                name,
                round(1000 * row["ref_device"], 3),
                round(1000 * row["device"], 3),
                round(row["ref_device"] / row["device"], 3),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--output", type=Path, default=REPORT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.capture:
        d = collect(a.capture)
        verify(d, a.git)
        a.output.write_text(
            json.dumps(d, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
    verify(json.loads(a.output.read_text()), a.git)
