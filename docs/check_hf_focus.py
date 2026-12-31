"""Rebuild 12 matched pairs from the full HF suites and verify four local runs."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

from check_hf_lane_experts import spec as all_lowbit
from check_hf_shapes import columns
from check_hf_short_delta import spec as all_attention
from hf_cli_suite import ROOT, Suite, check, read

REPORT = ROOT / "reports/qwen4-gb10/gb10-01/hf-focus.json"
SOURCE = "8d5cd42b5e41fb35607737fe3f4a7df6df57f59b"
KERNEL = "0e6d4aa12a03aa534d20144df9fd3a4a3368c7d0"
RUNS = ("focus-a", "bits-a", "bits-b", "focus-b")
BENCHMARK = {
    "lowbit": "33025ccf849edbefe2edde2ecad35d78d6353388934f6779814714045fd474f9",
    "attention": "9e7e23346ba74d58189d0fc917c4c6aac74b1b99bbfbdd0da5f02fef6a170499",
}
PATCH = {
    "focus": "00833e574ca481a0a2ebf51e7b7cc2156e063a2a364cba295af06e63a1cc15d8",
    "bitwise": "a2e8d5ff1c0a08fba59414d9f6f6de0bdb6aaba2e2733f564f9b7a7800b58973",
}
RUNNER = {
    "bits": "0eec483ab0724995dc3ff5e51a72b9cfe640da7eaea12c0501a9a2918cbffaa3",
    "focus": "e4bb63bd5dea88949f8b7f34bc00456fed7aed582837a7e4f4ef8234e2a0e081",
}
CASES = {
    "lowbit": [
        ["AdaptiveLaneExperts", "up2", "up2_stream", "stream", True],
        ["AdaptiveLaneExperts", "down2", "down2_stream", "stream", True],
        ["AdaptiveLaneExperts", "up3", "up3_stream", "stream", True],
        ["AdaptiveLaneExperts", "down3", "down3_stream", "stream", True],
        ["SignedAttention", "joint128_interleaved", "joint128_quad", "quad", True],
        ["SignedAttention", "query128_interleaved", "query128_quad", "quad", True],
        ["SignedAttention", "output128_interleaved", "output128_quad", "quad", True],
    ],
    "attention": [
        ["Qwen4BatchDelta", "pair_tail_bits", "pair_tail_striped", "warps", 4],
        ["Qwen4BatchDelta", "eight_tail_bits", "eight_tail_striped", "warps", 4],
        ["Qwen4BatchDelta", "eight_long_bits", "eight_long_striped", "warps", 4],
        ["Qwen4BatchDelta", "five_final_bits", "five_final_striped", "warps", 4],
        ["Qwen4BatchDelta", "eight_final_bits", "eight_final_striped", "warps", 4],
    ],
}


def metadata():
    return {
        "kernel": KERNEL,
        "cli": SOURCE,
        "patches": PATCH,
        "runners": RUNNER,
        "order": list(RUNS),
        "benchmark": BENCHMARK,
    }


def suites():
    specs = {}
    for package, existing in (("lowbit", all_lowbit()), ("attention", all_attention())):
        params = {}
        for label, a, b, key, value in CASES[package]:
            name, child = label + "." + a, label + "." + b
            fixture = existing.params[name]
            check(
                (fixture.get(key) == 16 if key == "warps" else key not in fixture)
                and existing.modes[name] == "cuda_graph"
                and child not in existing.modes,
                "Unexpected reference",
            )
            params[name] = fixture
            params[child] = dict(fixture, **{key: value})
        check(len(params) == 2 * len(CASES[package]), "Duplicate selector")
        specs[package] = Suite(
            existing.package,
            "",
            "",
            REPORT,
            KERNEL,
            BENCHMARK[package],
            {},
            dict.fromkeys(params, "cuda_graph"),
            params,
        )
    return specs


def collect(folder):
    return gather(folder, suites(), metadata())


def gather(folder, specs, meta):
    rows = {}
    for run in RUNS:
        rows[run] = {}
        for key, spec in specs.items():
            src = folder / run / key
            check(
                (src / "ok").read_text().strip() == meta["kernel"]
                and (src / "runner").read_text().strip() == RUNNER[run.split("-")[0]],
                "Wrong runner",
            )
            records = read(src / "records.jsonl")
            check(records == read(src / "timing.jsonl"), "CLI and output differ")
            rows[run][key] = [{k: r[k] for k in sorted(columns(spec))} for r in records]
    return {"metadata": meta, "rows": rows}


def verify(data, git):
    return audit_rows(data, git, suites(), metadata(), 24)


def audit_rows(data, git, specs, meta, n):
    check(
        data.keys() == {"metadata", "rows"}
        and data["metadata"] == meta
        and data["rows"].keys() == set(RUNS),
        "Wrong experiments",
    )
    for name, digest in PATCH.items():
        path = Path(__file__).with_name("benchmark-" + name + ".diff")
        check(
            hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Changed CLI patch"
        )
    times = {}
    for key, spec in specs.items():
        if git:
            src = subprocess.check_output(
                [
                    "git",
                    "show",
                    meta["kernel"] + f":kernels/{spec.package}/benchmarks/benchmark.py",
                ],
                cwd=ROOT,
            )
            check(hashlib.sha256(src).hexdigest() == spec.benchmark, "Wrong build")
        for run in RUNS:
            table = data["rows"][run]
            check(table.keys() == specs.keys(), "Missing package")
            rows = table[key]
            check(all(r.keys() == columns(spec) for r in rows), "Unexpected field")
            results = spec.normalize(rows)
            for name, v in results.items():
                times.setdefault(name, []).append(median(v["device"]) * 1e3)
    check(
        len(times) == n and all(len(t) == 4 for t in times.values()),
        "Missing measurement",
    )
    return times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--output", type=Path, default=REPORT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.capture:
        data = collect(a.capture)
        verify(data, a.git)
        a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    times = verify(json.loads(a.output.read_text()), a.git)
    for pairs in CASES.values():
        for label, a, b, _, _ in pairs:
            previous, changed = (times[label + "." + key] for key in (a, b))
            print(
                label + "." + b,
                *(round(median(v), 3) for v in (previous, changed)),
                [round(x / y, 4) for x, y in zip(previous, changed, strict=True)],
            )


if __name__ == "__main__":
    main()
