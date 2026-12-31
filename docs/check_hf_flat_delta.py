"""Audit graph replay of padded and compact DeltaNet outputs and final states."""

import argparse
import json
from pathlib import Path
from statistics import median

import check_hf_focus as cli
import check_hf_ragged_delta as previous
from hf_cli_suite import Suite, check

KERNEL = "a7da3b06d100db50fda5855d6db3a3dab410a291"
BENCHMARK = "bd17485a409977b51d1a7d468ca5f118e196b7252001ddc9ea07ad49efd3f60c"
REPORT = cli.REPORT.with_name("hf-flat-delta.json")
INPUTS = {
    "front4": {
        "input_sha256": "908cebafe6249794812df370bb3825dd6d9a1b8a549d6fa0ec10ed8ba1d15049",
        "reference_sha256": "99d4d984494d486222e7f69420b61831b67b45896c66a72cb59ef4a659b2b8af",
    },
    "mixed16": {
        "input_sha256": "30fc0e03e53e14959e6156574b94497f09c478a003c19679b6def4c8abe1d29a",
        "reference_sha256": "7f92c396a92f5cc8f04f9993f8e54a7574af85b7433d664bc05faa3039dbb6a3",
    },
    "mixed8": {
        "input_sha256": "1b222e9e67a368280ad5e4ceb625eba26a03de7c6f2bf75fbd6a091600fccc55",
        "reference_sha256": "d6b9f9c1a94de3c25f4188a8206db12d3fee91999fd9e4ddd5e89fdd8a0dc38b",
    },
    "one8": {
        "input_sha256": "153f16e03a58429beee0d713369ee2779ff8f6026a7619768f45fbcce0f3869a",
        "reference_sha256": "090836b3580e69d2c8bbb4bea93c768b088fce5c3c468e707cb4d6b4ccc7e855",
    },
    "two8": {
        "input_sha256": "6f2e6d37aff7339cd78cb7a2d8cbe11922f5ae5fb1388076a519ddc1f5d6d64b",
        "reference_sha256": "8e89fc46814df749faf1fa56ef0ac8e4d8317111d32eeffdb103c925b1010f3f",
    },
}
LENGTHS = {
    "front4": [75, 72, 50, 75],
    "mixed8": [75, 72, 50, 75, 46, 46, 69, 52],
    "one8": [33, 34, 39, 40, 45, 57, 63, 64],
    "two8": [65, 66, 95, 96, 97, 108, 120, 128],
    "mixed16": [33, 65, 64, 66, 95, 96, 97, 40, 34, 57, 108, 63, 120, 127, 45, 128],
}
PATHS = ("padded", "skip", "flat")


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"attention": BENCHMARK}}


def suites():
    check(
        previous.INPUTS == INPUTS and previous.LENGTHS == LENGTHS,
        "Changed live BF16 output, state or inputs",
    )
    params = {}
    check(INPUTS.keys() == LENGTHS.keys(), "Incomplete geometries")
    for field in ("input_sha256", "reference_sha256"):
        check(
            len({v[field] for v in INPUTS.values()}) == len(LENGTHS),
            "Missing distinct inputs",
        )
    for group, ns in LENGTHS.items():
        meta = INPUTS[group]
        check(
            set(meta) == {"input_sha256", "reference_sha256"}
            and all(len(bytes.fromhex(s)) == 32 for s in meta.values()),
            "Missing fingerprint",
        )
        for mode in PATHS:
            params["Qwen4RaggedDelta." + mode + "_" + group] = meta | {
                "rows": len(ns),
                "tokens": sum(ns),
                "chunks": sum((n + 63) // 64 for n in ns),
                "output_words": 4096 * sum(ns) + 524288 * len(ns),
            }
    return {
        "attention": Suite(
            "gb10-qwen4-attention",
            "",
            "",
            REPORT,
            KERNEL,
            BENCHMARK,
            {},
            dict.fromkeys(params, "cuda_graph"),
            params,
        )
    }


def verify(data, git):
    return cli.audit_rows(data, git, suites(), metadata(), 15)


def comparisons(data):
    results = {}
    for group in LENGTHS:
        matrix = []
        for run in cli.RUNS:
            rows = {r["workload"]: r for r in data["rows"][run]["attention"]}
            samples = [rows[m + "_" + group]["device_samples_ms"] for m in PATHS]
            matrix.append([1000 * sum(x) / len(x) for x in samples])
        baseline = [median(s) for s in zip(*matrix, strict=True)]
        summary = {}
        for i, j in ((0, 1), (1, 2), (0, 2)):
            ratios = [s[i] / s[j] for s in matrix]
            summary[f"{i}_to_{j}"] = {
                "speed": baseline[i] / baseline[j],
                "paired": ratios,
                "wins": sum(x > 1 for x in ratios),
            }
        results[group] = {"us": baseline, "paired": summary}
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--output", type=Path, default=REPORT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.capture:
        data = cli.gather(a.capture, suites(), metadata())
        verify(data, a.git)
        a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    data = json.loads(a.output.read_text())
    verify(data, a.git)
    print(json.dumps(comparisons(data), indent=2))


if __name__ == "__main__":
    main()
