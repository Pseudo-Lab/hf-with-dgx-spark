"""Compare two layouts of the complete vocabulary projection through the HF CLI."""

import argparse
import json
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import Suite, check

KERNEL = "21517e33100dcafdff125e501de0bc39569875b1"
BENCHMARK = "5a42ac03fe2eece97ea64fdc82050e132901e6803c97426360baa937dd28d3c6"
REPORT = cli.REPORT.with_name("hf-vocab-panel.json")
FAMILY = "Qwen4VocabPanel."
INPUTS = {
    "lossless": {
        "inputs_sha256": "fbe4570a19e96ca76f78074e30021d9611d6ab17b6eeb2dc2d0d9ac78816d2dd",
        "reference_sha256": "bbcd533996064a6b548e74e734d4f7c34a714157089a500ba265bc131ab19838",
    },
    "w4": {
        "inputs_sha256": "a65063766cbe9cd4d0daa215791815fad7897461d89a74a3c7db3bca79545896",
        "reference_sha256": "538f80cc97d048f66ee667d5361cb0904a1230d32e0b7f82b9d0132aba8a522f",
    },
}
POLICIES = ("packed", "prepared")


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


def suites():
    params = {}
    for name in ("lossless", "w4"):
        for policy in POLICIES:
            params[FAMILY + name + "_" + policy] = {
                "profile": name,
                "prepared": policy == "prepared",
                "positions": 128,
                "input_width": 2048,
                "output_width": 248320,
                "prepared_bytes": 248320 * 2048 * 2,
                **INPUTS[name],
            }
    check(
        len(INPUTS) == len({v["inputs_sha256"] for v in INPUTS.values()}) == 2,
        "Reused input",
    )
    return {
        "lowbit": Suite(
            "gb10-qwen4-lowbit",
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
    return cli.audit_rows(data, git, suites(), metadata(), 4)


def comparisons(data):
    """Median of four process means. Each mean includes 25 complete launches."""
    results = {}
    for key in INPUTS:
        rows = []
        for run in cli.RUNS:
            records = {v["workload"]: v for v in data["rows"][run]["lowbit"]}
            series = [
                records[key + "_" + impl]["device_samples_ms"] for impl in POLICIES
            ]
            rows.append([sum(samples) / len(samples) for samples in series])
        a, b = map(median, zip(*rows, strict=True))
        results[key] = {
            "packed_ms": a,
            "prepared_ms": b,
            "ratio": a / b,
            "wins": sum(t < u for u, t in rows),
            "paired": [u / t for u, t in rows],
        }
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
