"""Verify identical inputs, raw reference bits and timing modes for eight-key V panels."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from statistics import median

import check_hf_focus as cli
import check_hf_grouped_prefill as grouped
import check_hf_sparse as sparse
from hf_cli_suite import ROOT, Suite, check, read

sys.path.insert(0, str(Path(__file__).resolve().parent / "verify-clock"))
import check as clock

KERNEL = "e2032ff61c5a043d0adf923bd174704add37de78"
BENCHMARK = "af95957d73891ef9fcf8b3ae98a27ebe6cde22bc90eb44c046719164ec463fc7"
REPORT = cli.REPORT.with_name("hf-value-panels.json")
FAMILY = "Qwen4ValuePanels."
INPUTS = {
    "blocks": {
        "inputs_sha256": "c850e24adc065cddb732a145d694a201254a7dc8a4526135ba34951dafa6350b",
        "reference_sha256": "672370d39cfb6f66604fc52c226a9236caafbd1eaa2a0b3e92a446e92fcc30ed",
        "last_tile_negative_zeros": 0,
    },
    "p16676": {
        "inputs_sha256": "5bdf6c1ac59b5bfe6409c094be531220843acd49c9ada8a529675df1231d3dfc",
        "reference_sha256": "833d4d90490b99bef23cdbc5e535f8d89923a792b39b1d96ceebc9fc1b784513",
        "last_tile_negative_zeros": 0,
    },
    "p24576": {
        "inputs_sha256": "01f1617ef9eabcfbd7bd0c0440ccb5c7eee2f8de3791ea63c4d6729ea80eb97d",
        "reference_sha256": "36c63a7181437b518002fa2799c0559d6f4dd871fbc47003dc2ae9e6b1dfd8cc",
        "last_tile_negative_zeros": 0,
    },
    "p30719": {
        "inputs_sha256": "39577e8d3448198f1e40d9591d2331afd2217125dbf44fa11ecd77db39e1bf56",
        "reference_sha256": "67c1a1a57383030c3efeed06cdd937f6a591f507c76d4812f8e08f00eb548b49",
        "last_tile_negative_zeros": 0,
    },
    "p30720": {
        "inputs_sha256": "6b093764f60f134316a99da8c2a3b72d17cd607bde5f34d5a82779cecca8d043",
        "reference_sha256": "79986778b1d08b385d7b6f2b57956830724ca1ced4da41b0bf2ed25e3b4a8fef",
        "last_tile_negative_zeros": 0,
    },
    "p32257": {
        "inputs_sha256": "121bd8af40e578d214c7c12d94ca8cc45f65f7208b22c84b3a194ef30e286dbc",
        "reference_sha256": "389b2f62b10dbf6cf913b40f771a9112df2da2fe2bd9fdb58113f69f24d78d69",
        "last_tile_negative_zeros": 0,
    },
    "p32768": {
        "inputs_sha256": "fe14f4bbc7ff8ecb0b41d7be91e926c5fca1289460e2eb184bace6891b0fce76",
        "reference_sha256": "584ff080fc7d2c6357cf85700be7ac491f87f8a1c3e2396b018010015797f996",
        "last_tile_negative_zeros": 0,
    },
    "p8154": {
        "inputs_sha256": "b5cdc19e8f192fd175192f5e1304028f8fe481f9601eb398dce475f255034452",
        "reference_sha256": "154bde0884e1351017c3f851f7aad17f10ed6ab47c0c0255e2c85dc66802657c",
        "last_tile_negative_zeros": 0,
    },
    "random": {
        "inputs_sha256": "aea5c31b427aeb23681695927d4c4a67cf636b94eb858b397ef9b2b2dea68b1c",
        "reference_sha256": "c0481f30f36466e9187f59805f1b8f9c3380bb0951240249e9d3546846ba0792",
        "last_tile_negative_zeros": 0,
    },
    "tiny": {
        "inputs_sha256": "8df0edcfaf7be5be4b8490ae3041c00d75f124537e0784cdc3fe14600c93319f",
        "reference_sha256": "c72c432702e10535d9227f8b4d99afde6676c4f98e3f8487400b3f339dce1efe",
        "last_tile_negative_zeros": 132546,
    },
}
SIZES = {
    "tiny": 2176,
    "random": 4096,
    "blocks": 8185,
    "p8154": 8154,
    "p16676": 16676,
    "p24576": 24576,
    "p30719": 30719,
    "p30720": 30720,
    "p32257": 32257,
    "p32768": 32768,
}


def policies(shape):
    return ("bands", "bands8") if SIZES[shape] < 30720 else ("pairs", "pairs8")


def metadata():
    return {
        **cli.metadata(),
        "kernel": KERNEL,
        "benchmark": {"attention": BENCHMARK},
        "runners": {"focus": clock.RUNNERS["focused"], "bits": clock.RUNNERS["strict"]},
        "patches": {**cli.PATCH, "clock": clock.PATCH},
        "reference_timing": False,
        "graph_calls": 10,
        "iterations": 5,
        "warmup": 1,
    }


def suites():
    params = {}
    sizes = SIZES
    check(
        all(INPUTS[k] == v for k, v in grouped.INPUTS.items()),
        "Changed stratified reference",
    )
    for k, vals in sparse.REFERENCE.items():
        check(
            [
                INPUTS[k][f]
                for f in (
                    "inputs_sha256",
                    "reference_sha256",
                    "last_tile_negative_zeros",
                )
            ]
            == vals,
            "Changed control",
        )
    check(INPUTS.keys() == sizes.keys(), "Missing fixture")
    for k, n in sizes.items():
        hashes = INPUTS[k]
        check(
            set(hashes)
            == {"inputs_sha256", "reference_sha256", "last_tile_negative_zeros"},
            "Bad fingerprint",
        )
        for field in ("inputs_sha256", "reference_sha256"):
            check(len(bytes.fromhex(hashes[field])) == 32, "Bad digest")
        if k == "tiny":
            check(
                hashes["last_tile_negative_zeros"] == 132546,
                "Changed sign-of-zero check",
            )
        for mode in policies(k):
            params[FAMILY + k + "_" + mode] = {
                "tokens": n,
                "symbol": "attend_" + mode,
                **hashes,
            }
    check(
        len({v["inputs_sha256"] for v in INPUTS.values()}) == len(sizes), "Reused input"
    )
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


def capture(folder):
    data = {"metadata": metadata(), "rows": {}}
    for run in cli.RUNS:
        p = folder / run / "attention"
        check(
            (p / "ok").read_text().strip() == KERNEL
            and (p / "runner").read_text().strip()
            == metadata()["runners"][run.split("-")[0]],
            "Wrong build",
        )
        rows = read(p / "timing.jsonl")
        check(rows == read(p / "records.jsonl"), "Different JSONL")
        data["rows"][run] = {
            "attention": [{k: r[k] for k in sorted(clock.COLUMNS)} for r in rows]
        }
    return data


def verify(data, git):
    spec = suites()["attention"]
    check(
        set(data) == {"metadata", "rows"}
        and json.dumps(data["metadata"], sort_keys=True)
        == json.dumps(metadata(), sort_keys=True)
        and set(data["rows"]) == set(cli.RUNS),
        "Wrong runs",
    )
    for name, digest in metadata()["patches"].items():
        path = Path(__file__).with_name("benchmark-" + name + ".diff")
        check(
            hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Changed CLI patch"
        )
    if git:
        src = subprocess.check_output(
            [
                "git",
                "show",
                KERNEL + f":kernels/{spec.package}/benchmarks/benchmark.py",
            ],
            cwd=ROOT,
        )
        check(hashlib.sha256(src).hexdigest() == BENCHMARK, "Different kernel source")
    for batch in data["rows"].values():
        check(
            set(batch) == {"attention"}
            and len(batch["attention"]) == len(spec.params)
            and {FAMILY + r["workload"] for r in batch["attention"]}
            == set(spec.params),
            "Changed workloads",
        )
        for row in batch["attention"]:
            check(set(row) == clock.COLUMNS, "Wrong columns")
            name = row["workload"]
            expected = {
                **clock.DEVICES,
                "iterations": 5,
                "warmup": 1,
                "schema_version": 1,
                "benchmark": FAMILY.rstrip("."),
                "kernel_sha": KERNEL[:7],
                "benchmark_sha": BENCHMARK,
                "workload": name,
                "params": spec.params[FAMILY + name],
                "timing_mode": "cuda_graph",
            }
            check(
                json.dumps({k: row[k] for k in clock.IDENTITY}, sort_keys=True)
                == json.dumps(expected, sort_keys=True),
                "Different input or launch",
            )
            clock.metrics(row, True, 5)


def comparisons(data):
    """Only after verify. Median of four independent means, in ms per layer."""
    results = {}
    for shape in INPUTS:
        rows = []
        for run in cli.RUNS:
            records = {v["workload"]: v for v in data["rows"][run]["attention"]}
            a, b = (records[shape + "_" + policy] for policy in policies(shape))
            rows.append(
                [
                    sum(r[k]) / len(r[k])
                    for r, k in (
                        (a, "device_samples_ms"),
                        (b, "device_samples_ms"),
                    )
                ]
            )
        before, after = map(median, zip(*rows, strict=True))
        results[shape] = {
            "auto_ms": before,
            "values8_ms": after,
            "speedup": before / after,
            "wins": sum(x > y for x, y in rows),
            "paired_ratios": [x / y for x, y in rows],
        }
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--output", type=Path, default=REPORT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.capture:
        data = capture(a.capture)
        verify(data, a.git)
        a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    data = json.loads(a.output.read_text())
    verify(data, a.git)
    print(json.dumps(comparisons(data), indent=2))


if __name__ == "__main__":
    main()
