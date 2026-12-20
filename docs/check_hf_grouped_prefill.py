"""Verify identical inputs, raw reference bits and timing modes for grouped QSA."""

import argparse
import json
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import Suite, check

KERNEL = "acd72d0763e994f4b75a6c64027ac908e19d1cdd"
BENCHMARK = "8a834009e308124ba22bb9a7a8300c6cc0216de72c631bceeb2dd28f91f11f12"
REPORT = cli.REPORT.with_name("hf-grouped-prefill.json")
FAMILY = "Qwen4GroupedPrefill."
INPUTS = {
    "p16676": {
        "inputs_sha256": "5bdf6c1ac59b5bfe6409c094be531220843acd49c9ada8a529675df1231d3dfc",
        "reference_sha256": "833d4d90490b99bef23cdbc5e535f8d89923a792b39b1d96ceebc9fc1b784513",
        "last_tile_negative_zeros": 0,
    },
    "p32257": {
        "inputs_sha256": "121bd8af40e578d214c7c12d94ca8cc45f65f7208b22c84b3a194ef30e286dbc",
        "reference_sha256": "389b2f62b10dbf6cf913b40f771a9112df2da2fe2bd9fdb58113f69f24d78d69",
        "last_tile_negative_zeros": 0,
    },
    "p8154": {
        "inputs_sha256": "b5cdc19e8f192fd175192f5e1304028f8fe481f9601eb398dce475f255034452",
        "reference_sha256": "154bde0884e1351017c3f851f7aad17f10ed6ab47c0c0255e2c85dc66802657c",
        "last_tile_negative_zeros": 0,
    },
    "tiny": {
        "inputs_sha256": "8df0edcfaf7be5be4b8490ae3041c00d75f124537e0784cdc3fe14600c93319f",
        "reference_sha256": "c72c432702e10535d9227f8b4d99afde6676c4f98e3f8487400b3f339dce1efe",
        "last_tile_negative_zeros": 132546,
    },
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"attention": BENCHMARK}}


def suites():
    params = {}
    sizes = {"tiny": 2176, "p8154": 8154, "p16676": 16676, "p32257": 32257}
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
        for mode in ("sparse", "grouped"):
            params[FAMILY + k + "_" + mode] = {
                "tokens": n,
                "symbol": "attend_" + mode,
                **hashes,
            }
    check(len({v["inputs_sha256"] for v in INPUTS.values()}) == 4, "Reused input")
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
    return cli.audit_rows(data, git, suites(), metadata(), 8)


def comparisons(data):
    """Only after verify. Median of four independent means, in ms per layer."""
    results = {}
    for shape in INPUTS:
        rows = []
        for run in cli.RUNS:
            records = {v["workload"]: v for v in data["rows"][run]["attention"]}
            a, b = (records[shape + "_" + policy] for policy in ("sparse", "grouped"))
            rows.append(
                [
                    sum(r[k]) / len(r[k])
                    for r, k in (
                        (a, "device_samples_ms"),
                        (b, "device_samples_ms"),
                        (b, "ref_device_samples_ms"),
                    )
                ]
            )
        before, after, ref = map(median, zip(*rows, strict=True))
        results[shape] = {
            "sparse_ms": before,
            "grouped_ms": after,
            "reference_ms": ref,
            "speedup": before / after,
            "reference_ratio": ref / after,
            "wins": sum(x > y for x, y, _ in rows),
            "paired_ratios": [x / y for x, y, _ in rows],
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
