"""Verify identical inputs, raw reference bits and timing modes for both DeltaNet scan orders."""

import argparse
import json
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import Suite, check

KERNEL = "043f89d1e3287999593c1d9db11ccad7896ce435"
BENCHMARK = "2aa9aa0d0a14e6253f2d522e96eaddfe9aef377a9b2cfcf7f7a8b0f90387e10f"
REPORT = cli.REPORT.with_name("hf-head-scan.json")
FAMILY = "Qwen4DeltaHeadOrder."
INPUTS = {
    "p1025": {
        "inputs_sha256": "b8d5656b537c16d4502f79ac8cd4d4e798e66c97983c08f9ff1ca5cb84e0f35b",
        "reference_sha256": "031ee2b17070fa98693cf587744f3552409b56fa27205658cbd2bbab42f0511a",
        "state_sha256": "b6169dfc909aaac7c5e20c6b85031074b742c45f6e570b0b5ca8d8aa80f05dc7",
    },
    "p16676": {
        "inputs_sha256": "2bd4947535c02076c9e866ab7fb997edf92869ff6c3e04c4fc6e916eaf0a441b",
        "reference_sha256": "62fc6aeca0c598e4b9a0da3d444e95961ab65ae1cc7bddd27d7dc3a6687c6020",
        "state_sha256": "2262a3e5ad24cc40f8b58df8aeaa29219f199d02e192877a934be5795537c601",
    },
    "p256": {
        "inputs_sha256": "6d5f0cad1e110850e9abecad1bdb85bb72389be064a26f896038e59b24a208a9",
        "reference_sha256": "8adfe0fae56d9dd87a0592d5ab50b65057b0bc8325a2f650a6437705ebdf3e14",
        "state_sha256": "dfe0ff7540254d7b970b02c0c8cd34765b3d8171feeb0badc0ca6dcf44f4c0e7",
    },
    "p32257": {
        "inputs_sha256": "9cda949c08dc2dc855979cc6da4c644f0c06657531b92f392a3f853c04f1f6b5",
        "reference_sha256": "35aa8087e5c5f6a8990bac3fd6d2ee3e38280909e8f9c48eb9639918eea47ba3",
        "state_sha256": "329c2060d28f025744f7f09a6b8d2be185bca82bc286bdc4c279762d84ba8402",
    },
    "p8154": {
        "inputs_sha256": "9895873b6b86f8a47b3ea9748d4596e41bc7ce32ced688d10f03bfdccb93937f",
        "reference_sha256": "d600d3e02efe0a727139c35d77ee819777a2a72e637f67bea7d5a1167a2d1300",
        "state_sha256": "a4e9110039567fb403afa1211ce22a451af2150342e3cd57a277b50dd3ecaa8e",
    },
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"attention": BENCHMARK}}


def suites():
    params = {}
    sizes = {
        "p256": 256,
        "p1025": 1025,
        "p8154": 8154,
        "p16676": 16676,
        "p32257": 32257,
    }
    check(INPUTS.keys() == sizes.keys(), "Missing fixture")
    for k, n in sizes.items():
        hashes = INPUTS[k]
        check(
            set(hashes) == {"inputs_sha256", "reference_sha256", "state_sha256"},
            "Bad fingerprint",
        )
        for field in ("inputs_sha256", "reference_sha256", "state_sha256"):
            check(len(bytes.fromhex(hashes[field])) == 32, "Bad digest")
        for mode in ("slice", "heads"):
            params[FAMILY + k + "_" + mode] = {
                "tokens": n,
                "symbol": "delta_scan_heads" if mode == "heads" else "delta_scan",
                **hashes,
            }
    check(len({v["inputs_sha256"] for v in INPUTS.values()}) == 5, "Reused input")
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
    return cli.audit_rows(data, git, suites(), metadata(), 10)


def comparisons(data):
    """Only after verify. Median of four independent means, in ms per layer."""
    results = {}
    for shape in INPUTS:
        rows = []
        for run in cli.RUNS:
            records = {v["workload"]: v for v in data["rows"][run]["attention"]}
            a, b = (records[shape + "_" + policy] for policy in ("slice", "heads"))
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
            "slice_ms": before,
            "heads_ms": after,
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
