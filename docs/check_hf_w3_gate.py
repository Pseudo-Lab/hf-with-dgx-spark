"""Validate bitwise cyclic W3 gates and compare pairwise device timings."""

import argparse
import json
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import Suite, check

KERNEL = "0e0fd8db12655821043698322598b5f8013f0df0"
BENCHMARK = "02cf7960ac0c8ee376033a18c211de00e81fc9304872796aa1e6ef8206399075"
REPORT = cli.REPORT.with_name("hf-w3-gate.json")
INPUTS = {
    "common_n16": {
        "input_sha256": "31ed4ec3f0ad3a003fb271406743930caf07fb678b5df1d25e44296c3d2ca7de",
        "reference_sha256": "082460b75919ca044e3b4f89074ec0f8f55849b0709f89abf576e5ebed95d9db",
    },
    "common_n2": {
        "input_sha256": "c00dad72e40564ed43b3399a4b66c78d56a0ee4c64947f5f1f3d5f4bb4350d57",
        "reference_sha256": "82b94d321ccf31793e12e69a79a7c9b75f93b173d03793153534a8fb5f1f2ffc",
    },
    "common_n4": {
        "input_sha256": "bcbfe8f05e779bab3af90fa0123092ce5f8fbb9c070f8e25ebbb74d8fe5a2c64",
        "reference_sha256": "93ff860d3f5b5e90469daa63f3ee28f899ab30755b1eb6cce2be0b4d5cc8a02e",
    },
    "common_n8": {
        "input_sha256": "20a936567ea19c0f5b158e77e2ec5acb721b09a997931c1ded108dcf6ba3dba5",
        "reference_sha256": "9e8a88cb7433f1e6e9740a1b35f7351c55435f24165752d42263091b7a6b78e4",
    },
    "spread_n16": {
        "input_sha256": "e6cd9ba0bfd8a1ff3c81b8c9ac70db21fc5e68a7ab33837c326edcded6d98815",
        "reference_sha256": "759672cb10f45ed844571c1767d2e6c43f9107fe6a35ae4e974d1ed125448c25",
    },
    "spread_n2": {
        "input_sha256": "4f2972902e308e2c40e0e373af067535cd7475c86a942b5d1ff0739c8c7d3481",
        "reference_sha256": "539be60c704509fdf704ef717adf418f58b9908af8ab613d4ab01d5327722138",
    },
    "spread_n4": {
        "input_sha256": "d5488691b492f55483ac359ba95efb276eff0d28ba728f9509866ff478140070",
        "reference_sha256": "10c77b743a4e3777a9daf2027a384b2df456cd374dffaae52c1725f82759399c",
    },
    "spread_n8": {
        "input_sha256": "53fc6cfb58ce1c0d5e9f40876d57b562fa8db0aa1de55df641e7ba7b46d10e0b",
        "reference_sha256": "76fb847a996266cf202ce84e4a1c4c1e7c0f49363a46ee259d19a93012bd2149",
    },
}
SHAPES = {f"{p}_n{n}": (p, n) for n in (2, 4, 8, 16) for p in ("common", "spread")}
PATHS = {"split": ("split", 4)} | {
    f"{m}{w}": (m, w) for m in ("serial", "shared", "twin") for w in (2, 4, 8)
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


def suites():
    params = {}
    check(INPUTS.keys() == SHAPES.keys(), "Incomplete W3 shapes")
    for field in ("input_sha256", "reference_sha256"):
        check(
            len({v[field] for v in INPUTS.values()}) == len(SHAPES),
            "Repeated test identity",
        )
    for group, (pattern, n) in SHAPES.items():
        meta = INPUTS[group]
        check(
            set(meta) == {"input_sha256", "reference_sha256"}
            and all(len(bytes.fromhex(s)) == 32 for s in meta.values()),
            "Missing fingerprint",
        )
        for k, (mode, w) in PATHS.items():
            params[f"Qwen4W3Gate.{group}_{k}"] = meta | {
                "pattern": pattern,
                "tokens": n,
                "mode": mode,
                "warps": w,
                "experts": 8 if pattern == "common" else n * 8,
                "output_elements": 4096 * n,
                "layout": "narrow" if n <= 8 else "vectors",
            }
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
    return cli.audit_rows(data, git, suites(), metadata(), 80)


def comparisons(data):
    results = {}
    rows = [
        {r["workload"]: r["device_samples_ms"] for r in data["rows"][run]["lowbit"]}
        for run in cli.RUNS
    ]

    def mean_us(x):
        return 1000 * sum(x) / len(x)

    for group in SHAPES:
        times = {k: [mean_us(row[group + "_" + k]) for row in rows] for k in PATHS}
        us = {k: median(points) for k, points in times.items()}
        summary = {}
        for m in list(PATHS)[1:]:
            ratios = [x / y for x, y in zip(times["split"], times[m], strict=True)]
            summary[m] = {
                "speed": us["split"] / us[m],
                "paired": ratios,
                "wins": sum(t > 1 for t in ratios),
            }
        results[group] = {"us": us, "paired": summary, "fastest": min(us, key=us.get)}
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
