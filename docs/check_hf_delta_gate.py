"""Validate exact DeltaNet coefficients and compare pairwise device timings."""

import argparse
import json
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import Suite, check

KERNEL = "5a483efe9c51257aa08539a1886c4ef96172b232"
BENCHMARK = "a7b86e7b6c26ff28b2c24c46dbaa6f69fa7c63c9766de80670870cc95d54a843"
REPORT = cli.REPORT.with_name("hf-delta-gate.json")
INPUTS = {
    "end": {
        "input_sha256": "88f52146fd7b682de19f62b2fdda5bb3f1c1e866ac1aa04d758b8e30a86735b7",
        "reference_sha256": "ec2643eb60be5e3eb4af07043ccc2506df891f162ee975151af81a084a0c6991",
    },
    "full": {
        "input_sha256": "83ad43365f2db50faf3ad7e9e4446c18a11ff7d12c063aea822aec31e74e376f",
        "reference_sha256": "37076714428886735a1db2c01b7528cc3e569249e3b661896860b3455e384893",
    },
    "middle": {
        "input_sha256": "038647c238ec8cd137317fda99bf1fafcb47cde9ce10ecfc21b5eb5e1dc6f33f",
        "reference_sha256": "c36ec5414bc06c8adba8bda358f842770697852ffe0059b4e0e1d0cce541502b",
    },
    "mixed16": {
        "input_sha256": "923d25dad48cc4f668b02e206c39c370c4840b525990d7c9b79403f4fa689757",
        "reference_sha256": "8f65cf12380ada37f2d06b7da4d5d56e40766ec19362f085e7e9a0f386b81fff",
    },
    "mixed4": {
        "input_sha256": "89d16d790b36f117d6636da14532ffe6bf75ece0bc82e1643c4d2db009d26278",
        "reference_sha256": "0c94a7bb3b3c19d97b91cf6992da0b1e8e724eefe70d2883dcf397719e33fac4",
    },
    "mixed8": {
        "input_sha256": "547441712e34f26026086254511a408c10de5620c0b0a537596171138e11f618",
        "reference_sha256": "192d973229a3b9c4bb26de080ddf85116f8c0fe8266c0d7a9506ffd0673b70e6",
    },
    "start": {
        "input_sha256": "264b34f7345c27839b430e7e1bfb964fa46732d84af73c89b6c5a76965fd9b6f",
        "reference_sha256": "583f2ab3805055aed6e38ff3358540208539e2e430b0645ddee0a9bf43c55b73",
    },
    "switch": {
        "input_sha256": "0a7c8a5101118e899ce273d93064a6b56e05ae3de8465e5eddd4d55a75b07af9",
        "reference_sha256": "c589fad1ed2d2c0fc8f09bb94ba312a1728a960096e5f1291f9435589ed2a6ef",
    },
    "tail": {
        "input_sha256": "5801de0556228706a2c65367c3242aabcf40084b58cf845860b23d8b47c4de6f",
        "reference_sha256": "0bde2755779feb82872a558240d9312e32e432f2fa808b99173534474bf62106",
    },
}
SHAPES = {
    "start": [33, 34, 47, 48],
    "switch": [49, 50, 51, 52, 61, 62, 63, 64],
    "middle": [65, 66, 80, 81, 96, 97, 113, 114],
    "tail": [115, 116, 117, 118, 119, 120, 115, 120],
    "end": [121, 122, 123, 124, 125, 126, 127, 128],
    "mixed4": [33, 61, 115, 128],
    "mixed8": [33, 48, 49, 64, 65, 114, 115, 121],
    "mixed16": [33, 40, 48, 49, 61, 64, 65, 80, 96, 113, 114, 115, 116, 120, 121, 128],
    "full": [
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
        128,
    ],
}
PATHS = ["native", "gate", "rates", "decay"]


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


def suites():
    params = {}
    check(INPUTS.keys() == SHAPES.keys(), "Incomplete prompt lengths")
    for field in ("input_sha256", "reference_sha256"):
        check(
            len({v[field] for v in INPUTS.values()}) == len(SHAPES),
            "Repeated test identity",
        )
    for group, sizes in SHAPES.items():
        n = sum(sizes)
        meta = INPUTS[group]
        check(
            set(meta) == {"input_sha256", "reference_sha256"}
            and all(len(bytes.fromhex(s)) == 32 for s in meta.values()),
            "Missing fingerprint",
        )
        for mode in PATHS:
            params[f"Qwen4DeltaGate.{group}_{mode}"] = meta | {
                "lengths": sizes,
                "tokens": n,
                "mode": mode,
                "output_bytes": 192 * n,
                "work_items": sum(
                    (1 if t >= 115 else 2) * ((t + 15) // 16) for t in sizes
                ),
                "lookup_bytes": {"rates": 8519680, "decay": 1441792}.get(mode, 0),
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
    return cli.audit_rows(data, git, suites(), metadata(), 36)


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
            ratios = [x / y for x, y in zip(times["native"], times[m], strict=True)]
            summary[m] = {
                "speed": us["native"] / us[m],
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
