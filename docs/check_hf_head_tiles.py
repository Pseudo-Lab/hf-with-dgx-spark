"""Validate joint prompt projections and compare pairwise device timings."""

import argparse
import json
from pathlib import Path
from statistics import median

import check_hf_focus as cli
from hf_cli_suite import Suite, check

KERNEL = "65df0b9649d7e368cc73b2fecd997fc52fe133b5"
BENCHMARK = "aa8e0523b883b3da6a9fb22997c5af5e361cece1ec507b187e9c3e55dbc69f38"
REPORT = cli.REPORT.with_name("hf-head-tiles.json")
INPUTS = {
    "p16676": {
        "input_sha256": "4807838b612e1ed90ece57921f2466ab972df509b250c2bac5ce4aca523358b2",
        "reference_sha256": "682c67f08d1f5cdd4104357d848f75d3f0a275e6c3df9b52bea5d9be635a9796",
    },
    "p32257": {
        "input_sha256": "84e0977901a45494df0359cfd59a0343a17ee5969d9f6c29dc1bc42066936213",
        "reference_sha256": "3fe46c1b419a42e1a36328329d195944df708844d4844eb508ac7b8df7b698c2",
    },
    "p32768": {
        "input_sha256": "b1d624d2d580860caeeebc8377b3acbf0fc4bbf32e8cee1be48f0fb0259363c7",
        "reference_sha256": "17b1abbbf64060cda7fdbbba7baec21f25c5ce54a0f9ba49c523d08de1bcafd3",
    },
    "p6145": {
        "input_sha256": "fbc418a23c8adc97fd8050ab35003ec83fed7ee97174d8d05468f86d1b594dbf",
        "reference_sha256": "71d0783fa7fc5ba255ad63dd476366c7507b9efa1ef0a02e1a983cecc7db5e67",
    },
    "p8192": {
        "input_sha256": "62c5de1062155087e666618d26e4cfa2d1980d8223fe2593314b43b69ac16003",
        "reference_sha256": "491acb836a0c4eca66225c0e624dc002b030c91535e2f53dcea0a07a8930a644",
    },
    "p8195": {
        "input_sha256": "9b3796183f88203096eecd555d82777d9a89c739a3076cbf7892f1373abc49ce",
        "reference_sha256": "a43d7794426f97b00117e3c39fb20f797c3f942e6c2ec31fa511c5eaeef7eee7",
    },
}
SHAPES = {f"p{n}": n for n in (6145, 8192, 8195, 16676, 32257, 32768)}
PATHS = {
    "rows32": "prompt_heads",
    "rows64": "prompt_heads_rows64",
    "panels64": "prompt_heads_panels64",
    "repack": "prompt_heads_panels64",
}


def metadata():
    return {**cli.metadata(), "kernel": KERNEL, "benchmark": {"lowbit": BENCHMARK}}


def suites():
    params = {}
    check(INPUTS.keys() == SHAPES.keys(), "Missing lengths")
    for field in ("input_sha256", "reference_sha256"):
        check(
            len({v[field] for v in INPUTS.values()}) == len(SHAPES),
            "Repeated test identity",
        )
    for group, n in SHAPES.items():
        meta = INPUTS[group]
        check(
            set(meta) == {"input_sha256", "reference_sha256"}
            and all(len(bytes.fromhex(s)) == 32 for s in meta.values()),
            "Missing fingerprint",
        )
        for mode, symbol in PATHS.items():
            params[f"Qwen4PromptHeads.{group}_{mode}"] = meta | {
                "mode": mode,
                "symbol": symbol,
                "tokens": n,
                "output_elements": 260 * n,
                "panel_bytes": 4194304 if mode == "panels64" else 0,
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
    return cli.audit_rows(data, git, suites(), metadata(), 24)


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
            ratios = [x / y for x, y in zip(times["rows32"], times[m], strict=True)]
            summary[m] = {
                "speed": us["rows32"] / us[m],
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
