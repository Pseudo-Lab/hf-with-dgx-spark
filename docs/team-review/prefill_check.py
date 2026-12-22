"""Recompute PR #5 from CSV on CPU. No model loading or timing."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def compare(root):
    source = root / "reports/qwen35-gdn-gb10"
    times = read(source / "timings.csv")
    output = read(source / "prefill.csv")
    checks = read(source / "logit_checks.csv")
    lengths = (512, 2048, 8192)
    runs = (
        ("without-atlas-1", "hub_fla"),
        ("atlas-1", "atlas"),
        ("atlas-2", "atlas"),
        ("without-atlas-2", "hub_fla"),
    )
    require((len(times), len(output), len(checks)) == (60, 3, 6), "Incomplete data")
    for n in lengths:
        [summary] = [r for r in output if int(r["input_tokens"]) == n]
        medians = {}
        for i, (name, mode) in enumerate(runs, 1):
            rows = [
                r for r in times if r["run_id"] == name and int(r["input_tokens"]) == n
            ]
            rev = summary[
                "baseline_revision" if mode == "atlas" else "candidate_revision"
            ]
            require(
                sorted(int(r["repeat"]) for r in rows) == [1, 2, 3, 4, 5]
                and all(
                    int(r["run_order"]) == i
                    and r["path"] == mode
                    and r["kernel_revision"] == rev
                    and r["experiment_id"] == summary["experiment_id"]
                    for r in rows
                ),
                "Bad repetition, order or revision",
            )
            values = [float(r["latency_ms"]) for r in rows]
            require(all(math.isfinite(x) and x > 0 for x in values), "Invalid time")
            medians[name] = median(values)
        a = [medians[f"atlas-{i}"] for i in (1, 2)]
        b = [medians[f"without-atlas-{i}"] for i in (1, 2)]
        reduction = 100 * (1 - mean(b) / mean(a))
        for field, value, digits in (
            ("baseline_ms", mean(a), 2),
            ("candidate_ms", mean(b), 2),
            ("latency_reduction_pct", reduction, 1),
            ("pair_1_pct", 100 * (1 - b[0] / a[0]), 1),
            ("pair_2_pct", 100 * (1 - b[1] / a[1]), 1),
        ):
            require(
                round(value, digits) == float(summary[field]), f"{n} {field} differs"
            )
        for i in (1, 2):
            [row] = [
                r
                for r in checks
                if int(r["seq"]) == n
                and r["a"] == f"atlas-{i}"
                and r["b"] == f"without-atlas-{i}"
            ]
            require(
                row["top1_same"] == "True"
                and int(row["topk_overlap"]) == int(row["topk"]) == 20
                and 0 < float(row["max_abs_logit_diff"]) < math.inf,
                "Unexpected top-k or logit comparison",
            )
        print(f"{n} tokens   {mean(a):.2f} to {mean(b):.2f} ms   {reduction:.1f}%")
    print(
        "All 6 checks agree on top-1 and top-20 membership. All 6 have logit differences."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    compare(p.parse_args().checkout.resolve(strict=True))
