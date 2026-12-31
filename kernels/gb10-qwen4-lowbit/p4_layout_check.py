"""Check the 54 CUDA Rust P4 projection scans and replay the exploratory split."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "reports/qwen4-gb10/gb10-01/p4-layouts"
HASH = "efa0e11a63512ea8350d86edba43f1103c744a38e64042fc9c55900974914aef"
SIZES = ((1, 1), (2, 1), (2, 2), (4, 1), (4, 2), (6, 1), (8, 1), (8, 4), (8, 8))
TAGS = tuple(f"{side}-{n}-{share}" for side in ("up", "down") for n, share in SIZES)
CONFIGS = [f"z{i:02d}w{w}" for i in range(24) for w in (1, 2, 4, 8)] + ["prod"]
LAYERS = (5, 23, 39)


def check(value, why):
    if not value:
        raise ValueError(why)


def table(data):
    check(
        set(data) == {f"{layer}-{key}" for layer in LAYERS for key in TAGS},
        "Wrong layer, operation or width",
    )
    outputs = 0
    stats = {}
    for layer in LAYERS:
        for tag in TAGS:
            op, n, s = tag.split("-")
            width, share = int(n), int(s)
            count = max(5, 128 // (8 * ((width + share - 1) // share)))
            z = data[f"{layer}-{tag}"]
            size = width * 8 * (1024 if op == "up" else 2048) * count
            check(
                z["count"] == count
                and z["elements"] == size
                and len(z["digest"]) == 64
                and all(h in "0123456789abcdef" for h in z["digest"]),
                "Unexpected reference",
            )
            outputs += size
            check(set(z["times"]) == set(z["med"]) == set(CONFIGS), "Missing variant")
            values = {}
            for key in CONFIGS:
                v = z["times"][key]
                check(
                    len(v) == 8
                    and all(
                        type(x) in (float, int) and math.isfinite(x) and x > 0
                        for x in v
                    )
                    and median(v) == z["med"][key],
                    "Invalid samples",
                )
                values[key] = median(v)
            stats[layer, tag] = values
    return stats, outputs


def summary(data):
    stats, outputs = table(data)

    def select(tags):
        return min(
            CONFIGS,
            key=lambda key: sum(
                stats[layer, t][key] for t in tags for layer in LAYERS[:2]
            ),
        )

    single = select(TAGS)
    chosen = {t: select((t,)) for t in TAGS}
    report = {
        "selected": single,
        "by_shape": chosen,
        "outputs": outputs,
        "comparisons": outputs * len(CONFIGS) * 2,
        "layers": {},
    }
    for layer in LAYERS:
        rows = []
        for t in TAGS:
            s = stats[layer, t]
            rows.append(
                {
                    "shape": t,
                    "base_us": s["prod"],
                    "common_us": s[single],
                    "per_shape_us": s[chosen[t]],
                    "best_us": min(s.values()),
                }
            )
        total = {
            k: sum(x[k] for x in rows)
            for k in ("base_us", "common_us", "per_shape_us", "best_us")
        }
        report["layers"][str(layer)] = {
            "cases": rows,
            "total": total,
            "gain_pct": {
                k: 100 * (total["base_us"] / v - 1)
                for k, v in total.items()
                if k != "base_us"
            },
            "faster": sum(x["per_shape_us"] < x["base_us"] for x in rows),
        }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--new",
        type=Path,
        help="Analyze a new run without comparing to the saved measurements",
    )
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.new and a.write:
        p.error("Do not overwrite the historical scan")
    raw = (a.new or OUT / "study.json").read_bytes()
    if not a.new:
        check(hashlib.sha256(raw).hexdigest() == HASH, "Different pilot trace")
    d = summary(json.loads(raw))
    if not a.new:
        path = OUT / "summary.json"
        text = json.dumps(d, sort_keys=True, indent=2, allow_nan=False) + "\n"
        if a.write:
            path.write_text(text)
        check(text == path.read_text(), "Different split summary")
    print(d["comparisons"], "BF16 words compared across direct calls and graph replays")
    print(d["selected"], d["layers"]["39"]["faster"], d["layers"]["39"]["gain_pct"])


if __name__ == "__main__":
    main()
