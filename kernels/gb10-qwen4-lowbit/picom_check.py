"""Recalculate Picom's four single-Spark suites using only their numeric fields."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean, median

REV = "dc9db1e97b090a755868971b3a73b1986a5faaed"
FILES = {
    "results/raw/spark_baseline_suite.log": "d0393795b5a6811a03915c1984b2f76b8612869d4b559551905427f276da37a5",
    "results/raw/spark_p6_mega_only_bf16kv_suite.log": "f9edd1f14dd6db670734266136a02b92c98be12afc89b8e4ed8a00417c898dd7",
    "results/raw/spark_p6_mega_only_fp4kv_suite.log": "1a7a8d95de481dd0db34aa555d03e6dcfbd12b9eabd4eb56b8e617db1ae4cdf6",
    "results/raw/spark_p6_mega_only_fp8kv_suite.log": "6be03543060088a33597a941555279dfa09c661d28d4271217ead21b7a7cb082",
    "results/summary.json": "03fa3fa636390272864ab4e542bda9f0c615708d04588425d83cf96d154a9ba0",
}
OUT = Path(__file__).resolve().parents[2] / "reports/qwen4-gb10/gb10-01/picom.json"
MODES = ("baseline", "bf16", "fp8", "fp4")
TASKS = [
    "code_py",
    "code_rs",
    "math_shop",
    "math_train",
    "prose_gpu",
    "prose_um",
    "struct_table",
    "struct_plan",
    "narr_lighthouse",
    "narr_market",
    "json_order",
    "json_meeting",
    "chat_short",
    "chat_summary",
    "tool_weather",
    "tool_flights",
]
CATEGORIES = [
    "CODE",
    "MATH",
    "PROSE",
    "STRUCTURED",
    "NARRATIVE",
    "JSON",
    "CHAT",
    "TOOL",
]
PUBLISHED = (94.72, 168.02, 166.99, 164.72)
DIGEST = "8e5446f1216de5a32cd989fde388e36465b3b2a20a508093568a53d0342e987d"


def require(cond):
    if not cond:
        raise ValueError("Unexpected public suite, inputs or rates")


def read(root, path):
    data = (root / path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == FILES[path])
    return data.decode()


def extract(root):
    summary = json.loads(read(root, "results/summary.json"))
    rows = {}
    for i, (mode, spec) in enumerate(
        zip(MODES, summary["headline"][:1] + summary["kv_modes"], strict=True)
    ):
        text = read(root, spec["source"])
        rates = []
        for key, cat, ttft, dec, n, p in re.findall(
            r"(?m)^(\w+)\s+(\w+)\s+ttft=(\S+) dec=(\S+) tpr=None n=(\S+) pass=(\S+)",
            text,
        ):
            require(
                key == TASKS[len(rates)]
                and cat == CATEGORIES[len(rates) // 2]
                and p == "True"
            )
            rates.append(
                [
                    round(float(ttft) * 1000, 6),
                    None if dec == "None" else round(float(dec), 6),
                    float(n),
                ]
            )
        require(
            len(rates) == 16
            and spec["suite"] == PUBLISHED[i]
            and spec["pass"] == "16/16"
        )
        rows[mode] = rates
    return {
        "revision": REV,
        "columns": ["ttft_ms", "decode_tps", "output_tokens"],
        "tasks": TASKS,
        "rows": rows,
    }


def fingerprint(src):
    return hashlib.sha256(
        json.dumps(src, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def analyze(rows):
    require(set(rows) == set(MODES))
    result = {}
    for mode, want in zip(MODES, PUBLISHED, strict=True):
        data = rows[mode]
        require(len(data) == 16)
        for i, (ttft, decode, n) in enumerate(data):
            values = [ttft, n] if i >= 14 else [ttft, decode, n]
            require(
                (decode is None) == (i >= 14)
                and all(
                    type(v) in (int, float) and math.isfinite(v) and v > 0
                    for v in values
                )
                and (2 * n) % 1 == 0
            )
        rates = [r[1] for r in data[:14]]
        require(abs(want - mean(rates)) < 0.005)
        result[mode] = {
            "mean": mean(rates),
            "median": median(rates),
            "median_ttft_ms": median(t for t, _, _ in data[:14]),
            "categories": {
                k: mean(rates[2 * j : 2 * j + 2]) for j, k in enumerate(CATEGORIES[:-1])
            },
            "wins_vs_baseline": sum(
                v > before[1]
                for v, before in zip(rates, rows["baseline"][:14], strict=True)
            ),
            "different_lengths_vs_baseline": sum(
                a[2] != b[2]
                for a, b in zip(data[:14], rows["baseline"][:14], strict=True)
            ),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        help="Local checkout of picom-codenv/qwen4-35b-dgx-spark-sglang",
    )
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.write:
        require(a.source is not None)
        raw = extract(a.source)
        require(fingerprint(raw) == DIGEST)
        a.out.write_text(
            json.dumps(
                raw | {"summary": analyze(raw["rows"])}, indent=2, allow_nan=False
            )
            + "\n"
        )
    d = json.loads(a.out.read_text())
    expected = d.pop("summary")
    require(fingerprint(d) == DIGEST and analyze(d["rows"]) == expected)
    if a.source:
        require(extract(a.source) == d)
    for mode, t in expected.items():
        print(mode, round(t["mean"], 3), round(t["median"], 3), t["wins_vs_baseline"])


if __name__ == "__main__":
    main()
