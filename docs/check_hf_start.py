"""Check or refresh the offline calculator against the audited HF Spark records."""

import argparse
import json
from pathlib import Path
from statistics import mean

import check_hf_wide as wide

PAGE = Path(__file__).resolve().parents[1] / "reports/qwen4-gb10/spark-start.html"
MARK = '<script id="samples" type="application/json">'


def payload(folder):
    data = {}
    for mode in ("bf16", "w3-shared"):
        arms = {"base": [], "wide": []}
        for i, arm in enumerate(wide.ORDER):
            row = wide.ev.read(folder / wide.filename(mode, i))
            wide.ev.check(
                row["verified"]
                == wide.ev.fingerprint(
                    {k: v for k, v in row.items() if k != "verified"}
                )
                and (row["arm"], row["index"], row["mode"]) == (arm, i, mode)
                and [r["key"] for r in row["timings"]] == list(wide.SAMPLES),
                "Wrong input",
            )
            runs = {}
            for k in wide.CASES:
                warm = [x["total_ns"] for x in row["timings"] if x["key"] == k]
                wide.ev.check(
                    len(warm) == 2 and all(type(ns) is int and ns > 0 for ns in warm),
                    "Invalid times",
                )
                runs[k] = warm
            arms[arm].append(
                {
                    "index": i,
                    "first": row["until_output_ns"],
                    "peak": row["peak"],
                    "warm": runs,
                }
            )
        data[mode] = arms
    return data


def check(page, folder, write):
    data = payload(folder)
    # The wide verifier separately validates all scores, caches, provenance
    # and clocks. Check that the calculator agrees with its weighted rates.
    summary = wide.ev.read(folder / "summary.json")
    for mode, arms in data.items():
        table = summary["profiles"][mode]
        for arm, rows in arms.items():
            wide.ev.check(
                abs(mean(x["first"] for x in rows) / 1e9 - table[arm]["to_output_s"])
                < 1e-9,
                "Different first command",
            )
            ref = wide.ev.read(folder / wide.filename(mode, 0))
            for k in wide.CASES:
                duration = mean(n for x in rows for n in x["warm"][k]) / 1e9
                wide.ev.check(
                    abs(ref["proof"][k]["tokens"] / duration - table[arm][k + "_tps"])
                    < 1e-8,
                    "Different steady-state throughput",
                )
    html = page.read_text()
    wide.ev.check(html.count(MARK) == 1, "Missing timing records")
    before, rest = html.split(MARK)
    raw, end = rest.split("</script>", 1)
    expected = json.dumps(data, separators=(",", ":"), allow_nan=False, sort_keys=True)
    if write:
        page.write_text(before + MARK + expected + "</script>" + end)
    else:
        wide.ev.check(raw == expected, "Calculator and measurements disagree")
    print("Checked both profiles, 8 first commands and 48 repeated calls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--page", type=Path, default=PAGE)
    parser.add_argument("--folder", type=Path, default=wide.OUT)
    args = parser.parse_args()
    check(args.page, args.folder, args.write)
