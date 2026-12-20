"""Embed all process pairs in spark-start.html, without merging build baselines.

The underlying drivers check bitwise agreement and historical code. This
module adds independent checks on the command, paired runs, task mix and
units displayed in the calculator.
"""

import argparse
import json
import math
from pathlib import Path

import check_hf_combined as combined
import check_hf_start as start
import check_hf_wide as wide
import evidence as ev

MARK = '<script id="variants" type="application/json">'
GROUPS = ("jobs", "resident", "combined")
PINS = {**combined.PINS, "combined": "d7c181dacac9c8d25cdca1de1d7300a4a30e7218"}


def entry(row, mode, i, short, table):
    label = wide.order(short, mode)[i]
    cmd = wide.command(mode, label, short)
    schedule = table["rows"][i]
    ev.check(
        row["verified"]
        == ev.fingerprint({k: v for k, v in row.items() if k != "verified"})
        and row["command"] == cmd
        and row["arm"] == label == schedule["arm"]
        and row["mode"] == mode
        and row["index"] == i == schedule["index"]
        and [r["key"] for r in row["timings"]] == list(wide.SAMPLES),
        "Mismatched sample",
    )
    warm = {
        key: [r["total_ns"] for r in row["timings"] if r["key"] == key]
        for key in wide.CASES
    }
    first, peak, reserved = (row[k] for k in ("until_output_ns", "peak", "reserved"))
    ev.check(
        all(type(v) is int and 0 < v < 2**44 for v in (first, peak, reserved))
        and 0 < peak <= reserved
        and peak == schedule["peak"]
        and reserved == schedule["reserved"]
        and math.isclose(first / 1e9, schedule["to_output_s"], rel_tol=1e-12),
        "Changed first call or memory",
    )
    for case, values in warm.items():
        ev.check(
            len(values) == 2 and all(type(t) is int and 0 < t < 2**42 for t in values),
            "Need two repeated calls per input",
        )
        ev.check(
            math.isclose(
                2e9 * row["proof"][case]["tokens"] / sum(values),
                schedule[case + "_tps"],
                rel_tol=1e-12,
            ),
            "Changed repeated time",
        )
    return {"first": first, "peak": peak, "reserved": reserved, "warm": warm}


def group(inputs, name):
    path = inputs / ("hf-" + name)
    data = ev.read(path / "summary.json")
    if name == "combined":
        short = combined.combination(
            combined.selection(combined.source_tables(inputs, False, False))
        )
        ev.check(data == combined.summarize(path, inputs, False), "Wrong follow-up run")
        data = data["validation"]
    else:
        short = name
        ev.check(data == wide.report(path, inputs, False, short), "Different trials")
    ev.check(data["revision"] == PINS[name], "Unpaired revision")
    result = {}
    for mode in wide.snapshot.PINS:
        buckets = {}
        table = data["profiles"][mode]
        for i, label in enumerate(wide.order(short, mode)):
            row = ev.read(path / wide.filename(mode, i))
            sample = entry(row, mode, i, short, table)
            pair = buckets.setdefault(
                label, {"flag": " ".join(wide.command(mode, label, short)), "runs": []}
            )
            pair["runs"].append(sample)
        ev.check(all(len(b["runs"]) == 2 for b in buckets.values()), "Incomplete pairs")
        result[mode] = buckets
    return result


def update(page, data, write):
    text = page.read_text(encoding="utf-8")
    ev.check(text.count(MARK) == 1, "Missing calculator or duplicate payload")
    before, rest = text.split(MARK)
    raw, after = rest.split("</script>", 1)
    want = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    ev.check("<" not in want and "&" not in want, "Unsafe calculator text")
    if write:
        page.write_text(before + MARK + want + "</script>" + after, encoding="utf-8")
    else:
        ev.check(raw == want, "Refresh the process comparison")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=wide.OUT.parent)
    p.add_argument("--page", type=Path, default=start.PAGE)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    start.check(a.page, a.inputs / "hf-wide", False)
    data = {k: group(a.inputs, k) for k in GROUPS}
    n = sum(
        len(pair["runs"])
        for v in data.values()
        for mode in v.values()
        for pair in mode.values()
    )
    ev.check(n == 50, "Different number of samples")
    update(a.page, {"pins": PINS, "groups": data}, a.write)
    print(n, "first commands and", n * len(wide.SAMPLES), "repeated requests")


if __name__ == "__main__":
    main()
