"""Reconstruct wall time and time per correct answer on 450 frozen requests.

Count every response including wrong answers and timeouts at the token limit.
Compare raw output IDs separately from grades. Do not impute streaming times
for engines which provided only one total duration per request.
"""

import argparse
import csv
import io
from collections import Counter
from pathlib import Path
from statistics import median

import answer_clock
import evidence as ev
import holdout
import paired
import response_check as response
import rust_check as rust

RUST = (
    "rust",
    "expert",
    "wide",
    "head-qkv",
    "gate-kv",
    "attn-proj",
)
CHECKED = ("lossless-plus", *RUST)
TASKS = ("all", "kmmlu", "ko", "en")


def measure(target, labels, ms, task, timers=None):
    ev.check(len(target) == len(labels) == len(ms), "Unpaired timings")
    ev.check(task in TASKS, "Unknown task")
    for x, y in zip(target, labels, strict=True):
        ev.check(
            all(x[k] == y[k] for k in ("task", "subject", "row", "ids_sha256")),
            "Different input or order",
        )
    indices = [i for i, x in enumerate(labels) if task == "all" or x["task"] == task]
    rows = [labels[i] for i in indices]
    times = [ms[i] for i in indices]
    result = response.metric(rows, times)
    total = sum(times)
    failures = sum(ms[i] for i in indices if not labels[i]["correct"])
    same = sum(
        labels[i]["output_sha256"] == target[i]["output_sha256"] for i in indices
    )
    result.update(
        matching_sequences=same,
        wrong_seconds=failures / 1000,
        wrong_share=failures / total,
    )
    if timers is None:
        return {
            **result,
            "first_ms_p50": None,
            "first_share": None,
            "decode_seconds": None,
            "decode_tok_s": None,
        }
    response.match(timers, labels)
    ev.check(
        all(t == r["total_ns"] / 1e6 for t, r in zip(ms, timers, strict=True)),
        "Different elapsed time",
    )
    first = [timers[i]["first_ns"] for i in indices]
    decode = sum(timers[i]["last_ns"] - timers[i]["first_ns"] for i in indices)
    tokens = result["tokens"] - len(indices)
    return {
        **result,
        "first_ms_p50": median(first) / 1e6,
        "first_share": sum(first) / sum(timers[i]["total_ns"] for i in indices),
        "decode_seconds": decode / 1e9,
        "decode_tok_s": tokens * 1e9 / decode if decode else None,
    }


def cluster(labels, times):
    """Count each language as one response but redraw translation pairs together."""
    groups = {}
    for row, elapsed in zip(labels, times, strict=True):
        task = row["task"]
        key = (row["subject"] if task == "kmmlu" else "", row["row"])
        slot = groups.setdefault(key, {})
        ev.check(task not in slot and task in holdout.LIMITS, "Duplicate response")
        slot[task] = int(row["correct"]), elapsed
    keys = sorted(groups)
    values = []
    for key in keys:
        group = groups[key]
        expected = {"kmmlu"} if key[0] else {"en", "ko"}
        ev.check(group.keys() == expected, "Incomplete question or translation pair")
        values.append(tuple(map(sum, zip(*group.values(), strict=True))))
    return keys, values


def gains(series, repeats=paired.REPEATS, counts=None):
    """Reference seconds per correct divided by this path's seconds per correct."""
    ev.check(repeats > 0 and "reference" in series, "Missing baseline or draws")
    if counts is None:
        counts = {"": 100, **holdout.COUNTS}
    control, ref = series["reference"]
    keys, reference = cluster(control, ref)
    ev.check(Counter(k for k, _ in keys) == counts, "Wrong task mix")
    indices = list(
        paired.draws([counts[k] for k in sorted(counts)], repeats, paired.SEED)
    )
    base = paired.aggregates(reference, indices)
    ref_total = tuple(map(sum, zip(*reference, strict=True)))
    result = []
    for name, (labels, times) in series.items():
        order, values = cluster(labels, times)
        ev.check(order == keys, "Mismatched cohort")
        totals = tuple(map(sum, zip(*values, strict=True)))
        sample = paired.aggregates(values, indices)
        ratios = [
            v
            for x, y in zip(sample, base, strict=True)
            if (v := paired.ratios(x, y)) is not None
        ]
        lo, hi = paired.interval(ratios) or (None, None)
        result.append(
            {
                "profile": name,
                "questions": len(labels),
                "clusters": len(values),
                "faster_requests": sum(t < b for t, b in zip(times, ref, strict=True)),
                "gain": paired.ratios(totals, ref_total),
                "lo": lo,
                "hi": hi,
                "repeats": repeats,
                "undefined": repeats - len(ratios),
            }
        )
    return result


def assemble(folder, git, through):
    # Read all individual clocks, hashes and grades. Never derive timings
    # from aggregate rates or mix a proof run with its timed replay.
    records = paired.load(folder, git=git)
    target = records["reference"]["results"]
    raw = folder / "lowbit"
    rows = []
    series = {}

    def add(name, interface, labels, clocks=None):
        ms = (
            [r["total_ns"] / 1e6 for r in clocks]
            if clocks is not None
            else [r["total_ms"] for r in labels]
        )
        series[name] = (labels, ms)
        for task in TASKS:
            fields = measure(target, labels, ms, task, clocks)
            rows.append(
                {"profile": name, "interface": interface, "task": task, **fields}
            )

    for name in paired.INTERNAL:
        path = name + ".json"
        run = ev.read(folder / "response" / path)
        record = records[name]
        response.audit(run, record, ev.read(raw / path), git)
        add(
            name,
            "transformers" if name == "reference" else "krew",
            record["results"],
            run["requests"],
        )
    controls = rust.controls(raw, folder / "holdout", git=git)
    for i, tag in enumerate(RUST[: CHECKED.index(through)]):
        data = ev.read(folder / (tag + "-evaluation") / "rust.json")
        rust.validate(
            data,
            *controls,
            git=git,
            experts=i >= 1,
            wide=i >= 2,
            head_qkv=i >= 3,
            gate_kv=i >= 4,
            attn_proj=i >= 5,
        )
        add(tag, "krew", target, data["timed"])
    for name in paired.PEERS:
        interface = "llama.cpp-http" if name.startswith("gguf") else "native-engine"
        add(name, interface, records[name]["results"])
    return rows, gains(series)


def export(rows, dest, write):
    out = io.StringIO()
    table = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    expected = out.getvalue().encode()
    if write:
        dest.write_bytes(expected)
    ev.check(dest.read_bytes() == expected, "Stale answer timing table")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ev.OUT.parent)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--through", choices=CHECKED, default=CHECKED[-1])
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    values, costs = assemble(a.evidence, a.git, a.through)
    export(values, a.evidence / "answer-time.csv", a.write)
    export(costs, a.evidence / "answer-gain.csv", a.write)
    chart = a.evidence / "answer-time.svg"
    graph = answer_clock.draw(values)
    if a.write:
        chart.write_text(graph, encoding="utf-8")
    ev.check(chart.read_text(encoding="utf-8") == graph, "Stale answer timing chart")
    print(f"{len(values) // len(TASKS)} paths, {len(values)} rows")
