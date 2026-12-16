"""Verify independent 128-request decoding and two 64-request calls on CPU."""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median

import batch_check as batch
import evidence as ev
import many_check as many
import prefill_group_check as prefill

OUT = ev.OUT.parent / "batch128"
SOURCES = prefill.SOURCES | {"batch128_run.py", "batch128_check.py"}
ORDER = (64, 128, 128, 64)
N = 128


def extra():
    # The original trial used midpoints. Fill the left endpoints without
    # looking at answers, output lengths or routing information.
    ids = []
    for i in range(32):
        ids.extend((i * 250 // 32, 250 + 2 * (i * 100 // 32) + (1 - i % 2)))
    return ids


def selected():
    return many.selected() + extra()


def groups(step):
    if type(step) is not int or not 0 <= step < len(ORDER):
        raise ValueError("Expected a pass from the ABBA schedule")
    ids = list(range(N))
    if step >= 2:
        ids.reverse()
    w = ORDER[step]
    return [ids[p : p + w] for p in range(0, N, w)]


def reference(old, new, base, answers, git):
    size = many.audit_reference(old, base, answers, git)
    rows = [answers["results"][i] for i in selected()]
    ev.check(
        new["answers_sha256"] == answers["verified"]
        and new["selection"] == extra()
        and len({r["ids_sha256"] for r in rows}) == N
        and len({r["row"] for r in rows if r["task"] != "kmmlu"}) == 64
        and [r["task"] for r in rows]
        == ["kmmlu", "ko", "kmmlu", "en"] * 16 + ["kmmlu", "en", "kmmlu", "ko"] * 16,
        "The two selections must contain 128 distinct, balanced prompts",
    )
    prompts = []
    for sample, row in zip(new["fixed"], rows[64:], strict=True):
        n = sample["prompt"]
        ev.check(
            type(n) is int and 13 <= n <= 2049 - batch.COUNT, "Invalid input length"
        )
        prompts.append({"prompt_tokens": n, "ids_sha256": row["ids_sha256"]})
    return size + batch.audit_native(new, base, prompts, git, sources=SOURCES)


def check_row(row, fixed, step, storage):
    schedule = groups(step)
    expected = [fixed[i] for part in schedule for i in part]
    calls = [prefill.calls([fixed[i]["prompt"] for i in part], 8) for part in schedule]
    numeric = (
        "step",
        "width",
        "prefill",
        "screened",
        "peak_bytes",
        "reserved_bytes",
        "plans",
        "routed",
    )
    ev.check(
        all(type(row[k]) is int for k in numeric)
        and row["step"] == step
        and row["width"] == ORDER[step]
        and row["combined"] is True
        and row["prefill"] == 8
        and row["screened"] == (batch.COUNT - 1) * N
        and row["full"] == ev.fingerprint(expected)
        and row["groups"] == calls
        and all(type(n) is int for part in row["groups"] for n in part)
        and row["plans"] == 40 * sum(n > 1 for part in calls for n in part)
        and row["routed"] == 40 * sum(map(len, calls))
        and row["reserved_bytes"] >= row["peak_bytes"] > storage
        and many.positive(row["setup_s"])
        and len(row["timed"]) == len(schedule),
        "Request order, route counts, timing, storage or full proof changed",
    )
    batch.validate_groups(row["timed"], fixed, schedule)


def rates(calls, width):
    rows = [r for row in calls for r in row["timed"]]
    adjusted, ends = [], []
    for row in calls:
        delay = 0
        for call in row["timed"]:
            adjusted.extend([delay + call["ttft_ms"]] * width)
            delay += call["total_ms"]
            ends.extend([delay] * width)
    return {
        **batch.rates(rows, width, requests=len(calls) * N),
        "submitted_first_ms": median(adjusted),
        "submitted_last_ms": median(ends),
        "peak_bytes": max(r["peak_bytes"] for r in calls),
        "reserved_bytes": max(r["reserved_bytes"] for r in calls),
    }


def report(data, old, new, base, target, answers, *, git):
    size = reference(old, new, base, answers, git)
    batch.header(data, target, git, sources=SOURCES)
    many.layout(data, target)
    ev.check(
        data["profile"] == target["profile"] == "lossless-plus"
        and data["weights"] == target["weights"]
        and data["references"] == [old["verified"], new["verified"]]
        and data["answers_sha256"] == answers["verified"]
        and data["sources"] == new["sources"]
        and data["build"] == new["build"]
        and len({v["kernel"]["commit"] for v in data["build"].values()}) == 1
        and len(data["runs"]) == len(ORDER),
        "Mismatched 128-request control",
    )
    fixed = old["fixed"] + new["fixed"]
    lines = []
    for i, row in enumerate(data["runs"]):
        check_row(row, fixed, i, data["storage"]["total"])
        lines.append(
            {
                "step": i,
                "width": ORDER[i],
                "setup_s": row["setup_s"],
                **rates([row], ORDER[i]),
            }
        )
    by_width = {
        str(w): rates([r for r in data["runs"] if r["width"] == w], w)
        for w in sorted(set(ORDER))
    }

    def ratio(a, b):
        return {
            k: b[k] / a[k]
            for k in (
                "wall_tok_s",
                "decode_tok_s",
                "slot_tok_s",
                "submitted_first_ms",
                "submitted_last_ms",
            )
        }

    return lines, {
        "aggregate": by_width,
        "ratios": [
            ratio(lines[0], lines[1]),
            ratio(lines[3], lines[2]),
            ratio(by_width["64"], by_width["128"]),
        ],
        "requests": N * len(ORDER),
        "tokens": N * batch.COUNT * len(ORDER),
        "logits": N * batch.COUNT * len(ORDER) * ev.V,
        "state_elements": size * len(ORDER),
    }


def main(a):
    base, target, answers = many.controls(a.records, a.holdout, a.git)
    old = ev.read(a.many / "reference.json")
    new = ev.read(a.out / "reference.json")
    data = ev.read(a.out / "fixed.json")
    rows, summary = report(data, old, new, base, target, answers, git=a.git)
    buff = io.StringIO()
    writer = csv.DictWriter(buff, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for name, expected in [
        ("summary.csv", buff.getvalue()),
        ("summary.json", json.dumps(summary, indent=2, allow_nan=False) + "\n"),
    ]:
        path = a.out / name
        if a.write:
            path.write_text(expected)
        ev.check(path.read_text() == expected, "Outdated " + name)
    print(buff.getvalue(), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, nargs="?", default=OUT)
    cli.add_argument("--many", type=Path, default=many.OUT)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--holdout", type=Path, default=ev.OUT.parent / "holdout")
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    main(cli.parse_args())
