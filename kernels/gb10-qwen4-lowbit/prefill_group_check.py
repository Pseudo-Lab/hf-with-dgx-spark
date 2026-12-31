"""Recompute grouped prefill timing and verify the independent 64-row control."""

import argparse
import csv
import io
import json
from pathlib import Path

import batch_check as batch
import evidence as ev
import many_check as many

OUT = ev.OUT.parent / "prefill-group"
ORDER = (1, 8, 8, 1)
SOURCES = many.SOURCES | {"prefill_group_check.py", "prefill_group_run.py"}


def indices(step):
    values = list(range(many.N))
    return values if step < 2 else values[::-1]


def calls(lengths, width):
    # Independent reconstruction, not the runtime scheduler.
    groups = []
    for n in lengths:
        ev.check(type(n) is int and 13 <= n <= 2048, "Unexpected prompt")
        if not groups or len(groups[-1]) >= width or sum(groups[-1]) + n > 2048:
            groups.append([])
        groups[-1].append(n)
    return list(map(len, groups))


def verify_row(row, fixed, step, storage):
    order = indices(step)
    width = ORDER[step]
    expected = [fixed[i] for i in order]
    groups = calls([x["prompt"] for x in expected], width)
    ev.check(
        type(row["step"]) is int
        and row["step"] == step
        and type(row["group"]) is int
        and row["group"] == width
        and row["full"] == ev.fingerprint(expected)
        and all(type(row[k]) is int for k in ("routed", "screened", "peak_bytes"))
        and row["routed"] == 40 * len(groups)
        and type(row["plans"]) is int
        and row["plans"] == 40 * sum(n > 1 for n in groups)
        and row["screened"] == (batch.COUNT - 1) * many.N
        and row["peak_bytes"] > storage
        and row["groups"] == groups
        and all(type(v) is int for v in row["groups"])
        and len(row["timed"]) == 1,
        "Changed grouping, timing or full reference",
    )
    batch.validate_groups(row["timed"], fixed, [order])


def report(data, native, base, target, answers, *, git):
    size = many.audit_reference(native, base, answers, git)
    batch.header(data, target, git, sources=SOURCES)
    ev.check(
        data["profile"] == target["profile"] == "lossless-plus"
        and data["weights"] == target["weights"]
        and data["reference_sha256"] == native["verified"]
        and data["answers_sha256"] == answers["verified"]
        and len({v["kernel"]["commit"] for v in data["build"].values()}) == 1
        and all(
            data["sources"][k] == v
            for k, v in native["sources"].items()
            if k not in ("many_run.py", "expert_run.py", "expert_check.py")
        )
        and data["combined"] is True
        and type(data["slots"]) is int
        and data["slots"] == many.N
        and many.positive(data["prepare_s"])
        and many.positive(data["qualify_s"])
        and len(data["runs"]) == len(ORDER),
        "Unpaired build, request set, setup or weights",
    )
    many.layout(data, target)
    by_size = {n: [] for n in ORDER}
    lines = []
    for step, row in enumerate(data["runs"]):
        verify_row(row, native["fixed"], step, data["storage"]["total"])
        width = row["group"]
        by_size[width].extend(row["timed"])
        lines.append(
            {
                "step": step,
                "group": width,
                "routed": row["routed"],
                "peak_bytes": row["peak_bytes"],
                **batch.rates(row["timed"], many.N, requests=many.N),
            }
        )
    stats = {
        str(k): batch.rates(v, many.N, requests=len(v) * many.N)
        for k, v in by_size.items()
    }
    comparisons = []
    for a, b in [(0, 1), (3, 2)]:
        comparisons.append(
            {
                "baseline": a,
                "candidate": b,
                "first_ms_saved": lines[a]["prefill_to_first_ms"]
                - lines[b]["prefill_to_first_ms"],
                "wall_ratio": lines[b]["wall_tok_s"] / lines[a]["wall_tok_s"],
                "decode_ratio": lines[b]["decode_tok_s"] / lines[a]["decode_tok_s"],
            }
        )
    return lines, {
        "aggregate": stats,
        "pairs": comparisons,
        "requests": many.N * len(ORDER),
        "logits": ev.V * batch.COUNT * many.N * len(ORDER),
        "state_elements": size * len(ORDER),
    }


def main(a):
    base, target, answers = many.controls(a.records, a.holdout, a.git)
    native = ev.read(a.many / "reference.json")
    data = ev.read(a.out / "fixed.json")
    rows, summary = report(data, native, base, target, answers, git=a.git)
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
