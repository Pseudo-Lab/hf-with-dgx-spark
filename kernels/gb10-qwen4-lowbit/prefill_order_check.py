"""Reconstruct the two-by-two Qwen4 prefill comparison from the pinned records."""

import argparse
import csv
import io
import itertools
import json
from pathlib import Path

import batch128_check as wide
import batch_check as batch
import evidence as ev
import many_check as many
import prefill_group_check as prefill

SOURCES = wide.SOURCES | {"prefill_order_run.py", "prefill_order_check.py"}
ORDER = "ABCDDCBA"
ARMS = {"A": (False, False), "B": (True, False), "C": (True, True), "D": (False, True)}
N = wide.N


def order(i):
    ev.check(type(i) is int and 0 <= i < len(ORDER), "Invalid prefill pass")
    return list(range(N)) if i < 4 else list(reversed(range(N)))


def route_summary(lists):
    """Count consecutive single-row jobs reading one expert in the issued grid."""
    single = lists[0]
    experts = [word % 256 for word in single]
    changes = sum(a != b for a, b in itertools.pairwise(experts))
    return [len(single), len(set(experts)), int(bool(experts)) + changes]


def validate(row, fixed, i, storage):
    code = ORDER[i]
    cluster, head = ARMS[code]
    index = order(i)
    counts = prefill.calls([fixed[j]["prompt"] for j in index], 8)
    groups = sum(n > 1 for n in counts)
    ev.check(counts == [8] * 16, "Expected sixteen groups of eight prompts")
    keys = (
        "step",
        "head_calls",
        "plans",
        "clustered",
        "routed",
        "peak_bytes",
        "reserved_bytes",
        "screened",
        "wide_projected",
    )
    ev.check(
        all(type(row[k]) is int for k in keys)
        and row["step"] == i
        and row["arm"] == code
        and row["cluster"] is cluster
        and row["head"] is head
        and row["groups"] == counts
        and all(type(k) is int for k in row["groups"])
        and row["plans"] == 40 * groups
        and row["clustered"] == 40 * groups * cluster
        and row["routed"] == 40 * len(counts)
        and row["head_calls"] == groups * head
        and row["screened"] == row["wide_projected"] == N * (batch.COUNT - 1)
        and row["reserved_bytes"] >= row["peak_bytes"] > storage
        and row["full"] == ev.fingerprint([fixed[j] for j in index]),
        "Different prefill arm, execution counts, control or output",
    )
    batch.validate_groups(row["timed"], fixed, [index])
    for k in ("schedule", "canonical"):
        ev.sha(row[k])
    ev.check(len(row["singles"]) == 40 * groups, "Missing per-layer schedule")
    for layer, (total, unique, runs) in enumerate(row["singles"]):
        ev.check(
            all(type(k) is int for k in (total, unique, runs))
            and 0 <= unique <= runs <= total <= 256 * counts[layer // 40]
            and unique <= 256
            and (unique == 0) == (total == 0)
            and (not cluster or unique == runs),
            "Impossible number of single-row runs",
        )


def report(data, old, new, base, target, answers, *, git):
    size = wide.reference(old, new, base, answers, git)
    batch.header(data, target, git, sources=SOURCES)
    many.layout(data, target)
    ev.check(
        data["profile"] == target["profile"] == "lossless-plus"
        and data["weights"] == target["weights"]
        and data["references"] == [old["verified"], new["verified"]]
        and data["answers_sha256"] == answers["verified"]
        and len({v["kernel"]["commit"] for v in data["build"].values()}) == 1
        and data["layout"] == [128, 8, 32, 32, True]
        and all(type(k) is int for k in data["layout"][:4])
        and data["layout"][-1] is True
        and many.positive(data["setup_s"])
        and len(data["runs"]) == len(ORDER),
        "Changed prefill control",
    )
    wide.check_attention(data["capture"], 1, screen=False)
    ev.check(
        data["capture"]["projections"] == ["tiled_up", "tiled_down"] * 40,
        "Wrong expert tiling",
    )
    fixed = old["fixed"] + new["fixed"]
    lines = []
    canonical = {}
    issued = {}
    for i, row in enumerate(data["runs"]):
        validate(row, fixed, i, data["storage"]["total"])
        direction = "forward" if i < 4 else "reverse"
        signature = (row["canonical"], [r[:2] for r in row["singles"]])
        ev.check(
            canonical.setdefault(direction, signature) == signature,
            "Different work across arms",
        )
        key = direction, row["cluster"]
        order_stamp = row["schedule"], row["singles"]
        ev.check(
            issued.setdefault(key, order_stamp) == order_stamp,
            "Changed order across head settings",
        )
        sums = list(map(sum, zip(*row["singles"], strict=True)))
        lines.append(
            {
                "step": i,
                "arm": row["arm"],
                "direction": direction,
                "single_rows": sums[0],
                "unique": sums[1],
                "runs": sums[2],
                "heads": row["head_calls"],
                **wide.rates([row], N),
            }
        )
    for d in canonical:
        ev.check(issued[d, False][0] != issued[d, True][0], "Unchanged order")
    stats = {
        arm: wide.rates([row for row in data["runs"] if row["arm"] == arm], N)
        for arm in ARMS
    }
    comparisons = {}
    by_pass = [
        {row["arm"]: row for row in lines[start : start + 4]} for start in (0, 4)
    ]
    for left, right in ("AB", "DC", "AD", "BC", "AC"):
        values = [(part[left], part[right]) for part in by_pass]
        comparisons[left + right] = [
            {
                k: b[k] / a[k]
                for k in ("prefill_to_first_ms", "wall_tok_s", "decode_tok_s")
            }
            for a, b in [*values, (stats[left], stats[right])]
        ]
    nt = N * batch.COUNT * len(ORDER)
    return lines, {
        "aggregate": stats,
        "ratios": comparisons,
        "requests": N * len(ORDER),
        "tokens": nt,
        "logits": nt * ev.V,
        "state_elements": size * len(ORDER),
    }


def main(a):
    base, target, answers = many.controls(a.records, a.holdout, a.git)
    rows, summary = report(
        ev.read(a.out / "prefill-order.json"),
        ev.read(a.many / "reference.json"),
        ev.read(a.out / "reference.json"),
        base,
        target,
        answers,
        git=a.git,
    )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for name, text in [
        ("prefill-order.csv", buf.getvalue()),
        (
            "prefill-order-summary.json",
            json.dumps(summary, indent=2, allow_nan=False) + "\n",
        ),
    ]:
        path = a.out / name
        if a.write:
            path.write_text(text)
        ev.check(path.read_text() == text, "Stale " + name)
    print(buf.getvalue(), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, nargs="?", default=wide.OUT)
    cli.add_argument("--many", type=Path, default=many.OUT)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--holdout", type=Path, default=ev.OUT.parent / "holdout")
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    main(cli.parse_args())
