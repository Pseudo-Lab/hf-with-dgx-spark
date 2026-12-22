"""Validate all eight subsets against both endpoints without publishing answer text."""

import argparse
import itertools
import subprocess
from pathlib import Path

import evidence as ev
import lane_order_check as prior
from evidence import check

EXTRA = {"lane_impact_run.py", "lane_impact_check.py", "test_lane_impact.py"}
SOURCES = prior.SOURCES | {"lane_impact_run.py", "lane_impact_check.py"}
OUT = ev.OUT.parent / "lane-impact"
ORDER = (0, 1, 2, 4, 3, 5, 6, 7, 0)


def references(root, git):
    inputs = prior.read(root, 2, git)
    tree = ev.read(root / "lane-order/tree2.json")
    prior.report(tree, inputs, git, 2, True)
    base = inputs[1]["passes"][0]["answers"]
    indices = [
        x["index"]
        for x, y in zip(base, tree["answers"], strict=True)
        if prior.matched(x, y)["lost"]
    ]
    check(
        indices == [382, 434]
        and [x["matrix"] for x in tree["witnesses"]] == [56, 72, 77],
        "Changed sources of disagreement",
    )
    return inputs, tree, indices


def changes(mask, tree):
    check(type(mask) is int and 0 <= mask < 8, "Expected a three-bit subset")
    return [w["matrix"] for j, w in enumerate(tree["witnesses"]) if mask >> j & 1]


def signature(d, tree, mask):
    chosen = changes(mask, tree)
    check(len(d["matrices"]) == len(tree["matrices"]) == 80, "Missing matrix")
    tags = []
    for i, (a, b) in enumerate(zip(d["matrices"], tree["matrices"], strict=True)):
        row = b if i in chosen else a
        tags.append((row["canonical"], row["stores"]["packed2"]["sha256"]))
    return ev.fingerprint(tags)


def divergence(a, b, d):
    v = prior.matched(a, b)
    n = min(a["result"]["length"], b["result"]["length"])
    i = d["common"]
    k = d["first_logits"]
    count = d["changed"]
    check(
        type(i) is int
        and 0 <= i <= n
        and v["same_ids"] == (i == n) == (d["step"] is None),
        "Conflicting prefix length",
    )
    stop = i + int(i < n)
    check(
        type(count) is int and (k is None) == v["same_scores"] == (count == 0),
        "Conflicting scores",
    )
    if k is not None:
        check(
            type(k) is int and 0 <= k < stop and 1 <= count <= (stop - k) * ev.V,
            "Invalid score range",
        )
    if i == n:
        return
    row = d["step"]
    top, second = row["before"]
    alt, new = row["after"]
    first = row["former_first"]
    m = row["linf"]
    check(
        all(ev.finite(x) for x in (top, second, alt, new, m))
        and type(first) is bool
        and (top > second or (first and top == second))
        and (new > alt or (not first and alt == new))
        and type(row["changed"]) is int
        and 1 <= row["changed"] <= min(count, ev.V)
        and (k != i or row["changed"] == count)
        and m > 0
        and max(abs(top - alt), abs(second - new)) <= m * (1 + 2**-22),
        "Contradictory top logits",
    )


def same_code(d, tree, git):
    check(
        all(d["sources"][k] == h for k, h in tree["sources"].items()),
        "Replaced original sources",
    )

    def revision(z):
        codes = {v["kernel"]["commit"] for v in z["build"].values()}
        check(len(codes) == 1, "Mixed builds")
        return next(iter(codes))

    for k, v in d["build"].items():
        check(
            v["kernel-builder"] == tree["build"][k]["kernel-builder"], "Builder changed"
        )
    if git:
        paths = subprocess.check_output(
            [
                "git",
                "diff",
                "--name-only",
                "--no-renames",
                "--relative",
                revision(tree),
                revision(d),
                "--",
                ".",
            ],
            cwd=ev.HERE.parent,
            text=True,
        ).splitlines()
        check(
            set(paths) == {ev.HERE.name + "/" + name for name in EXTRA},
            "Unrelated model changes",
        )


def minimal(masks):
    """Find all inclusion-minimal subsets even when losses are nonmonotone."""
    return [m for m in sorted(masks) if not any(x != m and x & m == x for x in masks)]


def original_weights(d, base, cpu):
    check(
        d["sample"] == cpu["sample"]["bits"]["2"]["first"] == base["sample"],
        "Wrong serial sample",
    )
    for row, old, src in zip(
        d["matrices"], base["matrices"], cpu["matrices"], strict=True
    ):
        check(
            all(row[k] == old[k] == src[k] for k in ("input", "layer", "side"))
            and row["canonical"] == old["canonical"] == src["bits"]["2"]["first"]
            and row["stores"]["packed2"]["sha256"]
            == old["stores"]["packed2"]["sha256"],
            "Wrong serial control",
        )


def audit(d, info, git):
    inputs, tree, indices = info
    refs, base, cpu = inputs
    check(
        d["control"] == base["verified"] and d["tree"] == tree["verified"],
        "Changed pair",
    )
    check(
        [p["mask"] for p in d["passes"]] == list(ORDER)
        and d["passes"][0] == d["passes"][-1],
        "Missing subset or failed restoration",
    )
    same_code(d, tree, git)
    prior.qa.lane.checks(
        d,
        refs,
        git,
        2,
        SOURCES,
        compact_only=True,
        expected_sample=cpu["sample"]["bits"]["2"]["first"],
    )
    original_weights(d, base, cpu)
    check(len({v["bank"] for v in d["passes"]}) == 8, "Repeated assignment")
    rows = {i: {} for i in indices}
    tokens = 0
    for trial in d["passes"]:
        mask = trial["mask"]
        check(
            trial["bank"] == signature(d, tree, mask)
            and trial["calls"] == prior.qa.lane.calls("packed2")
            and trial["bytes"] == tree["bytes"],
            "Changed layout",
        )
        part = [t["answer"] for t in trial["answers"]]
        tokens += prior.qa.lane.base.quality(part, indices, *refs[1:3])["tokens"]
        if mask in (0, 7):
            source = tree["answers"] if mask else base["passes"][0]["answers"]
            check(
                part == [source[i] for i in indices],
                "Endpoint differs from the 450-answer run",
            )
        for i, rec in zip(indices, trial["answers"], strict=True):
            row = rec["answer"]
            divergence(base["passes"][0]["answers"][i], row, rec["divergence"])
            rows[i][mask] = row
    results = {}
    for i, cases in rows.items():
        for x, y in itertools.combinations(cases.values(), 2):
            prior.matched(x, y)
        wrong = {m for m, r in cases.items() if not r["result"]["correct"]}
        effects = {}
        for bit in range(3):
            pairs = [
                prior.matched(cases[m], cases[m | 1 << bit])
                for m in range(8)
                if not (m >> bit & 1)
            ]
            effects[str(bit)] = {k: sum(p[k] for p in pairs) for k in pairs[0]}
        results[str(i)] = {
            "wrong": sorted(wrong),
            "minimal": minimal(wrong),
            "effects": effects,
            "outputs": len({v["result"]["output_sha256"] for v in cases.values()}),
            "scores": len({v["result"]["logits_sha256"] for v in cases.values()}),
        }
    return {
        "proof": d["verified"],
        "tokens": tokens,
        "fp32_logits": tokens * ev.V,
        "rows": results,
        "matrices": changes(7, tree),
        "peak": d["peak"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    data = audit(ev.read(a.folder / "measure.json"), references(a.inputs, a.git), a.git)
    check(data == ev.read(a.folder / "summary.json"), "Stale report")
    print(data)
