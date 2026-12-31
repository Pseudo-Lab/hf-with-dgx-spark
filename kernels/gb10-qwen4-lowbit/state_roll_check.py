"""Measure the chosen state schedule on private slots and verify each release."""

import argparse
import json
from pathlib import Path

import evidence as ev
import packed_queue_check as queue
import paired_panel_check as panels
import retrieval_check
import search_check
import state_period_check as sweep
import tile_roll_check as roll
import w3_routes_check as ab

OUT = roll.OUT.parent / "state-roll"
SOURCES = (
    roll.sources(True)
    | sweep.SOURCES
    | {"many_run.py", "holdout.py", "state_roll_check.py", "state_roll_run.py"}
)
N = 64
KMMLU = 32


def options(p):
    roll.options(p)
    p.add_argument("--periods", type=Path, default=sweep.OUTPUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)


def inputs(a):
    ev.check(not a.paired, "Both state policies use paired projection")
    prior = roll.inputs(a)
    table = ev.read(a.periods / "result.json")
    scores = sweep.audit(table, a.inputs, a.git)
    return prior, table, scores["selected"]


def sizes(key):
    if key == sweep.BASE:
        return {}, 0
    _, warps = sweep.PARAMS[key]
    return {f"batch_delta{warps}": 120}, 4 + 3 * 32 * 30 * 32 * 260 * 4


def config(row, policy, key):
    counts, total = sizes(key)
    ev.check(
        row["calls"] == panels.names(roll.layout(policy), True)
        and row["attention_grid"] == panels.launches(True)
        and row["expert_grid"] == roll.launches(policy)
        and row["delta_grid"] == counts
        and row["extra_bytes"] == total
        and sweep.valid(row["setup_ns"])
        and row["policy"] == key,
        "Wrong operator, period, graph, or buffer",
    )


def labels(gold, lengths, answers):
    ev.check(len(gold) == len(lengths) == N, "Missing short serial records")
    for row, n, question in zip(gold, lengths, answers[:N], strict=True):
        ev.check(
            question["task"] == "kmmlu"
            and sweep.valid(n)
            and row["tokens"] == question["length"]
            and row["output"] == question["output_sha256"]
            and row["logits"] == question["logits_sha256"]
            and row["eos"] is question["eos"],
            "Changed natural answer or score",
        )
        ev.cache_size(row["cache"], n + row["tokens"] - 1)


def short(data, gold, tail):
    ev.check(
        data["proof"] == gold and len(data["schedule"]) == N,
        "Short output, FP32 logits or cache changed",
    )
    for j, (t, row) in enumerate(zip(data["schedule"], gold, strict=True)):
        slot, a, b = t
        ev.check(
            all(type(v) is int for v in t)
            and 0 <= slot < 32
            and 0 <= a <= b
            and b - a == row["tokens"] - 1
            and ((j < 32 and slot == j and a == 0) or (j >= 32 and a > 0)),
            "Wrong assignment to a fresh slot",
        )
    size = 32
    for step, src, dst, moves in data["moves"]:
        ev.check(
            src == size and dst in (2, 8, 16) and dst < src and step > 0,
            "Invalid compact transition",
        )
        for index, old, new in moves:
            ev.check(
                0 <= index < N and dst <= old < src and 0 <= new < dst,
                "Invalid migration",
            )
        size = dst
    ev.check((size < 32) == tail, "Wrong shrinking queue")


def audit(d, source, git):
    (refs, wide, samples, policy), table, selected = source
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["status"]
        == [
            wide["verified"],
            samples["verified"],
            table["verified"],
            refs[2]["verified"],
        ]
        and len({p["kernel"]["commit"] for p in d["build"].values()}) == 1
        and d["cache"] == refs[3]
        and d["settings"] == ab.local.settings(roll.wide.PROFILE)
        and d["profile"] == policy
        and sweep.valid(d["peak"])
        and d["traces"] == ev.fingerprint(refs[1]["traces"])
        and d["width"] == 32
        and d["panels"] == queue.PANELS
        and d["limit"] == roll.wide.LIMIT
        and d["group"] == queue.GROUP
        and set(d["arms"]) == set(ab.ORDER),
        "Wrong model, policies or controls",
    )
    labels(d["short"], d["lengths"], refs[2]["results"])
    expected = wide["runs"][0]["serial"]
    for name, key in ((ab.BASE, sweep.BASE), (ab.TUNED, selected)):
        arm = d["arms"][name]
        config(arm, policy, key)
        ab.proof(expected, arm["long"], 32)
        short(arm["short"], d["short"], False)
        short(arm["tail"], d["short"], True)
        for item in ("short", "tail"):
            ev.check(arm[item] == d["arms"][ab.BASE][item], "Changed release order")
    for trial, tag in zip(d["runs"], ab.ORDER, strict=True):
        ev.check(
            trial["layout"] == tag and len(trial["waves"]) == 1,
            "Expected one 64-request wave",
        )
        ab.timing(expected, d["arms"][tag]["long"], trial["waves"][0], 32)
    count = sum(r["tokens"] for r in expected)
    ev.check(count == 32768, "Missing tokens from the public wave")
    out = ab.summary(d["runs"], count)
    for tag in (ab.BASE, ab.TUNED):
        out[tag].update(roll.ready([row for row in d["runs"] if row["layout"] == tag]))
    out.update(
        selected=selected,
        expert=policy,
        short_tokens=sum(r["tokens"] for r in d["short"]),
        short_eos=sum(r["eos"] for r in d["short"]),
        extra_bytes=d["arms"][ab.TUNED]["extra_bytes"],
        transitions=d["arms"][ab.TUNED]["tail"]["moves"],
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "result.json"), inputs(a), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(result == ev.read(path), "Stale state report")
    print(result)


if __name__ == "__main__":
    main()
