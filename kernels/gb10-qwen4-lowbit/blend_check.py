"""Rebuild both four-bit plans, audit the expert operands and report task scores."""

import argparse
import json
from pathlib import Path

import blend_plan as plan
import evidence as ev
import final_summary
import h16_answers_check as peer
import micro_check as micro
import retrieval_check
import search_check

OUT = ev.OUT.parent / "blend4"
SOURCES = micro.SOURCES | {
    "blend_plan.py",
    "blend_run.py",
    "blend_check.py",
    "h16_distortion.py",
    "budgets.py",
    "cyclic_weights.py",
}
PROFILES = ("blend4", "spread4")


def references(folder, git):
    records = folder / ("lowbit" if (folder / "lowbit").is_dir() else "raw")
    parity = folder / "parity-model"
    ref, base, prior = micro.controls(records, folder / "holdout", parity, git)
    w, c, results = [
        ev.read(folder / "microscale" / (name + ".json"))
        for name in ("weights", "classic", "answers")
    ]
    micro.weights(w, ref, prior, git)
    micro.classic(c, w, ref, git)
    micro.answers(results, w, c, base, ref, git)
    old, labels = peer.paired_control(parity, micro.PEER, records, base, git)
    w3 = ev.read(folder / "h16-answers" / "ring-mid.json")
    peer.audit(w3, old, labels, git=git)
    return {
        "ref": ref,
        "original": base,
        "w3": w3,
        "w3_labels": labels,
        "p4": w,
        "p4_labels": results,
        "p4_control": c,
        "w3_control": prior,
    }


def metadata(d, refs, profile, git, *, sources=SOURCES):
    retrieval_check.provenance(d, refs["ref"], sources, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1,
        "Unexpected profile or build",
    )


def operands(refs):
    return (
        refs["w3"]["source_matrices"],
        [v["decoded"] for v in refs["p4"]["matrices"]],
    )


def weights(d, refs, *, git):
    metadata(d, refs, "weights", git)
    ev.check(
        d["sources_w3_p4"] == [refs["w3"]["verified"], refs["p4"]["verified"]]
        and d["non_expert"] == refs["p4"]["non_expert"]
        and d["limit"] == plan.LIMIT
        and d["scale"] == plan.SCALE
        and len(d["rows"]) == 40
        and ev.finite(d["seconds"])
        and d["seconds"] > 0,
        "Changed source, budget or units",
    )
    costs = []
    sources = operands(refs)
    for i, row in enumerate(d["rows"]):
        ev.check(
            type(row["layer"]) is int
            and row["layer"] == i
            and len(row["original"]) == 2
            and row["decoded"] == [r[2 * i : 2 * i + 2] for r in sources],
            "Wrong input projection",
        )
        for sha in (row["prior"], *row["original"]):
            ev.sha(sha)
        scores = row["scores"]
        ev.check(
            len(scores) == 256
            and all(
                len(item) == 4 and all(type(x) is int and 0 <= x < 2**62 for x in item)
                for item in scores
            ),
            "Invalid per-expert cost",
        )
        costs.append([sum(v) for v in zip(*scores, strict=True)])
    expected = plan.plans(costs)
    if "channel4" in d["plans"]:
        expected.update(plan.channel_plans(d["rows"]))
    ev.check(
        ev.fingerprint(expected) == ev.fingerprint(d["plans"])
        and expected["blend4"]["distortion"] <= expected["spread4"]["distortion"],
        "Changed weight-only selection",
    )
    return expected


def target(d, refs, w, p, *, git, sources=SOURCES):
    metadata(d, refs, p, git, sources=sources)
    layout = w["plans"][p]
    bits = [b for pair in plan.widths(layout["mask"]) for b in pair]
    left, right = operands(refs)
    expected = [(left if b == 3 else right)[j] for j, b in enumerate(bits)]
    ev.check(
        set(bits) == {3, 4}
        and d["bits"] == bits
        and d["weights"] == w["verified"]
        and d["matrices"] == layout["matrix_bytes"]
        and d["model_bytes"] == layout["model_bytes"]
        and d["model_bytes"] + d["tables"] == layout["resident_bytes"] <= plan.LIMIT
        and d["model_bytes"] < d["file_bytes"] < d["model_bytes"] + 2**20
        and d["file_bytes"] + d["tables"] <= plan.LIMIT
        and d["non_expert"] == w["non_expert"]
        and d["before"] == d["after"] == expected
        and d["peak"] >= d["model_bytes"]
        and all(
            ev.finite(d[k]) and d[k] > 0 for k in ("convert_s", "save_s", "load_s")
        ),
        "Wrong mixed cache, operand hash or footprint",
    )
    ev.sha(d["cache"])
    return expected


def classic(d, refs, w, t, p, *, git, sources=SOURCES):
    metadata(d, refs, p, git, sources=sources)
    ev.check(
        d["weights"] == w["verified"]
        and d["target"] == t["verified"]
        and d["traces"].keys() == ev.CASES.keys(),
        "Missing classic reference",
    )
    for key, v in d["traces"].items():
        ev.trace(v, key)
    return ev.distribution(d["wiki"], exact=False)


def answers(d, refs, w, t, c, p, *, git, sources=SOURCES):
    metadata(d, refs, p, git, sources=sources)
    calls = [
        ("w3_" if b == 3 else "p4_") + ("down" if j % 2 else "up")
        for j, b in enumerate(t["bits"])
    ]
    ev.check(
        d["target"] == t["verified"]
        and d["calls"] == calls * 8
        and d["restored"] == t["after"],
        "Wrong mixed graph dispatch or native BF16 operands",
    )
    return micro.panel_results(d, w, c, refs["original"])


def direction_comparison(w):
    rows = w["rows"]
    masks = {p: v["mask"] for p, v in w["plans"].items()} | {
        "ring-mid": [0] * 40,
        "microscale": [3] * 40,
    }
    info = {}
    for name, mask in masks.items():
        stats = plan.channel_summary(rows, mask)
        proxy = sum(
            x[k] for row, k in zip(rows, mask, strict=True) for x in row["scores"]
        ) / (10240 * plan.SCALE)
        info[name] = {**stats, "proxy": proxy, "bpw": plan.footprint(mask)["model_bpw"]}
    ev.check(
        info["channel4"]["loss"] == w["plans"]["channel4"]["distortion"]
        and all(info["channel4"]["loss"] <= info[k]["loss"] for k in PROFILES),
        "Channel objective did not improve",
    )
    return info


def report(a):
    refs = references(a.inputs, a.git)
    w = ev.read(a.folder / "weights.json")
    plans = weights(w, refs, git=a.git)
    channel = "channel4" in plans
    ev.check(channel == a.channels, "Use --channels for channel-weighted selection")
    if channel:
        before = ev.read(a.inputs / "blend4" / "weights.json")
        weights(before, refs, git=a.git)
        ev.check(
            all(
                ({k: v for k, v in new.items() if k != "channels"} == old)
                for new, old in zip(w["rows"], before["rows"], strict=True)
            ),
            "Different inputs or proxy estimates",
        )
    summary = {}
    for p in ("channel4",) if channel else a.profiles:
        t, c, d = [
            ev.read(a.folder / p / (n + ".json"))
            for n in ("target", "classic", "answers")
        ]
        target(t, refs, w, p, git=a.git)
        stats = classic(c, refs, w, t, p, git=a.git)
        speed = answers(d, refs, w, t, c, p, git=a.git)
        if a.regrade:
            final_summary.regrade(*a.regrade, d)
        summary[p] = {
            "speed": speed,
            "wiki": stats,
            "storage": plans[p],
            "proxy": plans[p]["distortion"] / (10240 * plan.SCALE),
            "compared_with": {
                key: micro.outcomes(refs[key], d)
                for key in ("original", "w3_labels", "p4_labels")
            },
        }
        if channel:
            entry = summary[p]
            metrics = direction_comparison(w)
            entry["proxy"] = metrics[p]["proxy"]
            entry["by_channel"] = metrics
        print(p, speed["positions"], "positions with 80 expert matrices")
    raw = (
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    dst = a.folder / "summary.json"
    if a.write:
        dst.write_bytes(raw)
    ev.check(dst.read_bytes() == raw, "Stale comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=OUT)
    parser.add_argument("--inputs", type=Path, default=OUT.parent)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--regrade", nargs=2, type=Path)
    parser.add_argument("--channels", action="store_true")
    a = parser.parse_args()
    if a.channels:
        ev.check(a.profiles == PROFILES, "Do not combine --channels and --profiles")
        if a.folder == OUT:
            a.folder = OUT.with_name("channel4")
    report(a)
