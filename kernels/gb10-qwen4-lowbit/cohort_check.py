"""Offline checks for simultaneous, independently committed LocalAI requests."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import raw_http_check as base
import retrieval_check
import search_check

OUT = ev.OUT.parent / "mtp-http"
SOURCE = base.SOURCE | {"cohort_check.py", "cohort_run.py"}
PROFILES = (base.W3, base.DENSE)
DEPTH = {4: 3, 8: 1}
DEEP = {4: 7, 8: 3}
LARGE = ev.OUT.parent / "mtp-depth"
ORDER = (("greedy", "a"), ("mtp", "a"), ("mtp", "b"), ("greedy", "b"))


def sequence(deep):
    return ORDER[:2] + (("deep", "a"), ("deep", "b")) + ORDER[2:] if deep else ORDER


def config(profile, width, *, deep=False):
    return base.config(profile, "many") | {
        "width": width,
        "depth": DEPTH[width],
        "bits": [8, 4],
        "draft": "fixed-binary",
        "vector_bf16": profile == base.DENSE,
        **({"deep": DEEP[width]} if deep else {}),
    }


def anchors(a, profile):
    release = ev.read(a.release)

    def read(key):
        return ev.read(a.reference / base.record_name(key, "many"))

    native = None
    if profile == base.DENSE:
        native = read(base.NATIVE)
        base.validate(native, a, base.NATIVE, "many", release)
    anchor = read(profile)
    base.validate(anchor, a, profile, "many", release, native)
    return release, anchor


def steps(commits, proof, width, *, deep=False):
    block = (DEEP if deep else DEPTH)[width] + 1
    ev.check(
        isinstance(commits, list) and 0 < len(commits) < base.LIMIT,
        "Invalid replay count",
    )
    rem = [x["tokens"] - 1 for x in proof]
    ev.check(len(rem) == width, "Wrong slot count")
    start = sum(rem)
    active = 0
    for row in commits:
        ev.check(
            isinstance(row, str)
            and len(row) == width
            and row.isascii()
            and row.isdigit()
            and any(rem),
            "Invalid commit row",
        )
        for j, ch in enumerate(row):
            n = int(ch)
            ev.check(
                (rem[j] > 0) == (n > 0) and n <= min(rem[j], block),
                "Invalid committed prefix",
            )
            rem[j] -= n
            active += n > 0
    ev.check(not any(rem), "Truncated decode")
    return [len(commits), active, start]


def capture(graph, profile, width, mode):
    ev.check(mode in ("greedy", "mtp", "deep"), "Invalid cohort mode")
    active = mode != "greedy"
    wide = mode == "deep"
    expect = {"verify8": 90 * width} if wide or (active and width == 4) else {}
    ev.check(
        graph["windows"] == expect,
        "Unexpected deferred recurrence",
    )
    calls = graph["calls"]
    ev.check(
        isinstance(calls, dict)
        and all(isinstance(k, str) and base.integer(v) for k, v in calls.items()),
        "Invalid graph counts",
    )
    if active and profile == base.W3:
        ev.check(
            all(
                calls.get(k) == 40
                for k in (
                    (
                        "w3_vector_tiles_up",
                        "w3_vector_tiles_down",
                        "gather_tile_vectors",
                    )
                    if wide
                    else ("w3_vectors_up", "w3_vectors_down", "gather_vectors")
                )
            ),
            "Missing vectorized W3 verifier",
        )
    ev.check(
        graph["resident"] == base.ctx.common.greedy_check.RESIDENT,
        "Wrong resident prefix storage",
    )


def compare(cell, passes, anchor, release, profile, *, candidate="mtp"):
    width = cell[0]
    names = base.names(cell)
    ev.check(candidate in ("mtp", "deep"), "Expected an MTP candidate")
    order = [(candidate if mode == "mtp" else mode, arm) for mode, arm in ORDER]
    ev.check([(p["mode"], p["round"]) for p in passes] == order, "Expected ABBA")
    raw = {tag: {} for tag in ("greedy", "mtp")}
    history = {}
    archive = {}
    for run in anchor["runs"]:
        name = run["name"]
        if name in names:
            archive[name] = base.burst(
                run, anchor["inputs"][name], anchor["proof"][name]
            )["text"]
    totals = []
    for p in passes:
        mode, arm = p["mode"], p["round"]
        capture(p["graph"], profile, width, mode)
        if arm == "a":
            history[mode] = p["graph"]
        else:
            ev.check(history[mode] == p["graph"], "Graph changed between rounds")
        ev.check(
            [x["name"] for x in p["runs"]] == names, "Incomplete or reordered inputs"
        )
        for i, item in enumerate(p["runs"]):
            name = names[i]
            gold = anchor["proof"][name]
            ev.check(
                item["proof"] == ev.fingerprint(gold), "Incomplete logit or cache match"
            )
            summary = base.burst(item, anchor["inputs"][name], gold)
            ev.check(summary["text"] == archive[name], "Served text changed")
            raw["mtp" if mode == candidate else "greedy"][arm, name] = summary
            if mode == candidate:
                counts = steps(item["commits"], gold, width, deep=candidate == "deep")
                if arm == "a":
                    history[name] = item["commits"]
                    if i:
                        totals.append(counts)
                else:
                    ev.check(history[name] == item["commits"], "Changed acceptance")
            else:
                ev.check(
                    item["commits"] is None, "Greedy control used speculative commits"
                )
    replays, active, tokens = map(sum, zip(*totals, strict=True))
    result = {
        tag: base.aggregate(cell, items, release["launches"])
        for tag, items in raw.items()
    }
    paired = {
        key: [
            raw["mtp"][arm, name][key] / raw["greedy"][arm, name][key]
            for arm in base.ARMS
            for name in names[1:]
        ]
        for key in base.KEYS
    }
    return result | {
        "ratios": {
            key: result["mtp"]["median"][key] / result["greedy"]["median"][key]
            for key in base.KEYS
        },
        "paired": paired,
        "paired_median": {k: median(vals) for k, vals in paired.items()},
        "steps": {
            "tokens": tokens,
            "replays": replays,
            "active": active,
            "useful_per_slot": tokens / (width * replays),
            "useful_per_active": tokens / active,
            "inactive": width * replays - active,
        },
    }


def filename(profile, width):
    return f"{profile}-c{width}.json"


def by_depth(cell, passes, anchor, release, profile):
    ev.check(
        [(p["mode"], p["round"]) for p in passes] == list(sequence(True)),
        "Expected ABCCBA",
    )

    def one(key):
        return compare(
            cell,
            [p for p in passes if p["mode"] in ("greedy", key)],
            anchor,
            release,
            profile,
            candidate=key,
        )

    before = one("mtp")
    after = one("deep")
    ratios = {
        k: after["mtp"]["median"][k] / before["mtp"]["median"][k] for k in base.KEYS
    }
    paired = {
        k: [x / y for x, y in zip(after["paired"][k], before["paired"][k], strict=True)]
        for k in base.KEYS
    }
    return {
        "greedy": before["greedy"],
        "shallow": {k: v for k, v in before.items() if k != "greedy"},
        "deep": {k: v for k, v in after.items() if k != "greedy"},
        "steps": {k: v["steps"] for k, v in (("shallow", before), ("deep", after))},
        "ratios": ratios,
        "paired": paired,
        "paired_median": {k: median(vals) for k, vals in paired.items()},
    }


def audit(d, a, profile, cell, release, anchor, *, deep=False):
    width = cell[0]
    ref = ev.read(a.records / "reference.json")
    retrieval_check.provenance(d, ref, SOURCE, a.git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["width"] == width
        and d["anchor"] == anchor["verified"]
        and d["config"] == config(profile, width, deep=deep)
        and d["revision"] == anchor["revision"]
        and d["limit"] == base.LIMIT
        and d["traces"] == anchor["traces"]
        and d["cache"] == anchor["cache"]
        and base.integer(d["peak"])
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Changed build, control, or MTP policy",
    )
    paths = base.names(cell)
    gold = {name: anchor["proof"][name] for name in paths}
    ev.check(d["proof"] == gold, "Different IDs, logits or live cache")
    results = (by_depth if deep else compare)(
        cell, d["passes"], anchor, release, profile
    )
    count = sum(q["tokens"] for group in gold.values() for q in group)
    return results | {
        "proof": {
            "tokens": count,
            "logits": count * ev.V,
            "unique": len({q["ids"] for name in paths for q in anchor["inputs"][name]}),
        },
        "peak": d["peak"],
    }


def options(p, *, depth=False):
    base.options(p)
    if depth:
        p.add_argument(
            "--deep",
            action="store_true",
            help="Compare greedy, 16-row and 32-row verification in ABCCBA order",
        )
    p.add_argument("--reference", type=Path, default=base.OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    options(p, depth=True)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    p.add_argument("--profiles", choices=PROFILES, nargs="+", default=list(PROFILES))
    a = p.parse_args()
    if a.folder is None:
        a.folder = LARGE if a.deep else OUT
    for profile in a.profiles:
        release, anchor = anchors(a, profile)
        table = {}
        for cell in base.members("many"):
            w = cell[0]
            d = ev.read(a.folder / filename(profile, w))
            result = table[str(w)] = audit(
                d, a, profile, cell, release, anchor, deep=a.deep
            )
            print(profile, w, result["ratios"], result["steps"])
        out = a.folder / f"{profile}-summary.json"
        if a.write:
            out.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
        ev.check(ev.read(out) == table, "Stale MTP summary")


if __name__ == "__main__":
    main()
