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


def steps(commits, proof, width, *, deep=False, limit=base.LIMIT):
    block = (DEEP if deep else DEPTH)[width] + 1
    ev.check(
        isinstance(commits, list) and 0 < len(commits) < limit,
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


def capture(graph, profile, width, mode, *, pending=False):
    ev.check(mode in ("greedy", "mtp", "deep"), "Invalid cohort mode")
    active = mode != "greedy"
    wide = mode == "deep"
    if pending:
        ev.check(wide and width in DEEP, "Expected deferred 32-row verification")
    window = f"defer{DEEP[width] + 1}" if pending else "verify8"
    expect = {window: 90 * width} if wide or (active and width == 4) else {}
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


EARLY = ev.OUT.parent / "mtp-early"
INTERVAL = {"normal": 0, "every10": 10, "every5": 5}


TILED = ev.OUT.parent / "mtp-bf16-tiles"
TILES = {"normal": 8, "tiles32": 32}


def vector_calls(calls, mode):
    ev.check(mode in TILES, "Unknown tile policy")
    hit = {
        "capture_vzip" + ("_tiled" if mode == "tiles32" else "") + "_" + side: 40
        for side in ("up", "down")
    }
    ev.check(
        {k: v for k, v in calls.items() if k.startswith("capture_vzip")} == hit,
        "Wrong BF16 expert graph",
    )


BUFFERED = ev.OUT.parent / "mtp-buffered"
BUFFERS = {4: 16, 8: 12}
WINDOWS = ("normal", "pending")


def methods(tiles, buffered):
    return WINDOWS if buffered else TILES if tiles else INTERVAL


def experiment(deep, early, tiles=False, buffered=False):
    if buffered:
        ev.check(not (deep or tiles or early), "Use the buffered experiment alone")
        return (("normal", "a"), ("pending", "a"), ("pending", "b"), ("normal", "b"))
    if tiles:
        ev.check(not deep and not early, "Use one cohort experiment")
        return (("normal", "a"), ("tiles32", "a"), ("tiles32", "b"), ("normal", "b"))
    if early:
        ev.check(not deep, "Use the early-stream experiment on its own")
        keys = list(INTERVAL)
        return tuple(
            (key, arm)
            for arm, names in (("a", keys), ("b", keys[::-1]))
            for key in names
        )
    return sequence(deep)


def setup(profile, width, deep, early, tiles=False, buffered=False):
    if buffered:
        ev.check(
            not (early or deep or tiles) and profile in PROFILES and width in DEEP,
            "Unexpected buffer configuration",
        )
        return config(profile, width, deep=True) | {
            "shared_qo": True,
            "shared_routes": True,
            "bf16_tiles": profile == base.DENSE,
            "limit": BUFFERS[width],
        }
    if tiles:
        ev.check(
            not early and not deep and profile == base.DENSE and width in DEEP,
            "Expected the lossless 32-position trial",
        )
        return config(profile, width, deep=True) | {
            "expert_tiles": TILES,
            "shared_qo": True,
            "shared_routes": True,
        }
    if early:
        ev.check(width == 8 and not deep, "Use early streaming at width eight")
        return config(profile, width, deep=True) | {
            "intervals": INTERVAL,
            "shared_qo": True,
            "shared_routes": True,
            "staged": profile == base.W3,
        }
    return config(profile, width, deep=deep)


def schedule(item, gold, mode):
    # A zero is legal only before admission or after completion.
    interval = INTERVAL[mode]
    k = item["prefix_steps"]
    ev.check(
        type(k) is int and k == (40 // interval if interval else 0),
        "Unexpected first-group steps",
    )
    rows = item["commits"]
    ev.check(
        isinstance(rows, list) and k < len(rows) < base.LIMIT + k and len(gold) == 8,
        "Missing verifier steps",
    )
    remaining = [v["tokens"] - 1 for v in gold]
    sequence = [[] for _ in gold]
    for i, row in enumerate(rows):
        ev.check(
            type(row) is str
            and len(row) == 8
            and row.isascii()
            and row.isdigit()
            and row != "00000000",
            "Wrong commit width",
        )
        for j, value in enumerate(row):
            take = int(value)
            active = remaining[j] > 0 and (j < 4 or i >= k)
            ev.check(
                (take > 0) == active and take <= min(4, remaining[j]),
                "Missing or early commit",
            )
            if take:
                sequence[j].append(take)
            remaining[j] -= take
    ev.check(not any(remaining), "Incomplete verification")
    return sequence


def pauses(clients):
    from itertools import pairwise

    first, rest = clients[:4], clients[4:]

    def median_first(rows):
        return median(r["chunks"][0] for r in rows) / 1e6

    intervals = [[(b - a) / 1e6 for a, b in pairwise(row["chunks"])] for row in first]
    return {
        "first_ms": median_first(first),
        "rest_ms": median_first(rest),
        "second_gap_ms": median(q[0] for q in intervals),
        "max_gap_ms": median(max(q) for q in intervals),
        "first_finish_ms": median(r["elapsed"] for r in first) / 1e6,
        "rest_finish_ms": median(r["elapsed"] for r in rest) / 1e6,
    }


def early_compare(
    cell, passes, anchor, release, profile, *, tiles=False, buffered=False
):
    policies = methods(tiles, buffered)
    joint = tiles or buffered
    names = base.names(cell)
    ev.check(
        (cell[0] in DEEP if joint else cell[0] == 8)
        and [(p["mode"], p["round"]) for p in passes]
        == list(experiment(False, not joint, tiles, buffered)),
        "Invalid interleaving order",
    )
    expected = {
        r["name"]: base.burst(
            r, anchor["inputs"][r["name"]], anchor["proof"][r["name"]]
        )["text"]
        for r in anchor["runs"]
        if r["name"] in names
    }
    graphs = {}
    histories = {}
    observations = {tag: {} for tag in policies}
    for run in passes:
        mode, arm, g = run["mode"], run["round"], run["graph"]
        pending = buffered and mode == "pending"
        capture(g, profile, cell[0], "deep", pending=pending)
        if joint:
            if buffered:
                ev.check(
                    type(g["limit"]) is int
                    and g["limit"] == (BUFFERS[cell[0]] if pending else 0),
                    "Unexpected state checkpoint interval",
                )
                if profile == base.DENSE:
                    vector_calls(g["calls"], "tiles32")
            else:
                vector_calls(g["calls"], mode)
            ev.check("prefix_windows" not in g, "Unexpected interleaving")
        elif INTERVAL[mode]:
            capture(g | {"windows": g["prefix_windows"]}, profile, 4, "mtp")
        else:
            ev.check(g["prefix_windows"] == {}, "Unexpected early graph")
        ev.check(graphs.setdefault(mode, g) == g, "Changed graph")
        ev.check([r["name"] for r in run["runs"]] == names, "Reordered bursts")
        verified = run["checked"]
        ev.check(
            (verified is None if arm == "b" else set(verified) == set(names)),
            "Wrong proof order",
        )
        for r in run["runs"]:
            key = r["name"]
            gold = anchor["proof"][key]
            if joint:
                ev.check(r["prefix_steps"] == 0, "Unexpected early steps")
                seq = r["commits"]
                steps(seq, gold, cell[0], deep=True)
            else:
                seq = schedule(r, gold, mode)
            ev.check(
                r["proof"] == ev.fingerprint(gold)
                and histories.setdefault(key, seq) == seq,
                "Changed accepted slots or proof",
            )
            if arm == "a":
                ev.check(
                    verified[key]
                    == {"prefix_steps": r["prefix_steps"], "commits": r["commits"]},
                    "Proof differs from timed schedule",
                )
            points = base.burst(r, anchor["inputs"][key], gold)
            ev.check(points["text"] == expected[key], "Changed text")
            observations[mode][arm, key] = (
                points
                | ({} if joint else pauses(r["clients"]))
                | {"steps": len(r["commits"])}
            )
    report = {}
    baseline = observations["normal"]
    for mode, cases in observations.items():
        measured = [(a, name) for a in base.ARMS for name in names[1:]]
        metrics = (
            *base.KEYS,
            "first_ms",
            "rest_ms",
            "second_gap_ms",
            "max_gap_ms",
            "first_finish_ms",
            "rest_finish_ms",
            "steps",
        )
        if joint:
            metrics = (*base.KEYS, "steps")
        medians = {k: median(cases[j][k] for j in measured) for k in metrics}
        # Keep paired differences for each burst. A zero text gap is
        # a valid observation and must never be used as a denominator.
        diffs = {k: [cases[j][k] - baseline[j][k] for j in measured] for k in metrics}
        gaps = sorted(
            (b - a) / 1e6
            for run in passes
            if run["mode"] == mode
            for r in run["runs"][1:]
            for cli in r["clients"]
            for a, b in zip(cli["chunks"], cli["chunks"][1:])
        )
        report[mode] = {
            "median": medians,
            "paired": diffs,
            "population": base.aggregate(cell, cases, release["launches"]),
            "all_text_gap_p95_ms": gaps[(95 * len(gaps) - 1) // 100],
        }
    return report


def audit(
    d,
    a,
    profile,
    cell,
    release,
    anchor,
    *,
    deep=False,
    early=False,
    tiles=False,
    buffered=False,
):
    width = cell[0]
    ref = ev.read(a.records / "reference.json")
    retrieval_check.provenance(d, ref, SOURCE, a.git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == profile
        and d["width"] == width
        and d["anchor"] == anchor["verified"]
        and d["config"] == setup(profile, width, deep, early, tiles, buffered)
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
    if early or tiles or buffered:
        results = early_compare(
            cell, d["passes"], anchor, release, profile, tiles=tiles, buffered=buffered
        )
    else:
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
        phase = p.add_mutually_exclusive_group()
        phase.add_argument(
            "--buffered",
            action="store_true",
            help="Compare eager state writes against accepted FP32 factors",
        )
        phase.add_argument(
            "--bf16-tiles",
            action="store_true",
            help="Compare 8- and 32-slot paired BF16 jobs",
        )
        phase.add_argument(
            "--early",
            action="store_true",
            help="Compare decoding during the second prompt group",
        )
        phase.add_argument(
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
        a.folder = (
            BUFFERED
            if a.buffered
            else TILED
            if a.bf16_tiles
            else EARLY
            if a.early
            else LARGE
            if a.deep
            else OUT
        )
    for profile in [base.DENSE] if a.bf16_tiles else a.profiles:
        release, anchor = anchors(a, profile)
        table = {}
        for cell in base.members("many"):
            w = cell[0]
            if a.early and w != 8:
                continue
            d = ev.read(a.folder / filename(profile, w))
            result = table[str(w)] = audit(
                d,
                a,
                profile,
                cell,
                release,
                anchor,
                deep=a.deep,
                early=a.early,
                tiles=a.bf16_tiles,
                buffered=a.buffered,
            )
            if a.early or a.bf16_tiles or a.buffered:
                policies = methods(a.bf16_tiles, a.buffered)
                print(profile, w, {name: result[name]["median"] for name in policies})
            else:
                print(profile, w, result["ratios"], result["steps"])
        out = a.folder / f"{profile}-summary.json"
        if a.write:
            out.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
        ev.check(ev.read(out) == table, "Stale MTP summary")


if __name__ == "__main__":
    main()
