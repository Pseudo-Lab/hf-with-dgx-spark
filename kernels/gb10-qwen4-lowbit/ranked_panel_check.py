"""Compare split and joint sparse verification on unchanged target scores."""

import argparse
import csv
import io
from pathlib import Path
from statistics import median

import evidence as ev
import ranked_inputs as text
import ranked_suffix_check as ranked
import retrieval_check
import search_check

SOURCES = ranked.SOURCES | {"ranked_panel_run.py", "ranked_panel_check.py"}
ARMS = ("split", "joint")
INDEX = ("torch", "rust")
STRIPED = ("plain", "striped")
GATHER = ("striped", "gather")
LONG = (16384, 32768)


def feature(index, striped, gather):
    ev.check(
        all(type(v) is bool for v in (index, striped, gather))
        and sum((index, striped, gather)) <= 1,
        "Change one feature at a time",
    )
    if gather:
        return GATHER, "gather"
    if striped:
        return STRIPED, "striped"
    if index:
        return INDEX, "index"
    return ARMS, "panels"


def inner(cap, widths):
    ev.check(cap in LONG, "Expected a long gathered suffix")
    a = [0, 0, 0]
    for width, count in widths:
        unit = 2 if cap == 32768 or width >= 4 else width
        full, tail = divmod(width, unit)
        a[unit - 1] += full * count
        if tail:
            a[tail - 1] += count
    return a


def gather_placement(graphs, cap):
    # Both graphs must share the physical key order. Only one may
    # launch compact queries. Count actual inner widths (1, 2 or 3).
    active = [3 * len(LAYERS)] * 8 + [
        3 * len(LAYERS) * sum(w // 16 for w in ranked.WIDE)
    ]
    both = {k: active for k in GATHER}
    want = {
        "attention": both,
        "index": both,
        "striped": both,
        "gathered": {
            "striped": [0, 0, 0],
            "gather": inner(cap, zip(WIDTHS, active, strict=True)),
        },
    }
    ev.check(
        graphs == want
        and all(
            type(n) is int
            for pair in graphs.values()
            for counts in pair.values()
            for n in counts
        ),
        "Missing gather calls or changed baseline",
    )


WIDTHS = (*range(1, 9), 16)


def plan(arms):
    return (*arms, *reversed(arms), *reversed(arms), *arms)


def orders(arms):
    return (arms, arms[::-1]) * 6


PLAN = plan(ARMS)
ORDERS = orders(ARMS)
REPEATS = 4
LAYERS = tuple(range(3, 40, 4))


def placement(graphs):
    ev.check(
        set(graphs) == set(ARMS)
        and all(
            len(x) == 2 and all(type(n) is int and n >= 0 for n in x)
            for x in graphs.values()
        ),
        "Missing graph counts",
    )
    short, wide = graphs["joint"]
    previous, other = graphs["split"]
    # Each block is launched twice to warm up and once to capture, in
    # each of ten sparse layers. The short block is shared by both arms.
    rows = len(LAYERS) * 3 * sum(w // 16 for w in ranked.WIDE)
    ev.check(
        short >= 30 and wide == rows and previous == 2 * rows and other == 0,
        "Unexpected sparse launch pattern",
    )


def index_placement(graphs, *, striped=False):
    # Two warmups and one capture in ten sparse layers. The linked
    # 32, 64, 128-position blocks use 16-wide calls internally.
    expected = [3 * len(LAYERS)] * 8 + [
        3 * len(LAYERS) * sum(w // 16 for w in ranked.WIDE)
    ]
    empty = [0] * len(WIDTHS)
    if striped:
        want = {
            "attention": {"plain": expected, "striped": expected},
            "index": {"plain": expected, "striped": expected},
            "striped": {"plain": empty, "striped": expected},
        }
    else:
        want = {
            "attention": {"torch": expected, "rust": expected},
            "index": {"torch": empty, "rust": expected},
        }
    ev.check(
        graphs == want
        and all(
            type(n) is int
            for mode in graphs.values()
            for counts in mode.values()
            for n in counts
        ),
        "Missing index or attention calls",
    )


def probe(row, arms=ARMS):
    layers = row["layers"]
    ev.check([d["layer"] for d in layers] == list(LAYERS), "Missing attention layer")
    for d in layers:
        for field in ("projections", "prefix"):
            ev.sha(d[field])
        ev.check(
            len(d["serial"]) == 2 and d["serial"] == d[arms[0]] == d[arms[1]],
            "Changed attention or prefix bits",
        )
        for digest in d["serial"]:
            ev.sha(digest)
    times = row["times_us"]
    ev.check(
        times.keys() == set(arms)
        and all(
            len(v) == len(ORDERS) and all(ev.finite(t) and t > 0 for t in v)
            for v in times.values()
        ),
        "Missing CUDA pairs",
    )


def trials(runs, control, comparison, arms=ARMS):
    ev.check([r["arm"] for r in runs] == list(plan(arms)), "Wrong order")
    # Verify the same full ledger, not just its length and final acceptance.
    ranked.check_runs(runs, control, False, ("mixer",) * len(PLAN))
    for row in runs:
        for task, sample in row["samples"].items():
            ev.check(
                all(
                    sample[k] == comparison[task][k]
                    for k in ("events", "series_blocks", "wide_projected")
                ),
                "Different proposal or acceptance sequence",
            )


def verify(
    data, base, ref, prior, cap, *, git, index=False, striped=False, gather=False
):
    arms, part = feature(index, striped, gather)
    retrieval_check.provenance(data, base, SOURCES, git, builds=search_check.BUILDS)
    control = ref["proof"]["reference"]
    ev.check(
        len({b["kernel"]["commit"] for b in data["build"].values()}) == 1
        and data["reference"] == ref["verified"]
        and data["prior"] == prior["verified"]
        and data["mode"] == ("mixer" if part == "panels" else part)
        and data["capacity"] == cap
        and data["prompts"] == text.metadata(cap)
        and data["traces"] == ev.fingerprint(base["traces"])
        and data["draft_bytes"] == prior["draft_bytes"]
        and data["proof"] == {k: control for k in arms}
        and type(data["peak"]) is int
        and data["peak"] > 0,
        "Changed environment, scores, responses or caches",
    )
    if index or striped or gather:
        if gather:
            gather_placement(data["graphs"], cap)
        else:
            index_placement(data["graphs"], striped=striped)
        eights = data["graphs"]["index"][arms[1]][WIDTHS.index(8)]
    else:
        placement(data["graphs"])
        eights = data["graphs"]["joint"][0]
    ev.check(
        data["layout"] == {**prior["layout"], "ranked_eights": eights},
        "Unexpected projection, mixer, or decoder layout",
    )
    comparison = next(r["samples"] for r in prior["runs"] if r["method"] == "mixer")
    trials(data["runs"], control, comparison, arms)
    ids = data["table_ids"]
    ev.tokens(ids, control["table"]["tokens"])
    ev.check(
        len(ids) >= 17 and ev.fingerprint(ids) == control["table"]["output"],
        "Changed table continuation",
    )
    probe(data["probe"], arms)


def paired(values, arms=ARMS):
    a, b = (values[k] for k in arms)
    ratio = [x / y for x, y in zip(a, b, strict=True)]
    return {
        arms[0] + "_us": median(a),
        arms[1] + "_us": median(b),
        "median_ratio": median(ratio),
        "min_ratio": min(ratio),
        "max_ratio": max(ratio),
        "wins": sum(t > 1 for t in ratio),
        "pairs": len(ratio),
    }


def summarize(data, arms=ARMS):
    cap = data["capacity"]
    times = data["probe"]["times_us"]
    yield {"cap": cap, "task": "attention", **paired(times, arms)}
    for task in text.rows(cap):
        samples = [run["samples"][task] for run in data["runs"]]
        for name in ("decode", "total"):
            by_arm = {k: [] for k in arms}
            for arm, row in zip(plan(arms), samples, strict=True):
                # Store microseconds per token, pair adjacent runs in the crossover.
                ns, n = (
                    (row["last_ns"] - row["first_ns"], row["tokens"] - 1)
                    if name == "decode"
                    else (row["total_ns"], row["tokens"])
                )
                by_arm[arm].append(ns / (n * 1000))
            yield {"cap": cap, "task": task + "-" + name, **paired(by_arm, arms)}


def matched_inputs(earlier, current):
    def signature(d):
        return [
            [row[key] for key in ("layer", "prefix", "projections", "serial")]
            for row in d["probe"]["layers"]
        ]

    ev.check(
        signature(earlier) == signature(current)
        and earlier["table_ids"] == current["table_ids"],
        "Changed the replayed Qwen4 projection inputs or single-step outputs",
    )


def report(
    folder, records, caps, *, git, write, index=False, striped=False, gather=False
):
    _, part = feature(index, striped, gather)
    if gather:
        ev.check(all(v in LONG for v in caps), "Expected a long gathered suffix")
    base = ev.read(records / "reference.json")
    ev.validate(base, base)
    results = []
    for cap in caps:
        ref, prior, data = (
            ev.read(folder / f"{cap}-{name}.json")
            for name in ("reference", "mixer", "panels")
        )
        ranked.verify(ref, base, None, cap, git=git)
        ranked.verify(prior, base, ref, cap, git=git)
        verify(data, base, ref, prior, cap, git=git)
        if index or striped or gather:
            later = ev.read(folder / f"{cap}-index.json")
            verify(later, base, ref, prior, cap, git=git, index=True)
            matched_inputs(data, later)
            if striped or gather:
                packed = ev.read(folder / f"{cap}-striped.json")
                verify(packed, base, ref, prior, cap, git=git, striped=True)
                matched_inputs(later, packed)
                if gather:
                    gathered = ev.read(folder / f"{cap}-gather.json")
                    verify(gathered, base, ref, prior, cap, git=git, gather=True)
                    matched_inputs(packed, gathered)
                    results.extend(summarize(gathered, GATHER))
                else:
                    results.extend(summarize(packed, STRIPED))
            else:
                results.extend(summarize(later, INDEX))
        else:
            results.extend(summarize(data))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=results[0], lineterminator="\n")
    w.writeheader()
    w.writerows(results)
    print(buf.getvalue(), end="")
    if tuple(caps) == (LONG if gather else tuple(text.LENGTH)):
        path = folder / f"{part}.csv"
        if write:
            path.write_text(buf.getvalue())
        ev.check(
            path.read_bytes() == buf.getvalue().encode(), "Stale ranked panel times"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=ranked.OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--capacity", type=int, choices=text.LENGTH)
    options = p.add_mutually_exclusive_group()
    options.add_argument(
        "--gather",
        action="store_true",
        help="Compare long striped queries with and without ballot compaction.",
    )
    options.add_argument(
        "--striped",
        action="store_true",
        help="Compare the original and striped K layouts with ordered Rust indexing.",
    )
    options.add_argument(
        "--index",
        action="store_true",
        help="Compare split cuBLAS calls to ordered Rust index dots.",
    )
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    report(
        a.folder,
        a.records,
        [a.capacity] if a.capacity else LONG if a.gather else text.LENGTH,
        index=a.index,
        striped=a.striped,
        gather=a.gather,
        git=a.git,
        write=a.write,
    )
