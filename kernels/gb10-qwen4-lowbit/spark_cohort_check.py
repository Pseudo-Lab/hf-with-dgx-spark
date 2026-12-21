"""Verify grouped MTP3 against the three public eight-request code rounds."""

import argparse
import json
from pathlib import Path
from statistics import median

import cohort_check as cohort
import evidence as ev
import retrieval_check
import search_check
import spark_local_check as ctrl

OUT = ctrl.OUT.parent / "spark-cohort"
SOURCES = (
    cohort.SOURCE
    | ctrl.SOURCES
    | {
        "spark_cohort_run.py",
        "spark_cohort_check.py",
        "torch-ext/gb10_qwen4_lowbit/concurrent_mtp.py",
        "torch-ext/gb10_qwen4_lowbit/prefill_group.py",
    }
)
WIDTH = 8
GROUPS = (4, 8)
ROUNDS = tuple((t, i) for w, t, i in ctrl.waves() if w == WIDTH)
LIMIT = ctrl.LIMIT
PROFILES = cohort.PROFILES


def config(name):
    # Keep the full head for scoring and timing, including lossless BF16.
    c = cohort.setup(name, WIDTH, False, False, buffered=True)
    c["settings"]["screen_head"] = False
    # The 4-bit index in the BF16 preset is valid only for screened logits.
    c["settings"].pop("screen_bits", None)
    return {k: v for k, v in c.items() if k not in {"group", "depth", "series"}} | {
        "prefill": list(GROUPS),
        "max_length": 256,
        "effort": "low",
        "greedy": True,
        "max_new_tokens": LIMIT,
    }


def baseline(a, name):
    refs = ctrl.fidelity.reference(a, name)
    control = ev.read(ctrl.OUT / (name + ".json"))
    ctrl.audit(control, name, refs, a.git)
    if name == ctrl.fidelity.EXACT:
        r = ctrl.fidelity.REF
        native = ev.read(ctrl.OUT / (r + ".json"))
        ctrl.audit(native, r, ctrl.fidelity.reference(a, r), a.git)
        ctrl.compare(control, native)
    return control, refs


def sequence():
    # Reverse the first group for the second pass of every round.
    for first in GROUPS:
        for t, _ in ROUNDS:
            a = first if t % 2 else 12 - first
            b = 12 - a
            for g in (a, b, b, a):
                yield t, g


def calls(width):
    ev.check(type(width) is int and width in GROUPS, "Wrong prompt group")
    return 40 * (WIDTH // width)


def output(rows):
    return [{"tokens": row["tokens"], "output": row["output"]} for row in rows]


def proof(item, control, t, g):
    expected = [[j, 0, LIMIT - 1] for j in range(WIDTH)]
    ev.check(
        item["round"] == t
        and item["group"] == g
        and item["plans"] == calls(g)
        and item["slots"] == expected
        and item["proof"] == control
        and all(r["tokens"] == LIMIT for r in control),
        "Changed grouping, slot order, IDs, logits or final cache",
    )
    return cohort.steps(item["commits"], control, WIDTH, deep=True, limit=LIMIT)


def check_clocks(rows, gold, complete):
    times = {k: [] for k in gold}
    for (t, g), row in zip(sequence(), rows, strict=True):
        p = gold[t, g]
        ns = row["ns"]
        ev.check(
            row["group"] == g
            and row["round"] == t
            and type(ns) is int
            and 0 < ns < 10**12,
            "Incorrect paired timing order or time",
        )
        if complete:
            ev.check(
                row["ids"] == output(p["proof"]) and row["commits"] == p["commits"],
                "Different ID-only output or accepted prefix",
            )
        else:
            ev.check(row["slots"] == WIDTH, "Incomplete prefill")
        times[t, g].append(ns)
    return times


def rates(times, total):
    table = {}
    for g in GROUPS:
        med = [median(times[t, g]) for t, _ in ROUNDS]
        rows = [n for t, _ in ROUNDS for n in times[t, g]]
        r = [total * 1e9 / n for n in med]
        table[str(g)] = {
            "ms": [n / 1e6 for n in med],
            "samples": len(rows),
            "median_ms": median(med) / 1e6,
            "sum_s": sum(rows) / 1e9,
            "rates": r,
            "median": median(r),
            "pooled": total * len(rows) * 1e9 / sum(rows),
        }
    # Match adjacent A/B and B/A calls within round, never across rounds.
    pairs = [
        (x, y) for t, _ in ROUNDS for x, y in zip(times[t, 4], times[t, 8], strict=True)
    ]
    return table | {
        "wins": sum(y < x for x, y in pairs),
        "paired_p50": median((x - y) / x for x, y in pairs),
        "reduction": 1 - table["8"]["sum_s"] / table["4"]["sum_s"],
    }


def audit(d, name, control, refs, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == name
        and d["config"] == config(name)
        and d["inputs"] == control["inputs"]
        and d["rig"] == ctrl.s.RIG
        and d["reference"] == control["verified"]
        and d["checkpoint"] == refs[3]
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Wrong code benchmark, model or build",
    )
    graph = d["graph"]
    cohort.capture(graph, name, WIDTH, "deep", pending=True)
    ev.check(graph["limit"] == cohort.BUFFERS[WIDTH], "Wrong commit buffer")
    if name == cohort.base.DENSE:
        cohort.vector_calls(graph["calls"], "tiles32")
    gold = {}
    plans = {}
    size = 0
    for g in GROUPS:
        for t, index in ROUNDS:
            item = d["verified_runs"][len(gold)]
            rows = control["serial"][index]
            inputs = control["inputs"][index]
            n = proof(item, rows, t, g)
            ev.check(
                plans.setdefault(t, n) == n
                and item["commits"] == gold.get((t, 4), item)["commits"],
                "Grouping changed accepted prefixes",
            )
            gold[t, g] = item
            if g == 4:
                size += sum(
                    ctrl.proof(m, row) for m, row in zip(inputs, rows, strict=True)
                )
    ev.check(len(gold) == len(d["verified_runs"]) == 6, "Expected every proof once")
    clocks = check_clocks(d["complete"], gold, True)
    prompt = check_clocks(d["prompt"], gold, False)
    n = WIDTH * LIMIT
    return {
        "sha": d["verified"],
        "primary_rounds": len(ROUNDS),
        "ids": n * len(ROUNDS),
        "fp32_logits": n * len(ROUNDS) * ev.V,
        "cache": size,
        "replays": [plans[t][0] for t, _ in ROUNDS],
        "steps_per_replay": sum(x[2] for x in plans.values())
        / (WIDTH * sum(x[0] for x in plans.values())),
        "tokens_per_active_slot": sum(x[2] for x in plans.values())
        / sum(x[1] for x in plans.values()),
        "direct": ctrl.summary(control)["8"],
        "complete": rates(clocks, n),
        "prefill": rates(prompt, WIDTH),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ctrl.queue.args(parser)
    parser.add_argument("folder", nargs="?", type=Path, default=OUT)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--git", action="store_true")
    a = parser.parse_args()
    result = {}
    for name in PROFILES:
        control, refs = baseline(a, name)
        d = ev.read(a.folder / (name + ".json"))
        result[name] = audit(d, name, control, refs, a.git)
        print(name, result[name]["ids"], result[name]["complete"]["8"]["median"])
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.fingerprint(result) == ev.fingerprint(ev.read(path)), "Stale summary")


if __name__ == "__main__":
    main()
