"""Check FIFO admissions, the exact holdout outputs, and both crossover passes."""

import argparse
import csv
import io
import json
from pathlib import Path

import batch_check as batch
import evidence as ev
import final_summary
import many_check as many

OUT = ev.OUT.parent / "refill"
ORDER = "ABCDDCBA"
METHODS = {"A": (25, False), "B": (25, True), "C": (50, True), "D": (50, False)}
SOURCES = many.SOURCES | {"refill_check.py", "refill_run.py"}
SPLITS = {"kmmlu": (0, 250, 32), "math": (250, 450, 384)}


def condition(method, idle):
    if idle:
        return 50, method in ("C", "D"), method in ("B", "C")
    return *METHODS[method], False


def inputs(name, step):
    a, b, _ = SPLITS[name]
    return list(range(a, b)) if step < 4 else list(reversed(range(a, b)))


def plan(width, refill, lengths):
    """An independent event simulation from known lengths, for audit only."""
    ev.check(
        type(width) is int
        and width >= 2
        and len(lengths) >= width
        and not len(lengths) % width
        and type(refill) is bool
        and all(type(n) is int and n > 0 for n in lengths),
        "Invalid queue geometry",
    )
    free = [0] * width
    events = []
    while len(events) < len(lengths):
        first = min(free)
        slots = [s for s, t in enumerate(free) if t == first]
        for slot in slots:
            if len(events) == len(lengths):
                break
            last = first + lengths[len(events)] - 1
            free[slot] = last
            events.append((slot, first, last))
        if not refill:
            free = [max(free)] * width
    return events, max(free)


def percentile(values, fraction):
    # Nearest rank. Never average a percentile across unequal request sets.
    import math

    return sorted(values)[math.ceil(fraction * len(values)) - 1]


def masks(schedule, steps):
    """Recover each live word using only independently simulated admissions."""
    bits = [0] * steps
    for slot, begin, end in schedule:
        for step in range(begin, end):
            bit = 1 << slot
            ev.check(not bits[step] & bit, "Two live requests in the same slot")
            bits[step] |= bit
    return [f"{word:016x}" for word in bits]


def audit_segment(
    segment, labels, indices, limit, width, refill, *, skip=False, replays=None, ahead=0
):
    reference = [labels[i] for i in indices]
    schedule, steps = plan(width, refill, [x["length"] for x in reference])
    ev.check(
        segment["limit"] == limit
        and segment["steps"] == steps
        and segment["screened"]
        == (steps * width if replays is None else replays["positions"])
        and all(
            type(segment[k]) is int for k in ("limit", "steps", "screened", "total_ns")
        )
        and segment["total_ns"] > 0,
        "Wrong queue limit or work",
    )
    ev.check(
        ("live_masks" in segment) == skip
        and (
            not skip
            or segment["live_masks"]
            == (masks(schedule, steps) if replays is None else replays["live_masks"])
        ),
        "Wrong live expert mask",
    )
    last_by_slot = [0] * width
    prev_admission = 0
    previous = previous_first = 0
    groups = {}
    for j, (row, i, gold, event) in enumerate(
        zip(segment["items"], indices, reference, schedule, strict=True)
    ):
        slot, first, last = event
        begin, one, end = (row[k] for k in ("start_ns", "first_ns", "last_ns"))
        admitted = begin
        if ahead:
            admitted = row["admit_ns"]
            ev.check(
                type(admitted) is int
                and type(row["prepared_step"]) is int
                and row["prepared_step"] == schedule[j - j % ahead][1]
                and one <= admitted <= segment["total_ns"]
                and prev_admission <= admitted
                and (first == last or admitted <= end),
                "Wrong preparation or decode admission order",
            )
            prev_admission = admitted
        ev.check(
            all(
                type(row[k]) is int
                for k in (
                    "slot",
                    "first_step",
                    "last_step",
                    "position",
                    "tokens",
                    "start_ns",
                    "first_ns",
                    "last_ns",
                )
            )
            and (row["slot"], row["first_step"], row["last_step"]) == event
            and row["position"] == i
            and row["tokens"] == gold["length"] <= limit
            and row["output_sha256"] == gold["output_sha256"]
            and last_by_slot[slot] <= admitted
            and begin <= one <= end <= segment["total_ns"]
            and previous <= begin
            and previous_first <= one
            and (first == last) == (one == end),
            "Wrong order, same-slot collision, changed tokens or invalid clock",
        )
        if not refill:
            ev.check(
                groups.setdefault(j // width, (begin, one)) == (begin, one),
                "Different static group arrival",
            )
        last_by_slot[slot] = max(admitted, end)
        previous = begin
        previous_first = one


def stats(segments, labels, width):
    items = [item for s in segments for item in s["items"]]
    total = sum(s["total_ns"] for s in segments) / 1e9
    correct = sum(labels[r["position"]]["correct"] for r in items)
    tokens = sum(r["tokens"] for r in items)
    useful = tokens - len(items)
    steps = sum(s["steps"] for s in segments)
    positions = sum(s["screened"] for s in segments)
    ev.check(
        0 < useful <= positions <= steps * width, "Invalid count of screened positions"
    )
    result = {
        "requests": len(items),
        "correct": correct,
        "tokens": tokens,
        "useful": useful,
        "steps": steps,
        "positions": positions,
        "utilization": useful / positions,
        "wall_seconds": total,
        "wall_tok_s": tokens / total,
        "seconds_per_correct": total / correct if correct else None,
    }
    for k in ("first", "last"):
        values = [r[k + "_ns"] / 1e6 for r in items]
        for pct in (50, 95):
            result[f"{k}_ms_p{pct}"] = percentile(values, pct / 100)
    return result


def check_pass(run, step, labels, storage, *, idle=False):
    method = ORDER[step]
    width, refill, skip = condition(method, idle)
    ev.check(
        type(run["step"]) is int
        and run["step"] == step
        and run["method"] == method
        and type(run["width"]) is int
        and run["width"] == width
        and run["refill"] is refill
        and ("skip_idle" in run) == idle
        and (not idle or run["skip_idle"] is skip)
        and many.positive(run["setup_s"])
        and type(run["peak_bytes"]) is int
        and run["peak_bytes"] > storage
        and run["times"].keys() == SPLITS.keys()
        and ("full" in run) == (step < 4),
        "Different run, graph, or proof schedule",
    )
    proof = []
    for name, (_, _, limit) in SPLITS.items():
        indices = inputs(name, step)
        audit_segment(
            run["times"][name], labels, indices, limit, width, refill, skip=skip
        )
        proof.extend(many.natural_case(indices, labels))
    if step < 4:
        ev.check(
            run["full"] == ev.fingerprint(proof), "Different natural vocabulary scores"
        )


def validate(data, base, target, answers, *, git, idle=False):
    batch.header(data, target, git, sources=SOURCES)
    ev.check(
        base["profile"] == "reference"
        and data["profile"] == target["profile"] == "lossless-plus"
        and data["weights"] == target["weights"]
        and data["answers_sha256"] == answers["verified"]
        and len(data["runs"]) == len(ORDER),
        "Different model, labels or number of passes",
    )
    many.layout(data, target)
    labels = answers["results"]
    totals = {}
    for step, run in enumerate(data["runs"]):
        check_pass(run, step, labels, data["storage"]["total"], idle=idle)
    for key in METHODS:
        width, _, skip = condition(key, idle)
        runs = [r for r in data["runs"] if r["method"] == key]
        results = {"peak_bytes": max(r["peak_bytes"] for r in runs)}
        for split in ("all", *SPLITS):
            names = tuple(SPLITS) if split == "all" else (split,)
            groups = [[r["times"][k] for k in names] for r in runs]
            results[split] = {
                "passes": [stats(s, labels, width) for s in groups],
                "total": stats(groups[0] + groups[1], labels, width),
            }
            if idle:
                for item in [*results[split]["passes"], results[split]["total"]]:
                    item["routed_positions"] = (
                        item["useful"] if skip else item["positions"]
                    )
        totals[key] = results
    comparisons = {}
    for pair in ("DC", "AB", "BC", "AD"):
        comparisons[pair] = {}
        for name in ("all", *SPLITS):
            a, b = (totals[k][name] for k in pair)
            comparisons[pair][name] = {
                field: {
                    "total": b["total"][field] / a["total"][field],
                    "passes": [
                        y[field] / x[field]
                        for x, y in zip(a["passes"], b["passes"], strict=True)
                    ],
                }
                for field in ("wall_tok_s", "positions", "first_ms_p50", "last_ms_p95")
            }
    return {
        "summary": totals,
        "comparisons": comparisons,
        "timed_requests": len(labels) * len(ORDER),
        "proof_requests": len(labels) * len(METHODS),
        "raw_logits": sum(x["length"] for x in labels) * ev.V * len(METHODS),
        "unique_questions": len(labels),
    }


def table(totals, *, idle=False, compact=False):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    fields = list(totals["A"]["all"]["total"])
    extra = ["skip_idle", "compact_tail"] if compact else ["skip_idle"] if idle else []
    writer.writerow(["method", "width", "refill", *extra, "split", "pass", *fields])
    for key in totals:
        width, refill, skip = (50, True, True) if compact else condition(key, idle)
        for name in ("all", *SPLITS):
            result = totals[key][name]
            for tag, metric in zip(
                ("original", "reverse", "pooled"),
                [*result["passes"], result["total"]],
                strict=True,
            ):
                writer.writerow(
                    [
                        key,
                        width,
                        int(refill),
                        *([int(skip)] if idle or compact else []),
                        *([int(key == "B")] if compact else []),
                        name,
                        tag,
                        *(metric[k] for k in fields),
                    ]
                )
    return out.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--holdout", type=Path, default=final_summary.DEST)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    groups = p.add_mutually_exclusive_group()
    groups.add_argument(
        "--compact-tail",
        action="store_true",
        help="Verify the ABBA shrinking-queue experiment",
    )
    groups.add_argument(
        "--idle", action="store_true", help="Verify the 50-slot live expert crossover"
    )
    a = p.parse_args()
    if a.compact_tail and a.folder == OUT:
        a.folder = OUT.parent / "drain"
    if a.idle and a.folder == OUT:
        a.folder = OUT.parent / "idle"
    refs = many.controls(a.records, a.holdout, a.git)
    data = ev.read(a.folder / "runs.json")
    if a.compact_tail:
        import drain_check

        result = drain_check.validate(data, *refs, git=a.git)
    else:
        result = validate(data, *refs, git=a.git, idle=a.idle)
    report = table(result["summary"], idle=a.idle, compact=a.compact_tail)
    for file, text in [
        ("summary.json", json.dumps(result, indent=2, allow_nan=False) + "\n"),
        ("summary.csv", report),
    ]:
        path = a.folder / file
        if a.write:
            path.write_text(text)
        ev.check(path.read_text() == text, "Stale " + file)
    print(report, end="")


if __name__ == "__main__":
    main()
