"""Independently reconstruct every shrinking-graph replay from original lengths."""

from collections import Counter

import batch_check as batch
import evidence as ev
import many_check as many
import refill_check as fifo

SOURCES = fifo.SOURCES | {"drain_check.py"}
ORDER = "ABBA"
WIDTH = 50
PREFILL = 8
TIERS = (2, 7, 13, 26, 50)


def schedule(events, steps, enabled):
    # The FIFO simulation describes original slots for all admissions.
    # Once all inputs are in, update request -> current slot independently.
    end_of_input = events[-1][1]
    positions = {i: e[0] for i, e in enumerate(events)}
    changes = []
    counts = Counter()
    masks = []
    size = WIDTH
    routed = 0
    for t in range(steps):
        live = {
            positions[i]: i
            for i, (_, start, finish) in enumerate(events)
            if start <= t < finish
        }
        ev.check(live and max(live) < size, "Invalid graph extent")
        if enabled and t >= end_of_input:
            desired = min(n for n in TIERS if n >= len(live))
            if desired < size:
                migrations = []
                for src in sorted(k for k in live if k >= desired):
                    dst = min(set(range(desired)).difference(live))
                    key = live.pop(src)
                    positions[key] = dst
                    live[dst] = key
                    migrations.append([key, src, dst])
                changes.append([t, size, desired, migrations])
                size = desired
        counts[size] += 1
        if size > 16:
            masks.append(f"{sum(1 << k for k in live):016x}")
            routed += len(live)
        else:
            routed += size
    ev.check(sum(stop - start for _, start, stop in events) <= routed, "Lost rows")
    return {
        "transitions": changes,
        "live_masks": masks,
        "by_width": {str(k): v for k, v in sorted(counts.items())},
        "positions": sum(k * n for k, n in counts.items()),
        "routed": routed,
    }


def audit_segment(segment, labels, name, reversed_order, enabled, *, ahead=0):
    indices = fifo.inputs(name, 4 if reversed_order else 0)
    limit = fifo.SPLITS[name][2]
    events, steps = fifo.plan(WIDTH, True, [labels[i]["length"] for i in indices])
    expected = schedule(events, steps, enabled)
    fifo.audit_segment(
        segment,
        labels,
        indices,
        limit,
        WIDTH,
        True,
        skip=True,
        replays=expected,
        ahead=ahead,
    )
    ev.check(
        ev.fingerprint(segment["transitions"])
        == ev.fingerprint(expected["transitions"]),
        "Different transfer or replay schedule",
    )
    return expected


def validate(data, base, target, answers, *, git):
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
    schedules = {}
    for step, run in enumerate(data["runs"]):
        compact = ORDER[step] == "B"
        ev.check(
            type(run["step"]) is int
            and run["step"] == step
            and run["method"] == ORDER[step]
            and type(run["width"]) is int
            and run["width"] == WIDTH
            and type(run["prefill_group"]) is int
            and run["prefill_group"] == PREFILL
            and run["tiers"] == (list(TIERS[:-1]) if compact else [])
            and run["refill"] is True
            and run["skip_idle"] is True
            and many.positive(run["setup_s"])
            and type(run["peak_bytes"]) is int
            and run["peak_bytes"] > data["storage"]["total"]
            and run["times"].keys() == fifo.SPLITS.keys()
            and ("full" in run) == ("checked_moves" in run) == (step < 2),
            "Different graph, timing or proof schedule",
        )
        proof = []
        for name in fifo.SPLITS:
            s = audit_segment(run["times"][name], labels, name, step >= 2, compact)
            schedules[step, name] = s
            if step < 2:
                proof.extend(many.natural_case(fifo.inputs(name, 0), labels))
                ev.check(
                    run["checked_moves"][name] == s["transitions"],
                    "Different moves during transfer checks",
                )
        if step < 2:
            ev.check(
                run["full"] == ev.fingerprint(proof), "Different full vocabulary scores"
            )

    totals = {}
    for method, pair in (("A", (0, 3)), ("B", (1, 2))):
        result = {"peak_bytes": max(data["runs"][j]["peak_bytes"] for j in pair)}
        for name in ("all", *fifo.SPLITS):
            names = tuple(fifo.SPLITS) if name == "all" else (name,)

            def collect(indices, names=names):
                segments = [data["runs"][j]["times"][k] for j in indices for k in names]
                checks = [schedules[j, k] for j in indices for k in names]
                metrics = fifo.stats(segments, labels, WIDTH)
                metrics["routed_positions"] = sum(s["routed"] for s in checks)
                metrics["moves"] = sum(
                    len(c[-1]) for s in checks for c in s["transitions"]
                )
                for width in TIERS:
                    metrics[f"steps_{width}"] = sum(
                        s["by_width"].get(str(width), 0) for s in checks
                    )
                return metrics

            result[name] = {
                "passes": [collect([j]) for j in pair],
                "total": collect(pair),
            }
        totals[method] = result

    return {
        "summary": totals,
        "timed_requests": len(labels) * len(ORDER),
        "proof_requests": len(labels) * 2,
        "raw_logits": sum(x["length"] for x in labels) * ev.V * 2,
        "unique_questions": len(labels),
    }
