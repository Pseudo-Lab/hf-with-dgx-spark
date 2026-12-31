"""Replay the Channel4 slot schedule and audit prefill windows without a GPU."""

import argparse
import json
from pathlib import Path

import evidence as ev
import packed_queue_check as base
from refill_check import percentile

PROFILE = "channel4"
EXTRA = {"queue_ahead_run.py", "queue_ahead_check.py"}
WINDOWS = (0, 8, 256)
ORDER = WINDOWS + WINDOWS[::-1]
OUT = ev.OUT.parent / "queue-ahead"


def check_events(items, window, elapsed):
    second_by_step = {}
    for i, t in enumerate(items):
        first = t["first_ns"]
        assigned = t["admit_ns"] if window else first
        finished = t["last_ns"]
        ev.check(
            0 <= first <= assigned <= elapsed
            and ("admit_ns" in t) == bool(window)
            and ("prepared_step" in t) == bool(window),
            "Wrong decode slot time",
        )
        ev.check(
            (t["tokens"] > 1) == ("second_ns" in t),
            "Missing or unexpected second token",
        )
        if window:
            a = i - i % window
            ev.check(
                t["prepared_step"] == items[a]["first_step"]
                and items[min(a + window, len(items)) - 1]["first_ns"]
                <= items[a]["admit_ns"],
                "Window was not ready",
            )
            if i == a and i:
                ev.check(
                    items[i - 1]["admit_ns"] <= t["start_ns"], "Extra pending states"
                )
        if t["tokens"] > 1:
            second = t["second_ns"]
            ev.check(
                type(second) is int
                and assigned <= second <= finished
                and ((t["tokens"] == 2) == (second == finished))
                and second_by_step.setdefault(t["first_step"], second) == second,
                "Invalid second token replay",
            )


def timing(parts):
    data = [x for p in parts for x in p["items"]]
    out = {}

    def dist(key, ns):
        ev.check(
            len(ns) > 0 and all(type(v) is int and v >= 0 for v in ns), "Bad duration"
        )
        for p in (50, 95):
            out[f"{key}_p{p}_ms"] = percentile(ns, p / 100) / 1e6

    dist("first", [x["first_ns"] for x in data])
    dist("last", [x["last_ns"] for x in data])
    with_two = [x for x in data if x["tokens"] > 1]
    out["with_second"] = len(with_two)
    dist("second", [x["second_ns"] for x in with_two])
    dist("gap", [x["second_ns"] - x["first_ns"] for x in with_two])
    out["first_by_5s"] = sum(x["first_ns"] <= 5_000_000_000 for x in data)
    out["first_by_30s"] = sum(x["first_ns"] <= 30_000_000_000 for x in data)
    return out


def segment(tag, run, labels, window, reverse):
    adapted = base.segment(run, labels, tag, reverse, ahead=window)
    ev.check(
        run["delivered"] == len(run["items"]) and type(run["delivered"]) is int,
        "Wrong delivery count",
    )
    check_events(run["items"], window, run["total_ns"])
    return adapted


def audit(d, refs, git):
    labels = base.header(d, refs, PROFILE, git, extra=EXTRA)
    ev.check(
        len(d["proofs"]) == len(WINDOWS) and len(d["runs"]) == len(ORDER),
        "Missing pass",
    )
    out = {}
    for win, proof in zip(WINDOWS, d["proofs"], strict=True):
        ev.check(
            proof["full"] == d["full"]
            and proof["window"] == win
            and type(proof["window"]) is int
            and proof["moves"].keys() == base.fifo.SPLITS.keys()
            and type(proof["peak"]) is int
            and d["prefill_bytes"] <= proof["peak"] <= d["peak"],
            "Changed proof or allocation",
        )
        out[str(win)] = {
            "proof_peak_bytes": proof["peak"],
            "full_logits": ev.V * sum(t["length"] for t in labels),
            "runs": [],
        }
    pooled = {k: [] for k in out}
    for i, (win, run) in enumerate(zip(ORDER, d["runs"], strict=True)):
        reverse = i >= len(WINDOWS)
        ev.check(
            run["reverse"] is reverse
            and type(run["window"]) is int
            and run["window"] == win
            and run["tasks"].keys() == base.fifo.SPLITS.keys()
            and type(run["peak"]) is int
            and d["prefill_bytes"] <= run["peak"] <= d["peak"],
            "Invalid order",
        )
        parts = []
        for name, task in run["tasks"].items():
            parts.append(segment(name, task, labels, win, reverse))
            if not reverse:
                ev.check(
                    task["transitions"] == d["proofs"][i]["moves"][name],
                    "Unchecked move",
                )
        result = base.fifo.stats(parts, labels, base.WIDTH)
        result.update(peak_bytes=run["peak"], **timing(parts))
        out[str(win)]["runs"].append(result)
        pooled[str(win)].extend(parts)
    for key, method in out.items():
        a, b = method["runs"]
        dt = (a["wall_seconds"] + b["wall_seconds"]) / 2
        method.update(
            wall_s=dt,
            tokens_per_second=a["tokens"] / dt,
            correct_per_minute=a["correct"] * 60 / dt,
            max_timed_bytes=max(a["peak_bytes"], b["peak_bytes"]),
            **timing(pooled[key]),
        )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    base.args(cli)
    cli.add_argument("folder", nargs="?", type=Path, default=OUT)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    a = cli.parse_args()
    rows = audit(
        ev.read(a.folder / (PROFILE + ".json")), base.references(a, PROFILE), a.git
    )
    dest = a.folder / "summary.json"
    if a.write:
        dest.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(dest) == rows, "Stale queue window summary")
    for k, row in rows.items():
        print(
            k,
            *[
                round(row[key], 3)
                for key in (
                    "tokens_per_second",
                    "correct_per_minute",
                    "first_p95_ms",
                    "gap_p95_ms",
                    "last_p95_ms",
                )
            ],
        )
