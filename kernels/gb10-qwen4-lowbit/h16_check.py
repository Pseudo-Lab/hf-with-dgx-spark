"""Recheck the compressed-weight H16 crossover with the standard library."""

import argparse
import csv
import io
from pathlib import Path
from statistics import median

import accelerated_summary as proposals
import budgets
import evidence as ev
import parity_inventory as inv
import parity_model_check as parity
import retrieval_check
import search_check
import trace_check

OUT = ev.OUT.parent / "h16-mma"
JOINT = "joint-h16"
MIXED = ev.OUT.parent / "h16-mixed-mma"
ORDER = "ABCDDCBA"
SOURCES = {
    "h16_run.py",
    "h16_check.py",
    "accelerated.py",
    "record.py",
    "accuracy.py",
    "quality.py",
    "benchmark_model.py",
    "answer_trace.py",
    "grading.py",
    "study.py",
    "experiment.py",
    "parity_model_check.py",
    "parity_inventory.py",
    "budgets.py",
    "plans.py",
    "evidence.py",
    "accelerated_summary.py",
    "trace_check.py",
    "retrieval_check.py",
    "search_check.py",
}
BUILDS = search_check.BUILDS
SHAPES = ((256, 1024, 2048), (256, 2048, 512)) * 40


def sources(control):
    if control.get("profile") == JOINT:
        return SOURCES | {
            "h16_partial_check.py",
            "h16_effects.py",
            "h16_allocation_check.py",
            "h16_shards_check.py",
            "cyclic_check.py",
            "summarize.py",
        }
    return SOURCES


def controls(folder, records, git, *, joint=False):
    if joint:
        import h16_partial_check as matched

        matched.experiment(folder, records, records.parent / "parity-model", git=git)
        return ev.read(folder / (JOINT + ".json")), ev.read(
            folder / (JOINT + "-answers.json")
        )
    models, *_ = parity.checked_profiles(folder, records, git)
    return models[inv.CODED], ev.read(folder / (inv.CODED + "-answers.json"))


FIT3 = "ring-fit3"


def widths(control):
    """Order matters. The router invokes up then down for each layer."""
    if not control or control.get("profile") != FIT3:
        return [3] * 80
    rows = control["options"]["bits"]
    ev.check(
        len(rows) == 40
        and rows.count([2, 2]) == 13
        and rows.count([2, 3]) == 1
        and rows.count([3, 3]) == 26
        and all(type(b) is int for row in rows for b in row),
        "Unexpected ring-fit3 bit allocation",
    )
    return [b for row in rows for b in row]


def cyclic_calls(control, rust):
    return [
        (f"w{bits}_" if rust else ("tc2_" if bits == 2 else "tc_"))
        + ("up" if i % 2 == 0 else "down")
        for i, bits in enumerate(widths(control))
    ]


def layout(control, packed):
    if control.get("profile") == FIT3:
        widths(control)
        storage = budgets.storage(
            control["options"]["bits"], 128, True, 2, "hybrid", trellis=True
        )
    elif control.get("profile") == inv.BASE:
        storage = budgets.storage([[3, 3]] * 40, 128, True, 3, "hybrid", trellis=True)
    else:
        storage = budgets.parity_storage(
            3, 0, 52 if control.get("profile") == JOINT else 120
        )
    ev.check(control["storage"] == storage, "Wrong cyclic weight budget")
    return {
        "model": control["model_bytes"],
        "experts": storage["expert_codes_bytes"] + storage["expert_metadata_bytes"],
        "fragments": 80 if packed else 0,
    }


def dispatch(control):
    if control is None or control.get("profile") != JOINT:
        return ["ph_up", "ph_down"] * 40
    mask = control["options"]["h16_mask"]
    ev.check(
        len(mask) == 40
        and all(type(v) is int and 0 <= v < 4 for v in mask)
        and sum(mask) == 52,
        "Changed joint mask",
    )
    return [
        ("ph_" if value & flag else "tc_") + part
        for value in mask
        for part, flag in (("up", 2), ("down", 1))
    ]


def conversion(row, first, control=None):
    key = row["method"]
    if key == "B" and first:
        ev.check(
            len(row["before"]) == 80 and row["before"] == row["after"],
            "Changed permuted expert",
        )
        for digest in row["before"]:
            ev.sha(digest)
    else:
        ev.check(
            "before" not in row and "after" not in row, "Unexpected permutation trace"
        )
    calls = row["calls"]
    if control is not None and control.get("profile") == JOINT:
        # One decode graph. Adaptive MTP7 adds widths two through eight.
        ev.check(
            len(calls) == {"A": 0, "B": 80, "C": 80, "D": 640}[key],
            "Incorrect mixed expert capture count",
        )
    ev.check(
        calls == []
        if key in ("A", "T")
        else len(calls) >= 80
        and len(calls) % 80 == 0
        and calls == dispatch(control) * (len(calls) // 80),
        "Incomplete expert capture",
    )
    ev.check(
        type(row["draft_bytes"]) is int
        and (row["draft_bytes"] > 0 if key in ("D", "T") else row["draft_bytes"] == 0),
        "Wrong draft storage",
    )
    for name in (
        "load_s",
        "prepare_s",
        "capture_s",
        *(("draft_s",) if key in ("D", "T") else ()),
    ):
        ev.check(ev.finite(row[name]) and row[name] > 0, "Invalid preparation time")


def timings(row, reference, states, *, drafts=("D",)):
    trials = row["timing"]
    ev.timing(trials)
    for name, case in trials["cases"].items():
        for sample in case["samples"]:
            count = sample["output_tokens"]
            trace = reference["traces"][name]
            ev.check(
                sample["output"] == ev.fingerprint(trace["output"][:count]),
                "Wrong timed IDs",
            )
            state = sample["state"]
            ev.cache_size(state, case["prompt_tokens"] + count - 1)
            ev.check(
                state == states.setdefault((name, count), state)
                and (count != 128 or state == trace["cache"]),
                "Wrong timed cache",
            )
            if row["method"] in drafts:
                proposals.proposals([sample], 7, mtp_auto=True)
            else:
                ev.check(
                    not (
                        {"checked", "drafted", "matched", "single_steps"}
                        & sample.keys()
                    ),
                    "Unexpected proposal",
                )


def summary(runs):
    output = []
    for name in ev.CASES:
        for count in (32, 128):
            prev = base = None
            for method in "ABCD":
                halves = []
                for r in runs:
                    if r["method"] != method:
                        continue
                    halves.append(
                        [
                            s
                            for s in r["timing"]["cases"][name]["samples"]
                            if s["output_tokens"] == count
                        ]
                    )
                a, b = halves
                all_samples = a + b
                speed = [s["decode_tok_s"] for s in all_samples]
                rate = median(speed)
                base = rate if base is None else base
                duration = sum(s["total_ms"] for s in all_samples) / 1000
                output.append(
                    {
                        "prompt": name,
                        "output_tokens": count,
                        "method": method,
                        "samples": len(all_samples),
                        "decode_median": rate,
                        "decode_min": min(speed),
                        "decode_max": max(speed),
                        "first_order_median": median(speed[: len(a)]),
                        "reverse_order_median": median(speed[len(a) :]),
                        "ttft_ms": median(s["ttft_ms"] for s in all_samples),
                        "wall_tok_s": count * len(all_samples) / duration,
                        "versus_a": rate / base,
                        "versus_previous": rate / prev if prev is not None else 1.0,
                        "max_allocated_bytes": max(
                            r["timing"]["peak"] for r in runs if r["method"] == method
                        ),
                    }
                )
                prev = rate
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=output[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)
    return buf.getvalue()


def evaluate(data, control, natural, *, git):
    retrieval_check.provenance(data, control, sources(control), git, builds=BUILDS)
    ev.check(
        len({b["kernel"]["commit"] for b in data["build"].values()}) == 1,
        "Mixed builds",
    )
    ev.check(
        data["control"] == control["verified"]
        and data["cache"] == control["cache"]["sha256"],
        "Wrong H16 conversion",
    )
    ev.sha(data["cache"])
    ev.check(len(data["runs"]) == len(ORDER), "Wrong run count")
    partial(data["runs"], control, natural)
    return summary(data["runs"])


def partial(runs, control, natural):
    states = {}
    answers = []
    for i, (key, row) in enumerate(zip(ORDER[: len(runs)], runs, strict=True)):
        ev.check(row["index"] == i and row["method"] == key, "Wrong crossover order")
        first = i == ORDER.index(key)
        conversion(row, first, control)
        ev.check(row["storage"] == layout(control, key != "A"), "Changed storage")
        ev.check(
            row["traces_sha256"] == ev.fingerprint(control["traces"]), "Wrong H16 trace"
        )
        timings(row, control, states)
        if first:
            ev.check(
                row["quality_sha256"] == ev.fingerprint(control["quality"]),
                "Changed H16 quality trace",
            )
            trace_check.answers(
                row["answers"], control["quality"]["kmmlu"], natural["answers"]
            )
            answers.append(row["answers"])
        else:
            ev.check(
                not ({"answers", "quality_sha256"} & row.keys()),
                "Unexpected quality trace",
            )
    ev.check(
        all(v == answers[0] for v in answers[1:]), "Different natural-generation logits"
    )
    ev.check(
        len({r["draft_bytes"] for r in runs if r["method"] == "D"}) <= 1,
        "Different draft models",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--control", type=Path)
    p.add_argument("--joint", action="store_true")
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    a.folder = a.folder or (MIXED if a.joint else OUT)
    folder = a.control or (a.records.parent / "h16-partial" if a.joint else parity.OUT)
    control, natural = controls(folder, a.records, a.git, joint=a.joint)
    text = evaluate(ev.read(a.folder / "crossover.json"), control, natural, git=a.git)
    file = a.folder / "summary.csv"
    if a.write:
        file.write_text(text)
    ev.check(file.read_bytes() == text.encode(), "Changed H16 crossover summary")
    print("Verified eight runs and 96 timed generations against one H16 checkpoint")


if __name__ == "__main__":
    main()
