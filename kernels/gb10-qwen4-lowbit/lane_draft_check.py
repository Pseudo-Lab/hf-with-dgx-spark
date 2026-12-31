"""Compare the same signed-table Qwen4 target with and without a compact draft."""

import argparse
import json
from collections import Counter
from pathlib import Path

import answer_time
import compact_mtp_check as compact
import context_check as context
import dash_check
import evidence as ev
import holdout
import lane_prompt_check as sched
import lane_quality_check as qa
import response_check

SOURCES = (
    qa.SOURCES
    | sched.SOURCES
    | {
        "compact_mtp_run.py",
        "compact_mtp_check.py",
        "context_check.py",
        "dash_check.py",
        "response_check.py",
        "rust_check.py",
        "lane_draft_run.py",
        "lane_draft_check.py",
        "accuracy.py",
    }
)
BITS = 3
OUT = qa.OUT.parent / "lane-draft"
ORDER = ("greedy", "compact", "compact", "greedy")
INDICES = qa.INDICES
PANELS = OUT.parent / "lane-verifier"


def schedule(panel):
    if panel is None:
        return ORDER
    ev.check(type(panel) is int and panel in (2, 3), "Use compact scalar widths")
    return ("compact", "panel", "panel", "compact")


def vector_calls(mode, bits):
    # One target graph for each adaptive width 2..8 and width 16.
    # Single-token steps continue to use the independent projection.
    ev.check(mode in ("panel", "compact") and bits in (2, 3), "Unexpected panel mode")
    if mode == "compact":
        return {}
    return {
        "gather_vectors": 320,
        f"lane{bits}5_vector_up": 320,
        f"lane{bits}5_vector_down": 320,
    }


def panel_proof(p, bits, baseline):
    ev.check(
        p["capture"] == vector_calls(p["mode"], bits)
        and all(type(v) is int for v in p["capture"].values())
        and [e["events"] for e in p["timed"]] == baseline,
        "Changed verifier graphs or acceptance history",
    )


def baseline(inputs, git, refs=None, *, bits=BITS):
    linked = qa.references(inputs, git, bits, refs)
    ref = ev.read(inputs / "lane-quality" / f"panel{bits}.json")
    summary = qa.audit(ref, linked, git, bits)
    return linked[0], linked[1], ref, summary


def config(active, *, bits=BITS):
    return {
        "target": f"packed{bits}",
        "grouped": True,
        "depth": 7 if active else 0,
        "series": active,
        "bits": [8, 4] if active else None,
        "flags": context.policy(context.PACKED) if active else {},
        "settings": {
            "rust_delta": True,
            "rust_gate_kv": True,
            "rust_int8": active,
            "rust_ple": active,
        },
    }


def events(encoded, n, limit, active):
    ev.check(
        type(encoded) is str
        and len(encoded) % 4 == 0
        and len(encoded) <= 4 * (n - 1)
        and all(v in "0123456789abcdef" for v in encoded),
        "Bad event encoding",
    )
    events = [
        [int(v, 16) for v in encoded[j : j + 4]] for j in range(0, len(encoded), 4)
    ]
    return dash_check.events(events, n, limit, "series" if active else "reference")


def check_timing(timed, first, active):
    labels = [x["result"] for x in first]
    response_check.match(timed, labels)
    totals = Counter()
    for row, expected in zip(timed, first, strict=True):
        label = expected["result"]
        ev.check(
            row["cache"] == ev.fingerprint(expected["cache"]), "Changed timed cache"
        )
        totals.update(
            events(
                row["events"], label["length"], holdout.LIMITS[label["task"]], active
            )
        )
    return dict(totals)


def trials(passes, anchor, panel, *, verifier=None):
    order = schedule(verifier)
    bits = verifier or BITS
    ev.check([p["mode"] for p in passes] == list(order), "Expected ABBA")
    baseline = [r["events"] for r in passes[0]["timed"]]
    first = panel["passes"][0]["answers"]
    labels = [x["result"] for x in first]
    rows = {}
    out = {}
    for i, p in enumerate(passes):
        mode = p["mode"]
        active = mode != "greedy"
        if verifier is not None:
            panel_proof(p, bits, baseline)
        ev.check(
            p["config"] == config(active, bits=bits)
            and p["layout"] == (compact.layout(compact.LARGE) if active else None)
            and p["bytes"] == qa.lane.size(f"packed{bits}")
            and p["traces"] == ev.fingerprint(anchor["passes"][1]["traces"])
            and p["full"] == (ev.fingerprint(first) if i < 2 else None),
            "Wrong graphs, draft, traces or answers",
        )
        timed = p["timed"]
        totals = check_timing(timed, first, active)
        if mode not in out:
            out[mode] = {"path": totals, "runs": []}
            rows[mode] = []
        else:
            ev.check(
                [r["events"] for r in timed] == [r["events"] for r in rows[mode][0]],
                "Changed acceptance sequence",
            )
        rows[mode].append(timed)
        out[mode]["runs"].append(compact.rust.rates(timed, labels)["all"])
    analysis = {}
    for mode, (a, b) in rows.items():
        out[mode]["pooled"] = compact.rust.rates(a + b, labels * 2)
        averages = [
            (x["total_ns"] + y["total_ns"]) / 2e6 for x, y in zip(a, b, strict=True)
        ]
        analysis["reference" if mode == order[0] else mode] = (labels, averages)
    out["gain"] = answer_time.gains(analysis)[1]
    return out


def audit(d, refs, git, *, verifier=None):
    bits = verifier or BITS
    control, anchor, panel, summary = refs
    conversion = qa.lane.checks(d, control, git, bits, SOURCES, compact_only=True)
    sched.payload(d, anchor, bits)
    ev.check(
        d["anchor"] == anchor["verified"] and d["panel_sha"] == panel["verified"],
        "Unknown comparison panel",
    )
    result = trials(d["passes"], anchor, panel, verifier=verifier)
    return result | {
        "conversion": conversion,
        "peak": d["peak"],
        **{k: summary[k] for k in ("tokens", "fp32_logits", "cache_values")},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path)
    p.add_argument(
        "--panel",
        choices=(2, 3),
        type=int,
        help="Compare a compact draft with and without shared verifier panels",
    )
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    bits = a.panel or BITS
    folder = a.folder or (PANELS if a.panel else OUT)
    result = audit(
        ev.read(folder / f"panel{bits}.json"),
        baseline(a.inputs, a.git, bits=bits),
        a.git,
        verifier=a.panel,
    )
    dst = folder / f"summary{bits}.json"
    if a.write:
        dst.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(result == ev.read(dst), "Stale table timing")
    print(f"Signed {bits}.5", result["gain"])


if __name__ == "__main__":
    main()
