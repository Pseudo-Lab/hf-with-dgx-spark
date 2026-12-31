"""Check an ABBA BAAB matched comparison of Rust W1A8 and Triton W2 proposals."""

import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median

import accelerated_summary as history
import community_summary as community
import evidence as ev
import greedy_check
import retrieval_check
import summarize

ORDER = "ABBABAAB"
BUILDS = (*retrieval_check.BUILDS, summarize.ATTN, summarize.RMS)
SOURCES = (greedy_check.SOURCES - {"greedy_run.py"}) | {
    "search_run.py",
    "search_check.py",
    "retrieval_check.py",
    "head_check.py",
}
DEST = ev.OUT.parent / "search"


def controls(records, stock, *, git):
    original = ev.read(records / "reference.json")
    control = ev.read(records / (greedy_check.PROFILE + ".json"))
    public = ev.read(stock)
    ev.validate(original, original)
    ev.validate(control, original)
    history.original_public(public, original, git)
    return original, control, public


def aggregate(samples):
    total = sum(r["output_tokens"] for r in samples)
    count = total - len(samples)
    duration = sum((r["output_tokens"] - 1) / r["decode_tok_s"] for r in samples)
    wall = sum(r["total_ms"] for r in samples) / 1000
    return {
        "output_tokens": total,
        "decode_tokens": count,
        "decode_s": duration,
        "total_s": wall,
        "decode_tok_s": count / duration,
        "e2e_tok_s": total / wall,
    }


def difference(a, b):
    xs = a["public"]["samples"]
    ys = b["public"]["samples"]
    l, r = aggregate(xs), aggregate(ys)
    history.compare_public(b["public"], a["public"], True)
    for x, y in zip(xs, ys, strict=True):
        ev.check(
            x["ids_sha256"] == y["ids_sha256"] and x["tag"] == y["tag"],
            "Unpaired public input",
        )
    return {
        "a_run": a["run"],
        "b_run": b["run"],
        "decode_ratio": r["decode_tok_s"] / l["decode_tok_s"],
        "e2e_ratio": r["e2e_tok_s"] / l["e2e_tok_s"],
        "wins_decode": sum(
            x["decode_tok_s"] < y["decode_tok_s"] for x, y in zip(xs, ys, strict=True)
        ),
        "wins_e2e": sum(
            x["total_ms"] > y["total_ms"] for x, y in zip(xs, ys, strict=True)
        ),
        "different_coverage": sum(
            any(x[k] != y[k] for k in ("matched", "single_steps", "checked", "drafted"))
            for x, y in zip(xs, ys, strict=True)
        ),
    }


def validate(data, reference, control, stock, *, git):
    retrieval_check.provenance(data, reference, SOURCES, git, builds=BUILDS)
    ev.check(
        data["profile"] == greedy_check.PROFILE
        and data["control"] == stock["verified"]
        and data["weights"] == ev.fingerprint(control["weights"])
        and data["model_bytes"] == control["model_bytes"] <= data["load_peak"],
        "Changed target",
    )
    runs = data["runs"]
    ev.check(len(runs) == len(ORDER), "Incomplete paired experiment")
    groups = {"A": [], "B": []}
    rows = []
    for i, (key, run) in enumerate(zip(ORDER, runs, strict=True)):
        ev.check(run["run"] == i and run["search"] == key, "Unexpected order")
        ev.check(
            run["index_bytes"] == greedy_check.INDEX_BYTES
            and run["prefill_bytes"] == 0
            and run["draft_bytes"]
            == 1717249536 + (71516160 if key == "B" else 131112960)
            and run["traces_sha256"] == ev.fingerprint(control["traces"]),
            "Not a matched adaptive search",
        )
        for f in ("draft_s", "capture_s"):
            ev.check(ev.finite(run[f]) and run[f] > 0, "Invalid startup time")
        for f in ("before", "after"):
            ev.check(
                set(run[f]) == {"temperature_c", "sm_mhz", "mem_mhz", "power_w"},
                "Missing telemetry",
            )
        public = run["public"]
        community.public(public)
        history.compare_public(public, stock["public"], True)
        series = public["samples"]
        groups[key].extend(series)
        costs = history.proposals(series, 5, mtp_auto=True)
        rows.append({"run": i, "search": key, **aggregate(series), **costs})
    contrasts = []
    for i in range(0, len(runs), 2):
        a, b = sorted(runs[i : i + 2], key=lambda row: row["search"])
        contrasts.append(difference(a, b))
    joined = {k: aggregate(v) for k, v in groups.items()}
    return {
        "runs": rows,
        "comparisons": contrasts,
        "aggregate": joined,
        "decode_ratio": joined["B"]["decode_tok_s"] / joined["A"]["decode_tok_s"],
        "e2e_ratio": joined["B"]["e2e_tok_s"] / joined["A"]["e2e_tok_s"],
        "wins_sets": sum(p["decode_ratio"] > 1 for p in contrasts),
        "wins_requests": sum(p["wins_decode"] for p in contrasts),
        "median_pair": median(p["decode_ratio"] for p in contrasts),
    }


def table(rows):
    buf = io.StringIO()
    keys = [
        "run",
        "search",
        "output_tokens",
        "decode_tokens",
        "decode_s",
        "total_s",
        "decode_tok_s",
        "e2e_tok_s",
        "blocks",
        "accepted",
        "proposals",
        "verified_proposals",
    ]
    w = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=DEST)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument(
        "--public-control", type=Path, default=ev.OUT.parent / "public-reference.json"
    )
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = validate(
        ev.read(a.folder / "alternating.json"),
        *controls(a.records, a.public_control, git=a.git),
        git=a.git,
    )
    files = {
        "summary.json": json.dumps(result, indent=2, allow_nan=False) + "\n",
        "summary.csv": table(result["runs"]),
    }
    for name, data in files.items():
        file = a.folder / name
        if a.write:
            file.write_text(data)
        ev.check(file.read_text() == data, "Stale paired results")
    print(files["summary.csv"], end="")
