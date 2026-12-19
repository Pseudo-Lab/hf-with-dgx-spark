"""Separate capture cost, first response and inter-token gaps on the same 128 inputs."""

import argparse
import json
from math import ceil
from pathlib import Path
from statistics import median

import evidence as ev
import gpuwerk32_check as wide
import packed_queue_check as queue
import retrieval_check
import search_check
import w3_routes_check as ab

OUT = wide.OUT.parent / "group-prefill"
SOURCES = wide.SOURCES | {
    "gpuwerk32_run.py",
    "group_prefill_run.py",
    "group_prefill_check.py",
    "w3_routes_check.py",
}
MODES = ["ordinary", "padded", "graph", "emit"]
ORDER = MODES + MODES[::-1]
LIMIT = 8
CALLS = [
    "prompt_plan",
    "packed_device_jobs",
    "job_transfer",
    "shared_prompt_head",
    "group_prefill_replay",
]


def shapes(meta):
    lengths = [v["length"] for v in meta]
    return [
        list(v)
        for v in dict.fromkeys(tuple(lengths[i : i + 8]) for i in range(0, 128, 8))
    ]


def positive(n):
    return type(n) is int and n > 0


def timing(wave, mode, *, emit_width=8):
    ev.sha(wave["tokens"])
    times = wave["events"]
    ev.check(
        positive(wave["elapsed"])
        and len(times) == 32
        and all(
            positive(a) and positive(b) and a < b <= wave["elapsed"] for a, b in times
        )
        and len({b for _, b in times}) == 1,
        "Wrong first two events",
    )
    first = [a for a, _ in times]
    size = emit_width if mode == "emit" else 32
    ev.check(
        sorted(first) == first
        and len(set(first)) == 32 // size
        and all(len(set(first[i : i + size])) == 1 for i in range(0, 32, size)),
        "Wrong announcement boundaries",
    )


def proof(d, mode, serial):
    hits = {
        "ordinary": [640, 0, 640, 16, 0],
        "padded": [640, 640, 16, 16, 0],
        "graph": [0, 0, 16, 0, 16],
        "emit": [0, 0, 16, 0, 16],
    }
    ev.check(
        d["mode"] == mode
        and len(d["waves"]) == 4
        and d["calls"] == dict(zip(CALLS, hits[mode], strict=True))
        and [r for w in d["waves"] for r in w["proof"]] == serial,
        "Changed schedule, answer, logits or state",
    )
    for w in d["waves"]:
        ev.check(len(w["proof"]) == 32, "Missing slot state")
        timing(w, mode)


def trial(d, mode, ref):
    ev.check(
        d["mode"] == mode
        and len(d["waves"]) == 4
        and [z["tokens"] for z in d["waves"]] == [z["tokens"] for z in ref["waves"]],
        "Different timing arm or token IDs",
    )
    for w in d["waves"]:
        ev.check(set(w) == {"tokens", "events", "elapsed"}, "Unexpected timing fields")
        timing(w, mode)


def quantiles(rows):
    return {
        "median": median(rows) / 1e6,
        "p95": sorted(rows)[ceil(len(rows) * 0.95) - 1] / 1e6,
    }


def stats(runs):
    times = [p for r in runs for w in r["waves"] for p in w["events"]]
    elapsed = [sum(z["elapsed"] for z in r["waves"]) / 1e9 for r in runs]
    return {
        "runs": elapsed,
        "seconds": sum(elapsed) / len(elapsed),
        "first_ms": quantiles([x for x, _ in times]),
        "second_ms": quantiles([y for _, y in times]),
        "gap_ms": quantiles([y - x for x, y in times]),
    }


def audit(d, refs, git):
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    wide.inputs(d["inputs"])
    plans = d["setup"]
    ev.check(
        d["group"] == 8
        and d["limit"] == LIMIT
        and d["source"] == refs[3]
        and d["settings"] == ab.local.settings(wide.PROFILE)
        and d["calls"] == wide.launches()
        and len(plans) == 4
        and [x["lengths"] for x in plans] == shapes(d["inputs"])
        and all(positive(x["ns"]) and positive(x["increase"]) for x in plans)
        and all(positive(d[k]) for k in ("peak_setup", "peak_timing"))
        and min(d["peak_setup"], d["peak_timing"]) > sum(x["increase"] for x in plans),
        "Different model, lengths or incomplete capture",
    )
    for x, p in zip(d["inputs"], d["serial"], strict=True):
        ev.check(p["tokens"] == LIMIT and p["eos"] is False, "Wrong stopping point")
        ev.sha(p["logits"])
        ev.sha(p["output"])
        ev.cache_size(p["cache"], x["length"] + LIMIT - 1)
    for p, mode in zip(d["proofs"], MODES, strict=True):
        proof(p, mode, d["serial"])
        trial(
            {
                "mode": mode,
                "waves": [
                    {k: v for k, v in z.items() if k != "proof"} for z in p["waves"]
                ],
            },
            mode,
            d["proofs"][0],
        )
    for r, mode in zip(d["runs"], ORDER, strict=True):
        trial(r, mode, d["proofs"][0])
    out = {mode: stats([r for r in d["runs"] if r["mode"] == mode]) for mode in MODES}
    prep = sum(x["ns"] for x in plans) / 1e9
    for k in ("graph", "emit"):
        saved = out["ordinary"]["seconds"] - out[k]["seconds"]
        out[k]["amortize_passes"] = ceil(prep / saved) if saved > 0 else None
    return {
        "setup_s": prep,
        "resident_increase": sum(x["increase"] for x in plans),
        "timings": out,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    wide.options(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    report = audit(
        ev.read(a.folder / "result.json"), queue.references(a, wide.PROFILE), a.git
    )
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == report, "Stale prefills")
    print("Checked 128 FIFO requests with four prefill modes")


if __name__ == "__main__":
    main()
