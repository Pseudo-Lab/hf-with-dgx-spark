"""Recompute Qwen4 trellis-fit3 loading costs and matched outputs on CPU."""

import argparse
import json
from pathlib import Path

import evidence as ev
import expert_fit_check as prior
import plans
import retrieval_check
import search_check
import summarize

SOURCES = prior.SOURCES | {"trellis_fit_check.py", "trellis_fit_run.py"}
ORDER = "ABBA"
PROFILE = "trellis-fit3"
OUT = ev.OUT.parent / "trellis-fit"
MOMENTS = "446d1b3d515d53936eb728eae13d64199b3263332f59936d2b54e49dfa435b54"


def inputs(records, git):
    reference = ev.read(records / "reference.json")
    summarize.sources(reference, git)
    score = ev.read(records / "moment-costs.json")
    ev.check(ev.fingerprint(score) == MOMENTS, "Different calibration-free weights")
    summarize.moments(score, reference, git)
    options, budget = plans.layout(PROFILE, records)
    ev.check(
        options["ple_bits"] == 2
        and options["group"] == 128
        and options["trellis"]
        and not options.get("signed_scales")
        and not options.get("cyclic")
        and budget["model_bpw"] <= 3,
        "Different model budget",
    )
    return reference, options, budget


def expected(options, arm):
    if arm == "A":
        return {}
    ev.check(arm == "B", "Unknown treatment")
    parts = [x for layer in options["bits"] for x in layer]
    ev.check(
        len(parts) == 80 and parts.count(2) == 27 and parts.count(3) == 53,
        "Different panel widths",
    )
    # A cold process runs two unsigned projections of 26 experts for each width.
    counts = {}
    for b in (2, 3):
        n = (parts.count(b) * 32 + 2 * 4) * 2
        counts["survivor_exp" + str(b)] = n
        counts["panel_fit" + str(b)] = n
    # One signed W2 table smoke test, then 5 unsigned chunks per shard.
    n = 128 * ((prior.tables.BLOCK + prior.tables.CHUNK - 1) // prior.tables.CHUNK)
    counts.update(
        trellis2_pos=n + 1,
        trellis2_neg=1,
        trellis2_first=n + 2,
        survivor_ple2=2 * n + 4,
    )
    return counts


def verify(d, index, refs, git):
    ref, opts, budget = refs
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        type(index) is int
        and 0 <= index < len(ORDER)
        and d["profile"] == PROFILE
        and d["index"] == index
        and type(d["index"]) is int
        and d["order"] == ORDER
        and d["arm"] == ORDER[index]
        and d["moments"] == MOMENTS
        and d["reference"] == ev.fingerprint(ref)
        and d["options"] == opts
        and d["budget"] == budget
        and d["layers"] == 40
        and d["calls"] == expected(opts, d["arm"])
        and all(type(x) is int for x in d["calls"].values())
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1
        and d["reserved"]
        >= d["allocated"]
        >= d["tensors"]["bytes"]
        == budget["model_bytes"] + 280
        and type(d["tensors"]["n"]) is int
        and d["tensors"]["n"] > 0
        and all(
            type(d[k]) is int and d[k] > 0 for k in ("reserved", "allocated", "ns")
        ),
        "Wrong Qwen4 fit, layout or measurement",
    )
    ev.sha(d["tensors"]["sha256"])
    ev.check(set(d["traces"]) == set(ev.CASES), "Missing verification input")
    cache = sum(ev.trace(d["traces"][k], k) for k in ev.CASES)
    quality = ev.quality(d["quality"], ref["quality"])
    tokens = 128 * len(ev.CASES)
    extra = len(d["quality"]["kmmlu"]) + sum(
        len(r["output"]) for r in d["quality"]["checks"]
    )
    return {
        "tensors": d["tensors"],
        "trace_tokens": tokens,
        "trace_logits": tokens * ev.V,
        "trace_cache": cache,
        "other_tokens": extra,
        "other_logits": extra * ev.V,
        "quality": quality,
        "reference": ev.quality(ref["quality"], ref["quality"]),
    }


def matched(a, b):
    # JSON equality alone would accept negative zero for positive zero.
    for k in ("build", "tensors", "traces", "quality"):
        ev.check(ev.fingerprint(a[k]) == ev.fingerprint(b[k]), "Changed " + k)


def audit(records, folder, git):
    refs = inputs(records, git)
    rows = [ev.read(folder / f"{i}.json") for i in range(len(ORDER))]
    for i, row in enumerate(rows):
        result = verify(row, i, refs, git)
        matched(rows[0], row)
    return {**result, **prior.paired(rows, ORDER)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    summary = audit(args.records, args.folder, args.git)
    path = args.folder / "summary.json"
    data = json.dumps(summary, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if args.write:
        path.write_text(data)
    ev.check(path.read_bytes() == data.encode(), "Unexpected trellis-fit3 results")
    print(summary["combined"], summary["quality"]["kmmlu"]["correct"])
