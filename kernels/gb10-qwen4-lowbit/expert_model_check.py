"""Compare two fixed Qwen4 expert maps against their own fully reconstructed inputs."""

import argparse
import json
from pathlib import Path

import blend_check as blend
import budgets
import evidence as ev
import expert_widths as widths
import holdout
import int8_panel_check as panels
import packed_queue_check as queue
import retrieval_check
import search_check

MODES = ("oracle", "selected")
PROFILES = tuple(widths.LIMITS)
OUT = widths.OUT
SOURCES = queue.sources("channel4") | {
    "expert_widths.py",
    "expert_model_check.py",
    "expert_model_run.py",
    "footprint.py",
    "wiki_trace.py",
    "h16_run.py",
    "final_eval.py",
    "grading.py",
    "accuracy.py",
}
INPUTS = ("ring-mid", "microscale")


def references(inputs, git):
    refs = blend.references(inputs, git)
    folder = inputs / "channel4"
    w = ev.read(folder / "weights.json")
    blend.weights(w, refs, git=git)
    policy = widths.plans(w)
    t, c, q = [
        ev.read(folder / "channel4" / (name + ".json"))
        for name in ("target", "classic", "answers")
    ]
    blend.target(t, refs, w, "channel4", git=git)
    blend.classic(c, refs, w, t, "channel4", git=git)
    blend.answers(q, refs, w, t, c, "channel4", git=git)
    return {
        "ref": refs["ref"],
        "base": refs["original"],
        "weights": w,
        "hashes": [refs["w3"]["cache"], refs["p4"]["cache"]],
        "plans": policy,
        "channel4": q,
        "channel_wiki": c["wiki"],
    }


def expected(layout, mode):
    """All 80 projections of the wide captured graph, in decoder order."""
    ev.check(mode in MODES, "Unexpected reference")
    names = panels.graph_calls(queue.WIDTH, "shared", queue.micro.PROFILE, mixer=True)
    counts = iter(layout["stats"]["p4_counts"])
    for j, op in enumerate(names):
        if op in ("p4_tiles_up", "p4_tiles_down"):
            n = next(counts)
            prefix = (
                "capture_tiled"
                if mode == "oracle"
                else (("w3" if n == 0 else "p4" if n == 256 else "mixed") + "_tiles")
            )
            names[j] = prefix + "_" + op.rsplit("_", 1)[1]
    ev.check(next(counts, None) is None, "Incomplete 40-layer coverage")
    return names


def proof(a, b):
    # The sources and implementation intentionally differ. Demand identical
    # values at the point consumed, scores, IDs and complete final states.
    for field in ("hashes", "mask", "restored", "traces", "results", "cache", "moves"):
        ev.check(
            ev.fingerprint(a[field]) == ev.fingerprint(b[field]), "Different " + field
        )
    return {
        "expert_words": budgets.EXPERTS,
        "raw_fp32": ev.V * sum(x["length"] for x in a["results"]),
        "tokens": sum(x["length"] for x in a["results"]),
        "cache_elements": sum(ev.cache_size(c["state"], c["n"]) for c in a["cache"]),
        "traces": ev.fingerprint(a["traces"]),
        "responses": ev.fingerprint(a["results"]),
        "cache": ev.fingerprint(a["cache"]),
    }


def native(record, refs, profile, git):
    header(record, refs, profile, "native", git)
    ev.check(
        record["expert_bytes"] == 2 * budgets.EXPERTS and len(record["restored"]) == 80,
        "Incomplete BF16 reconstruction",
    )
    source = refs["weights"]["rows"]
    ev.check(
        record["source_rows"] == [r["decoded"] for r in source],
        "Different source operands",
    )
    for h in record["restored"]:
        ev.sha(h)
    ev.check(record["traces"].keys() == ev.CASES.keys(), "Missing native traces")
    for k, t in record["traces"].items():
        ev.trace(t, k)
    wiki(record)


def header(d, refs, profile, mode, git):
    layout = refs["plans"]["plans"][profile]
    retrieval_check.provenance(d, refs["ref"], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and d["protocol"] == refs["base"]["protocol"]
        and d["weights"] == widths.SOURCE
        and d["profile"] == profile
        and d["mode"] == mode
        and d["hashes"] == refs["hashes"]
        and d["mask"] == layout["stats"]["mask_sha256"]
        and d["control"] == refs["base"]["verified"]
        and type(d["peak"]) is int
        and d["peak"] >= d["expert_bytes"] > 0
        and type(d["load_ns"]) is int
        and d["load_ns"] > 0,
        "Changed provenance",
    )
    return layout


def audit(d, refs, profile, mode, control, git):
    layout = header(d, refs, profile, mode, git)
    ev.check(
        d["native"] == control["verified"]
        and d["restored"] == control["restored"]
        and d["restored"] == d["before"]
        and ev.fingerprint(d["traces"]) == ev.fingerprint(control["traces"])
        and d["calls"] == expected(layout, mode)
        and d["width"] == queue.WIDTH
        and d["tiers"] == list(queue.drain.TIERS[:-1])
        and d["group"] == queue.GROUP
        and d["capacity"] == 2048
        and d["panels"] == queue.PANELS
        and d["inputs"] == holdout.INPUT_SHA
        and d["prefill_bytes"] == queue.micro.greedy_check.RESIDENT
        and d["delta_bytes"] == 7864320
        and d["gate_kv_bytes"] == 0
        and type(d["setup_ns"]) is int
        and d["setup_ns"] > 0
        and d["peak"] >= d["target_bytes"]
        and d["target_bytes"] == widths.FIXED + d["expert_bytes"]
        and len(d["matrices"]) == 80
        and sum(d["matrices"]) == d["expert_bytes"],
        "Changed full-Qwen4 configuration",
    )
    if mode == "selected":
        stats = layout["stats"]
        ev.check(
            d["matrices"] == stats["matrix_bytes"]
            and d["tables"] == stats["tables"]
            and d["target_bytes"] + d["tables"]
            == stats["resident_bytes"]
            <= layout["limit"],
            "Changed live payload",
        )
    else:
        ev.check(
            d["tables"] == 0
            and d["assembled"] == control["restored"]
            and d["expert_bytes"] >= budgets.EXPERTS * 23 // 16
            and all(type(v) is int and v > 0 for v in d["matrices"]),
            "Invalid exponent representation",
        )
    holdout.validate(d, refs["base"])
    ev.check(
        len(d["cache"]) == 450 and d["moves"].keys() == queue.fifo.SPLITS.keys(),
        "Missing private states",
    )
    for x, y, c in zip(d["results"], refs["base"]["results"], d["cache"], strict=True):
        ev.check(
            set(x) == set(y)
            and (x["logits_sha256"] != y["logits_sha256"] or x == y)
            and type(c["n"]) is int
            and type(c["prompt"]) is int
            and 0 < c["prompt"] <= c["n"] <= 2048
            and c["n"] == c["prompt"] + x["length"] - 1,
            "Invalid final state",
        )
        ev.cache_size(c["state"], c["n"])
        if x["task"] == "kmmlu":
            ev.check(
                len(x["option_logits"]) == 4
                and all(ev.finite(v) for v in x["option_logits"])
                and x["letter"] in ("A", "B", "C", "D", "other")
                and not (x["correct"] and x["letter"] == "other"),
                "Wrong KMMLU answer",
            )
            flags = ("first", "choice")
        else:
            flags = ("last_number", "tagged")
        ev.check(all(type(x[k]) is bool for k in flags), "Invalid grade")
    runs = []
    for trial, reverse in zip(d["runs"], (False, True), strict=True):
        ev.check(trial.keys() == queue.fifo.SPLITS.keys(), "Incomplete timing")
        parts = []
        for tag, v in trial.items():
            parts.append(queue.segment(v, d["results"], tag, reverse))
            ev.check(
                reverse or d["moves"][tag] == v["transitions"], "Different queue moves"
            )
        runs.append(queue.fifo.stats(parts, d["results"], queue.WIDTH))
    seconds = sum(run["wall_seconds"] for run in runs) / len(runs)
    return {
        "runs": runs,
        "mean_s": seconds,
        "tokens_s": runs[0]["tokens"] / seconds,
        "correct_per_minute": runs[0]["correct"] * 60 / seconds,
        "weights": d["target_bytes"] + d["tables"],
        "peak": d["peak"],
    }


def wiki(d):
    rates = ev.distribution(d["wiki"], exact=False)
    count = 0
    for index, (x, row) in enumerate(
        zip(d["full_wiki"], d["wiki"]["blocks"], strict=True)
    ):
        ev.check(
            x["block"] == index and x["tokens"] == row["targets"] + 1,
            "Different WikiText block",
        )
        ev.sha(x["input_sha256"])
        ev.sha(x["bf16_sha256"])
        count += x["tokens"]
    ev.check(count == 297193, "Missing WikiText logits")
    return {
        **rates,
        "bf16_logits": count * ev.V,
        "proof": ev.fingerprint(d["full_wiki"]),
    }


def summary(folder, refs, profile, git):
    place = folder / profile
    c, a, b = [ev.read(place / (key + ".json")) for key in ("native", *MODES)]
    native(c, refs, profile, git)
    times = {
        mode: audit(d, refs, profile, mode, c, git)
        for mode, d in zip(MODES, (a, b), strict=True)
    }
    for field in ("wiki", "full_wiki"):
        ev.check(
            ev.fingerprint(c[field]) == ev.fingerprint(b[field]),
            "Different WikiText " + field,
        )
    rates = wiki(c)
    return {
        "sources": {d["mode"]: d["verified"] for d in (c, a, b)},
        "proof": proof(a, b),
        "wiki": rates,
        "timing": times,
        "speedup": times["oracle"]["mean_s"] / times["selected"]["mean_s"],
        "answers": {
            name: queue.micro.outcomes(refs[name], b) for name in ("base", "channel4")
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    refs = references(args.inputs, args.git)
    summaries = {k: summary(args.folder, refs, k, args.git) for k in PROFILES}
    left, right = (ev.read(args.folder / k / "selected.json") for k in PROFILES)
    data = {
        "profiles": summaries,
        "expert4_to_expert35": queue.micro.outcomes(left, right),
        "base_wiki": ev.distribution(refs["ref"]["wiki"], exact=True),
        "channel4_wiki": ev.distribution(refs["channel_wiki"], exact=False),
    }
    path = args.folder / "summary.json"
    raw = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.write:
        path.write_text(raw)
    ev.check(path.read_bytes() == raw.encode(), "Different summary")
    for k, v in summaries.items():
        print(
            k,
            v["speedup"],
            v["timing"]["selected"]["tokens_s"],
            v["answers"]["base"]["all"],
            v["wiki"]["ppl"],
        )


if __name__ == "__main__":
    main()
