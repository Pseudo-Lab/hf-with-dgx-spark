"""Verify direct expert conversion, a portable round trip and batch-one GPUwerk timing."""

import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import draft_public_check as public
import evidence as ev
import expert_model_check as model
import retrieval_check
import search_check

OUT = ev.OUT.parent / "expert-cache"
SOURCES = (
    model.SOURCES
    | public.SOURCES
    | {
        "expert_cache_run.py",
        "expert_cache_check.py",
        "micro_run.py",
        "public_local.py",
    }
)
CONFIG = "channel4"  # Proposal, head and accelerator options, never the target weights.
ARMS = ("direct", "reload")


def stock(inputs):
    return public.stock(
        SimpleNamespace(
            panel=inputs / "holdout",
            records=inputs / ("lowbit" if (inputs / "lowbit").is_dir() else "raw"),
        )
    )


def target(refs, folder, key, git):
    dataset = folder / key
    data = ev.read(dataset / "native.json")
    model.native(data, refs, key, git)
    return data


def matrices(rows, stats):
    sizes = []
    for i, (row, n, b) in enumerate(
        zip(rows, stats["p4_counts"], stats["matrix_bytes"], strict=True)
    ):
        reserved = 1024 if 0 < n < 256 else 0
        ev.check(
            type(row["bytes"]) is int
            and row["bytes"] == b - reserved
            and row["projection"] == i
            and row["p4"] == n
            and row["checked"] == row["bytes"]
            and row["fields"] == (5 if n != 256 else 0) + (1 if n != 0 else 0),
            "Missing source words, duplicates or a stored device lookup",
        )
        ev.sha(row["sha256"])
        sizes.append(row["bytes"])
    ev.check(len(sizes) == 80, "Missing expert projection")
    return sum(sizes)


def verify(d, refs, profile, arm, c, base, git):
    retrieval_check.provenance(d, refs["ref"], SOURCES, git, builds=search_check.BUILDS)
    stats = refs["plans"]["plans"][profile]["stats"]
    ev.check(
        d["profile"] == profile
        and d["mode"] == arm
        and arm in ARMS
        and d["proposal_config"] == CONFIG
        and d["mask"] == stats["mask_sha256"]
        and d["native"] == c["verified"]
        and d["sources_w3_p4"] == refs["hashes"]
        and d["baseline"] == public.STOCK
        and d["depth"] == 7
        and d["capacity"] == 2048
        and d["bits"] == public.common.expert_check.PACK
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1,
        "Wrong expert allocation, checkpoint or draft",
    )
    ev.sha(d["cache"])
    size = matrices(d["source_bytes"], stats) + model.widths.FIXED
    ev.check(
        size == d["portable_bytes"] == stats["model_bytes"] - 1024 * stats["mixed"]
        and d["non_expert"] == refs["weights"]["non_expert"]
        and 0 < d["file_bytes"] - size < 2**20
        and 8 * d["file_bytes"] < 4 * model.budgets.PARAMETERS
        and d["prepared_bytes"] == stats["model_bytes"]
        and d["restored"] == c["restored"] == d["after"]
        and type(d["load_ns"]) is int
        and d["load_ns"] > 0
        and type(d["save_ns"]) is int
        and (d["save_ns"] > 0 if arm == "direct" else d["save_ns"] == 0)
        and type(d["build_peak"]) is int
        and d["build_peak"] >= size,
        "Invalid checkpoint round trip",
    )
    r = d["run"]
    public.condition(r, "B", CONFIG, c)
    ev.check(
        r["trace"] is True and d["cache"] == d["checked_cache"],
        "Missing verified replay",
    )
    checked = public.validate_proof(d["proof"], base, False)
    timed, counts = public.rates(r, base, d["proof"])
    public.panel.scores(base, [timed])
    return {
        "checks": checked,
        "counts": counts,
        "performance": search_check.aggregate(timed["samples"]),
        "ttft_ms": median(x["ttft_ms"] for x in timed["samples"]),
        "peak": r["model"]["peak"],
        "setup_ns": r["model"]["setup_ns"],
        "load_ns": d["load_ns"],
        "save_ns": d["save_ns"],
        "build_peak": d["build_peak"],
    }


def pair(a, b):
    for k in (
        "cache",
        "portable_bytes",
        "file_bytes",
        "mask",
        "source_bytes",
        "proof",
        "restored",
    ):
        ev.check(
            ev.fingerprint(a[k]) == ev.fingerprint(b[k]), "Round trip changed " + k
        )
    ev.check(a["run"]["schedule"] == b["run"]["schedule"], "Different proposal trace")


def summary(folder, refs, profile, c, base, git):
    runs = [ev.read(folder / profile / (k + ".json")) for k in ARMS]
    times = {
        k: verify(d, refs, profile, k, c, base, git)
        for k, d in zip(ARMS, runs, strict=True)
    }
    a, b = runs
    pair(a, b)
    panels = [public.rates(x["run"], base, x["proof"])[0] for x in runs]
    data = search_check.aggregate([row for p in panels for row in p["samples"]])
    same = sum(
        x["output"] == y["output_sha256"]
        for x, y in zip(a["proof"], base["samples"], strict=True)
    )
    return {
        "timing": times,
        "total": data,
        "source": a["cache"],
        "file_bytes": a["file_bytes"],
        "portable_bytes": a["portable_bytes"],
        "resident": a["prepared_bytes"] + model.widths.layer.TABLES,
        "same_bf16": same,
        "proof": ev.fingerprint(a["proof"]),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    refs = model.references(args.inputs, args.git)
    base = stock(args.inputs)
    result = {}
    for name in model.PROFILES:
        c = target(refs, args.inputs / "expert-widths", name, args.git)
        result[name] = summary(args.folder, refs, name, c, base, args.git)
        print(name, result[name]["file_bytes"], result[name]["total"])
    raw = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = args.folder / "summary.json"
    if args.write:
        path.write_text(raw)
    ev.check(path.read_bytes() == raw.encode(), "Different portable cache results")


if __name__ == "__main__":
    main()
