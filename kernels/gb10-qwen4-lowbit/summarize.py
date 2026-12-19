"""Recompute the GB10 low-bit study tables with only the Python standard library."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import subprocess
from functools import cache
from pathlib import Path

import budgets
import chart
import evidence as ev
import plans

ATTN = ev.HERE.parent / "gb10-qwen4-attention"
RMS = ev.HERE.parent / "gb10-rmsnorm-gated"
SOURCES = {
    "benchmark_model.py": RMS,
    "quality.py": RMS,
    "experiment.py": ATTN,
}
FIRST = "115e8dc24fc887612dd18f09e3e555b99203cd9b"
FIRST_BENCHMARK = "1d9a5df02a62d655a7dd84661e3c308ac600c308c1e387dcb01b6332a581272f"
STAGING_FIX = "d4e84991242e4d3611e7bc803d0bb43b42d560915c8bf65a13970225117b7dea"
FIRST_RECORD = "d021c26d54665ffcd71409b65cf6b1ba8b37d4876f4ea940d109aed4e682e064"
STRIPED_RECORD = "df66c9630c38003eac90dd99547326cd0dd2faf53d594c4335ee9a27c5a746e6"
NAMED_RECORD = "22b03e8d996e967de0d595ad252d7271c6322d775a2b0d24a1512ca88fc3f71b"
SKIP = ("summary.json", "spectra.json", "moment-costs.json")
ALL = (*ev.EXACT, *plans.MIXED, *plans.UNIFORM)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def harness_matches(path, expected):
    # The original reference traces and GGUF runs predate per-run Git
    # revisions. Pin both ends of the mkdir relocation and the optional
    # logical-order key reader. Old recordings never stored striped keys.
    # The named source helper is only used by newer runs. Its removal
    # recovers STRIPED_RECORD byte for byte (test_spark_join_check.py).
    # For revisioned runs historical() still checks the exact source.
    actual = digest(path.read_bytes())
    if path == ev.HERE / "record.py" and expected == FIRST_RECORD:
        return actual in (FIRST_RECORD, STRIPED_RECORD, NAMED_RECORD)
    return actual == expected or (
        path == RMS / "benchmark_model.py"
        and expected == FIRST_BENCHMARK
        and actual == STAGING_FIX
    )


@cache
def historical(commit, path):
    # Only fixed script names are admitted below, and commits are 40 hex digits.
    data = subprocess.check_output(
        ["git", "show", f"{commit}:{path.relative_to(ev.ROOT).as_posix()}"],
        cwd=ev.ROOT,
    )
    return digest(data)


def sources(d, git, *, answers=False):
    files = {"benchmark_model.py", "quality.py", "record.py", "accuracy.py"}
    revision = FIRST
    if d["profile"] == "reference":
        files.add("reference.py")
        ev.check(d["parameters"] == budgets.PARAMETERS, "Parameter count")
    else:
        builds = d["build"]
        revision = builds[ev.HERE.name]["kernel"]["commit"]
        names = {ev.HERE.name, ATTN.name}
        if "interleaved" in d or answers:
            names.add(RMS.name)
        ev.check(builds.keys() == names, "Missing build")
        files.update({"study.py", "budgets.py", "verify_weights.py", "experiment.py"})
        if "plans.py" in d["sources"] or revision != FIRST:
            files.add("plans.py")
        if answers:
            files.update({"grading.py", "open_answers.py"})
    ev.check(files == d["sources"].keys(), "Source set")
    for name, fingerprint in d["sources"].items():
        ev.sha(fingerprint)
        if revision == FIRST and name == "record.py":
            ev.check(fingerprint == FIRST_RECORD, "Reference cache reader")
        if revision == FIRST and name == "benchmark_model.py":
            ev.check(fingerprint == FIRST_BENCHMARK, "Reference staging helper")
        if git:
            path = SOURCES.get(name, ev.HERE) / name
            if name in ("grading.py", "open_answers.py"):
                expected = digest(path.read_bytes())
            else:
                expected = historical(revision, path)
            ev.check(fingerprint == expected, f"Source mismatch for {name}")


def weights(s):
    rows = s["rows"]
    ev.check(
        s["matrices"] == 30720 and [x["layer"] for x in rows] == list(range(40)),
        "Wrong spectra dimensions",
    )
    for row in rows:
        for k in ("gate", "up", "down"):
            item = row[k]
            ev.check(
                1.0
                < item["min_alpha"]
                <= item["mean_alpha"]
                <= item["max_alpha"]
                < math.inf,
                "Invalid Hill exponents",
            )
            for key in ("mse", "weighted_mse"):
                for method in ("compact", "plain"):
                    errs = item[key][method]
                    ev.check(
                        0 < errs["4"] < errs["3"] < math.inf, "Invalid weight error"
                    )
    for key in ("balanced", "experts_first", "fast", "fast_ple4", "head", "delta"):
        ev.check(budgets.mixed(rows, *plans.MIXED[key]) == s[key], "Allocation changed")


def moments(d, reference, git):
    ev.check(
        d["gpu"] == reference["gpu"] == "NVIDIA GB10"
        and d["torch_git"] == reference["torch_git"]
        and d["model_index"]
        == "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
        and d["inputs"] == 120
        and d["matrices"] == 30_720
        and ev.finite(d["seconds"])
        and d["seconds"] > 0,
        "Weight analysis source",
    )
    build = d["build"]
    ev.check(
        set(build) == {"kernel", "kernel-builder"}
        and all(
            p["dirty"] is False and re.fullmatch("[0-9a-f]{40}", p["commit"])
            for p in build.values()
        ),
        "Uncommitted analysis kernel",
    )
    code = ev.HERE / "torch-ext" / "gb10_qwen4_lowbit"
    files = [ev.HERE / x for x in ("moment_costs.py", "plans.py", "budgets.py")]
    files += [code / x for x in ("packing.py", "moments.py", "loader.py", "kernels.py")]
    ev.check(d["sources"].keys() == {f.name for f in files}, "Analysis source set")
    for path in files:
        checksum = d["sources"][path.name]
        ev.sha(checksum)
        if git:
            ev.check(
                historical(build["kernel"]["commit"], path) == checksum,
                f"Weight analysis source mismatch for {path.name}",
            )
    rows = d["rows"]
    ev.check([row["layer"] for row in rows] == list(range(40)), "Missing expert layer")
    pairs = {str(i) + str(j) for i in (2, 3, 4) for j in (2, 3, 4)}
    for row in rows:
        ev.check(
            set(row["pairs"]) == pairs
            and all(ev.finite(v) and v > 0 for v in row["pairs"].values()),
            "Incomplete joint costs",
        )
    ev.check(d["layouts"].keys() == plans.CHANNEL.keys(), "Missing channel plan")
    for profile, (ple, cap, dense) in plans.CHANNEL.items():
        plan = budgets.joint(rows, ple, dense, cap)
        ev.check(d["layouts"][profile] == plan, "Inconsistent moment allocation")


def compare(metrics, base, d, ref):
    ratios = {}
    for name in ev.CASES:
        a = metrics["timing"][name]["128"]
        b = base["timing"][name]["128"]
        x, y = ref["traces"][name]["output"], d["traces"][name]["output"]
        diff = [i + 1 for i, (u, v) in enumerate(zip(x, y, strict=True)) if u != v]
        ratios[name] = {
            "decode_speedup": a["decode_tok_s"]["median"] / b["decode_tok_s"]["median"],
            "total_speedup": b["total_ms"]["median"] / a["total_ms"]["median"],
            "first_difference": diff[0] if diff else None,
            "positional_mismatches": len(diff),
        }
    return {
        "vs_original": ratios,
        "expert_bpw": d.get("storage", {}).get("expert_bpw"),
        "state_ratio": d["model_bytes"] / ref["model_bytes"],
        "peak_gib": d["timing"]["peak"] / (1 << 30),
        "ppl_increase": metrics["wiki"]["ppl"] / base["wiki"]["ppl"] - 1,
    }


def collect(folder, git=False):
    def read(name):
        return ev.read(folder / f"{name}.json")

    ref = read("reference")
    if (folder / "spectra.json").exists():
        weights(read("spectra"))
    if (folder / "moment-costs.json").exists():
        moments(read("moment-costs"), ref, git)
    paths = {p.stem for p in folder.glob("*.json") if p.name not in SKIP}
    profiles = [n for n in ALL if n in paths]
    answers = {n for n in profiles if n + "-answers" in paths}
    ev.check(
        paths == set(profiles) | {a + "-answers" for a in answers}, "Unexpected file"
    )
    baseline = read("lossless-plus-answers") if answers else None
    stats = {}
    for name in profiles:
        data = read(name)
        ev.check(data["profile"] == name, "Mislabeled run")
        metrics = ev.validate(data, ref)
        sources(data, git)
        if name not in ev.EXACT:
            opts, budget = plans.layout(name, folder)
            ev.check(
                opts == data["options"] and budget == data["storage"], "Weight plan"
            )
        if name in answers:
            natural = read(name + "-answers")
            metrics["quality"]["leading"] = ev.continuations(natural, data, baseline)
            sources(natural, git, answers=True)
        stats[name] = metrics
        metrics.update(compare(metrics, stats["reference"], data, ref))
    return stats


def table(stats):
    s = io.StringIO()
    writer = csv.writer(s, lineterminator="\n")
    writer.writerow(
        [
            "profile",
            "reference",
            "model_bytes",
            "bpw",
            "peak_gib",
            "prompt",
            "output",
            "ttft_ms",
            "decode_tok_s",
            "min_tok_s",
            "max_tok_s",
            "total_ms",
            "forced_tok_s",
            "first_id_correct",
            "ad_correct",
            "leading_correct",
            "json_correct",
            "perplexity",
            "top1_agreement",
            "kl",
        ]
    )
    for name, row in stats.items():
        q, w = row["quality"], row["wiki"]
        for case, values in row["timing"].items():
            for n, t in values.items():
                speed = t["decode_tok_s"]
                forced = row.get("forced", {}).get(case, {}).get(n, {})
                writer.writerow(
                    [
                        name,
                        "original" if name in ev.EXACT else "restored",
                        row["bytes"],
                        round(row["model_bpw"], 6),
                        round(row["peak_gib"], 3),
                        ev.CASES[case][0],
                        n,
                        round(t["ttft_ms"]["median"], 3),
                        *(round(speed[k], 4) for k in ("median", "min", "max")),
                        round(t["total_ms"]["median"], 3),
                        round(forced["decode_tok_s"]["median"], 4) if forced else "",
                        q["kmmlu"]["correct"],
                        q["choice"]["correct"],
                        q.get("leading", {}).get("correct", ""),
                        q["json"]["correct"],
                        round(w["ppl"], 6),
                        round(w["agreement"], 7),
                        round(w["mean_kl"], 7),
                    ]
                )
    return s.getvalue()


def export(folder, stats, write):
    # Signatures are for detecting accidentally changed or missing records.
    include = [p for p in folder.glob("*.json") if p.name != "summary.json"]
    signed = "".join(f"{digest(p.read_bytes())}  {p.name}\n" for p in sorted(include))
    results = {
        "SHA256SUMS": signed,
        "summary.json": json.dumps(stats, ensure_ascii=False, allow_nan=False, indent=2)
        + "\n",
        "summary.csv": table(stats),
        "throughput.svg": chart.render(stats),
    }
    for name, contents in results.items():
        path = folder / name
        if write:
            path.write_bytes(contents.encode())
        else:
            ev.check(path.read_bytes() == contents.encode(), f"Stale report {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ev.OUT)
    parser.add_argument(
        "--write", action="store_true", help="Replace derived tables and manifest"
    )
    parser.add_argument(
        "--git", action="store_true", help="Check source hashes against build commits"
    )
    args = parser.parse_args()
    stats = collect(args.folder, args.git)
    export(args.folder, stats, args.write)
    print(
        f"Checked {len(stats)} full-model records and {sum('leading' in s['quality'] for s in stats.values())} continuation sets."
    )


if __name__ == "__main__":
    main()
