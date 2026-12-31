"""Check each GB10 verifier against the corresponding model before comparing speeds."""

import argparse
import csv
import io
import json
import re
from pathlib import Path
from statistics import median

import community_summary as community
import evidence as ev
import footprint
import limits_check
import plans
import quick_suite
import summarize
import trace_check

OUT = ev.OUT.parent / "accelerated"
SOURCES = {
    "accelerated.py",
    "accuracy.py",
    "answer_trace.py",
    "benchmark_model.py",
    "boundary.py",
    "budgets.py",
    "evidence.py",
    "experiment.py",
    "grading.py",
    "limits_check.py",
    "plans.py",
    "public_local.py",
    "public_suite.py",
    "quality.py",
    "quick_suite.py",
    "record.py",
    "study.py",
    "verify_weights.py",
    "wiki_trace.py",
}
DEPTH = {
    "plain": 0,
    "dfauto": 7,
    "mtp1": 1,
    "mtp2": 2,
    "mtp3": 3,
    **{f"df{n}": n for n in range(1, 8)},
}
FORCED = [248044, 235, 1000, 1, 123, 125, 241, 10, 248046, 232, 244, 1, 0, 301, 43, 2]


def provenance(result, ref, git):
    trace_check.environment(result, ref)
    build = result["build"]
    ev.check(
        build.keys() == {ev.HERE.name, summarize.ATTN.name, summarize.RMS.name},
        "Incomplete builds",
    )
    for metadata in build.values():
        for component in ("kernel", "kernel-builder"):
            code = metadata[component]
            ev.check(
                code["dirty"] is False and re.fullmatch("[a-f0-9]{40}", code["commit"]),
                "Uncommitted build",
            )
    scripts = result["sources"]
    ev.check(scripts.keys() == SOURCES, "Incomplete script provenance")
    for name, hash_ in scripts.items():
        ev.sha(hash_)
        if git:
            path = summarize.SOURCES.get(name, ev.HERE) / name
            rev = build[ev.HERE.name]["kernel"]["commit"]
            ev.check(
                summarize.historical(rev, path) == hash_, f"Script mismatch at {name}"
            )
    ev.check(
        result["verified"]
        == ev.fingerprint({k: v for k, v in result.items() if k != "verified"}),
        "Modified measurement",
    )


def coverage(rows, depth):
    histogram = [0] * (depth + 1)
    tails = 0
    for r in rows:
        counts = r["matched"]
        extra = r["single_steps"]
        ev.check(
            len(counts) == depth + 1 and all(type(n) is int and n >= 0 for n in counts),
            "Invalid accepted-block histogram",
        )
        ev.check(type(extra) is int and extra >= 0, "Wrong non-speculative tail")
        ev.check(
            sum(counts) == 0 if depth == 0 else extra <= depth, "Unexpected block use"
        )
        ev.check(
            1 + extra + sum((i + 1) * v for i, v in enumerate(counts))
            == r["output_tokens"],
            "Missing or extra emitted tokens",
        )
        histogram = [a + b for a, b in zip(histogram, counts, strict=True)]
        tails += extra
    steps = sum(histogram)
    accepted = sum(i * x for i, x in enumerate(histogram))
    return {
        "histogram": histogram,
        "blocks": steps,
        "single_steps": tails,
        "accepted": accepted,
        "proposals": steps * depth,
        "mean_committed": 1 + accepted / steps if steps else None,
    }


def proposals(rows, depth, adaptive=False, *, mtp_auto=False):
    """Verify the measured depth distribution against actual committed IDs."""
    stats = coverage(rows, depth)
    if mtp_auto:
        ev.check(depth in (5, 7) and not adaptive, "Invalid adaptive MTP mode")
        stats["proposals"] = 0
    if not depth:
        return stats
    allowed = (1, 2, 3, 5, 7) if adaptive else (depth,)
    if mtp_auto:
        allowed = range(1, depth + 1)
    by_width = [0] * depth
    for row in rows:
        hist = [0] * (depth + 1)
        seen = set()
        checked = [0] * depth
        for k, hit, count in row.get("checked", ()):
            ev.check(
                all(type(x) is int for x in (k, hit, count))
                and 0 <= hit <= k <= depth
                and count > 0
                and k in allowed
                and (k, hit) not in seen,
                "Invalid verification width",
            )
            seen.add((k, hit))
            hist[hit] += count
            by_width[k - 1] += count
            checked[k - 1] += count
        ev.check(hist == row["matched"], "Different proposal counts")
        if mtp_auto:
            ev.check(
                row["single_steps"] <= 1 and "drafted" in row,
                "Missing adaptive MTP accounting",
            )
            seen = set()
            for k, n, count in row["drafted"]:
                ev.check(
                    all(type(v) is int for v in (k, n, count))
                    and 1 <= k <= n <= depth
                    and n - k <= 1
                    and count > 0
                    and (k, n) not in seen,
                    "Invalid MTP proposal cost",
                )
                seen.add((k, n))
                checked[k - 1] -= count
                stats["proposals"] += n * count
            ev.check(not any(checked), "Mismatched draft and verification counts")
        else:
            ev.check("drafted" not in row, "Unexpected adaptive MTP proposal costs")
    stats["by_depth"] = by_width
    stats["verified_proposals"] = sum((k + 1) * n for k, n in enumerate(by_width))
    return stats


def compare_public(candidate, control, check_output):
    stats = community.public_pairs(control, candidate)
    ev.check(stats["matched"], "Mismatched public prompts")
    for a, b in zip(candidate["samples"], control["samples"], strict=True):
        ev.check(
            a["input_sha256"] == b["input_sha256"] and a["kind"] == b["kind"],
            "Changed public input",
        )
        if check_output:
            for key in ("output_tokens", "output_sha256", "stop"):
                ev.check(a[key] == b[key], "Non-equivalent public answer")
    return stats


def mode(data, control, natural, plain, reference, *, git=False):
    provenance(data, reference, git)
    profile = data["profile"]
    method = data["mode"]
    exact = profile == "lossless-plus"
    depth = DEPTH[method]
    ev.check(
        data["depth"] == depth
        and type(data["depth"]) is int
        and data["profile"]
        == control["profile"]
        == natural["profile"]
        == plain["profile"],
        "Unexpected target",
    )
    ev.check(
        data["control_sha256"] == ev.fingerprint(control)
        and data["natural_sha256"] == ev.fingerprint(natural),
        "Changed controls",
    )
    ev.check(
        data["reference"] == ("original" if exact else "eager-restored"),
        "Wrong reference",
    )
    ev.check(
        data["model_bytes"] == control["model_bytes"] <= data["load_peak"], "Footprint"
    )
    ev.check(
        all(
            ev.finite(data[k]) and data[k] > 0
            for k in ("load_s", "prepare_s", "capture_s")
        ),
        "Invalid setup time",
    )
    parallel = method.startswith("df")
    if parallel:
        ev.check(
            data["draft_revision"] == "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
            and data["draft_sha256"]
            == "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
            "Unexpected parallel drafter",
        )
    search = 248320 * 2048 // 4 + 2 * 248320 * (2048 // 256)
    expected_draft = search + (790317568 if parallel else 1717249536)
    ev.check(
        data["draft_s"] >= 0
        and type(data["draft_bytes"]) is int
        and (
            data["draft_bytes"] == expected_draft if depth else data["draft_bytes"] == 0
        ),
        "Incorrect draft cost",
    )
    ev.check(
        data["traces_sha256"] == ev.fingerprint(control["traces"])
        and data["quality_sha256"] == ev.fingerprint(control["quality"]),
        "Generation changed",
    )
    for field in ("forced", "cases", "answers", "build", "sources", "wiki_sha256"):
        ev.check(data[field] == plain[field], f"Changed {field}")
    if depth:
        ev.check(data["plain_sha256"] == plain["verified"], "Draft target mismatch")
        ev.check("wiki" not in data and "weights" not in data, "Double-counted audit")
    else:
        ev.check(
            data["mode"] == "plain"
            and data == plain
            and data["weights"] == control["weights"],
            "Weights not independently checked",
        )
        ev.check(
            data["wiki_sha256"] == ev.fingerprint(data["wiki"]), "Missing wiki check"
        )
    question = data["forced"]
    ev.check(question["output"] == FORCED, "Incorrect forced replay")
    ev.sha(question["logits_sha256"])
    forced_cache = ev.cache_size(
        question["cache"], ev.CASES["short"][0] + len(FORCED) - 1
    )
    ev.check(data["rejected"] == 13, "Unsupported requests must be rejected")
    # The control for a lossy model is its independent eager restoration.
    # The lossless case is additionally tied to stock traces in collect().
    target = dict(data, verified=ev.fingerprint(data["cases"]))
    limits = limits_check.audit(
        target, dict(plain, verified=ev.fingerprint(plain["cases"]))
    )
    answers = trace_check.answers(
        data["answers"], control["quality"]["kmmlu"], natural["answers"]
    )

    def accounting(rows, depth):
        return proposals(rows, depth, method == "dfauto")

    t = ev.timing(data["timing"])
    baseline = ev.timing(reference["timing"])
    old = ev.timing(control["timing"])
    deployed = ev.timing(plain["timing"])
    measured = {}
    for k in ev.CASES:
        rows = data["timing"]["cases"][k]["samples"]
        for n in (32, 128):
            sub = [r for r in rows if r["output_tokens"] == n]
            cov = accounting(sub, depth)
            item = t[k][str(n)]
            item["coverage"] = cov
            item["e2e_tok_s"] = 1000 * n / item["total_ms"]["median"]
            for label, other in (
                ("original", baseline),
                ("previous", old),
                ("plain", deployed),
            ):
                c = other[k][str(n)]
                item["vs_" + label] = {
                    "decode": item["decode_tok_s"]["median"]
                    / c["decode_tok_s"]["median"],
                    "end_to_end": c["total_ms"]["median"] / item["total_ms"]["median"],
                }
        measured[k] = t[k]
    public = data["public"]
    stats = community.public(public)
    stats["coverage"] = accounting(public["samples"], depth)
    stats["vs_plain"] = compare_public(public, plain["public"], True)
    categories = sorted({r["kind"] for r in public["samples"]})
    stats["by_task"] = {}
    for category in categories:
        rows = [s for s in public["samples"] if s["kind"] == category]
        stats["by_task"][category] = {
            "count": len(rows),
            "coverage": accounting(rows, depth),
            "decode_tok_s": median(s["decode_tok_s"] for s in rows),
            "e2e_tok_s": 1000
            * sum(s["output_tokens"] for s in rows)
            / sum(s["total_ms"] for s in rows),
        }
    text = control["model_bytes"] - 280 - 2 * footprint.VISION
    return {
        "target": profile,
        "method": method,
        "equivalent_to": data["reference"],
        "model_bytes": control["model_bytes"],
        "draft_bytes": data["draft_bytes"],
        "text_bpw": 8 * text / footprint.TEXT,
        "text_and_draft_bpw": 8 * (text + data["draft_bytes"]) / footprint.TEXT,
        "measurement_peak_gib": data["timing"]["peak"] / 2**30,
        "graph_s": data["capture_s"],
        "draft_s": data["draft_s"],
        "prepare_s": data["prepare_s"],
        "timing": measured,
        "public": stats,
        "quick": quick_suite.check(data["quick"], plain["quick"], depth, accounting),
        "answers": answers,
        "limits": limits,
        "forced_cache_elements": forced_cache,
        "wiki_sha256": data["wiki_sha256"],
    }


# The stock control and its unchanged repeat predate adaptive MTP cost
# accounting in accelerated.py. Check all nine files at the published
# stock revision, as for the other versioned execution traces.
STOCK_REVISION = "99dcdc7d083c0b3e47e16aa8b9fd6251bfe33fa2"


def original_public(data, ref, check_sources):
    trace_check.environment(data, ref)
    ev.check(
        data["profile"] == "reference"
        and data["traces_sha256"] == ev.fingerprint(ref["traces"])
        and data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Changed native public control",
    )
    files = {
        "public_original.py",
        "accelerated.py",
        "accuracy.py",
        "public_suite.py",
        "public_local.py",
        "quick_suite.py",
        "record.py",
        "benchmark_model.py",
        "quality.py",
    }
    ev.check(set(data["sources"]) == files, "Wrong stock sources")
    for key, digest in data["sources"].items():
        ev.sha(digest)
        if check_sources:
            path = summarize.SOURCES.get(key, ev.HERE) / key
            ev.check(
                summarize.historical(STOCK_REVISION, path) == digest,
                f"Changed source {key}",
            )
    result = community.public(data["public"])
    result["coverage"] = coverage(data["public"]["samples"], 0)
    result["quick"] = quick_suite.check(data["quick"], data["quick"], 0, coverage)
    return result


def collect(folder, records, audit, comparisons, git):
    ref = ev.read(records / "reference.json")
    ev.validate(ref, ref)
    results = {}
    stock = audit / "public-reference.json"
    if stock.exists():
        source = ev.read(stock)
        original_public(source, ref, git)
    dirs = sorted(d for d in folder.iterdir() if d.is_dir())
    for d in dirs:
        name = d.name
        ev.check(name == "lossless-plus" or name in plans.MIXED, "Unknown profile")
        control = ev.read(records / (name + ".json"))
        natural = ev.read(records / (name + "-answers.json"))
        score = ev.validate(control, ref)
        ev.continuations(
            natural, control, ev.read(records / "lossless-plus-answers.json")
        )
        plain = ev.read(d / "plain.json")
        w = trace_check.wiki(plain["wiki"], control["wiki"])
        if name == "lossless-plus":
            native = trace_check.collect(audit, records, git)
            ev.check(
                native["wiki"] == w
                and native["answers"]["digest"] == ev.fingerprint(plain["answers"]),
                "Not equivalent to original full logits",
            )
            cases = ev.read(audit / "boundary/reference.json")
            limits_check.audit(cases)
            ev.check(
                cases["cases"] == plain["cases"],
                "Not equivalent to original boundary traces",
            )
        else:
            original = ev.read(audit / "wiki-traces/reference.json")
            ev.check(
                [x["input_sha256"] for x in plain["wiki"]]
                == [x["input_sha256"] for x in original["blocks"]],
                "Different corpus tokenization",
            )
        public_path = comparisons / ("public-" + name + ".json")
        if "earlier_public_sha256" in plain:
            previous = ev.read(public_path)["public"]
            ev.check(
                plain["earlier_public_sha256"] == ev.fingerprint(previous),
                "Changed public control",
            )
            compare_public(plain["public"], previous, True)
        paths = {p.stem for p in d.glob("*.json")}
        ev.check("plain" in paths and paths <= DEPTH.keys(), "Unknown or missing mode")
        for label in DEPTH:
            if label not in paths:
                continue
            item = ev.read(d / (label + ".json"))
            ev.check(
                item["mode"] == label and item["profile"] == name, "Mislabeled mode"
            )
            row = mode(item, control, natural, plain, ref, git=git)
            row.update(
                transfer_logits=score["logits"], transfer_cache=score["cache_values"]
            )
            row["public"]["comparisons"] = {}
            if stock.exists():
                exact = name == "lossless-plus"
                row["public"]["comparisons"]["reference"] = compare_public(
                    item["public"], source["public"], exact
                )
                if exact:
                    quick_suite.compare(item["quick"], source["quick"])
            for candidate in [
                *community.MODES,
                "hibana-0",
                "hibana-7",
                "hibana-fast-12",
                "vllm-0",
                "vllm-7",
            ]:
                c = comparisons / (candidate + ".json")
                if c.exists():
                    remote = ev.read(c).get("public")
                    if remote:
                        row["public"]["comparisons"][candidate] = (
                            community.public_pairs(remote, item["public"])
                        )
            results[name + "/" + label] = row
    ev.check(results, "No completed profiles")
    return results


def table(rows):
    stream = io.StringIO()
    csvout = csv.writer(stream, lineterminator="\n")
    csvout.writerow(
        [
            "profile",
            "mode",
            "bitwise_control",
            "text_bpw",
            "draft_GB",
            "peak_GiB",
            "short_decode",
            "code_decode",
            "short_total",
            "code_total",
            "public_decode",
            "public_total",
            "public_mean_commit",
        ]
    )
    for r in rows.values():
        a, b = [r["timing"][k]["128"] for k in ev.CASES]
        p = r["public"]
        values = (
            r["text_bpw"],
            r["draft_bytes"] / 1e9,
            r["measurement_peak_gib"],
            a["decode_tok_s"]["median"],
            b["decode_tok_s"]["median"],
            a["e2e_tok_s"],
            b["e2e_tok_s"],
            p["decode_tok_s"]["median"],
            p["e2e_tok_s"],
            p["coverage"]["mean_committed"] or 1,
        )
        csvout.writerow(
            [
                r["target"],
                r["method"],
                r["equivalent_to"],
                *(f"{v:.4f}" for v in values),
            ]
        )
    return stream.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=OUT)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--audit", type=Path, default=ev.OUT.parent)
    cli.add_argument("--comparisons", type=Path, default=community.OUT)
    cli.add_argument("--git", action="store_true")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    result = collect(args.folder, args.records, args.audit, args.comparisons, args.git)
    outputs = {
        "summary.json": json.dumps(result, indent=2, allow_nan=False) + "\n",
        "summary.csv": table(result),
    }
    for filename, body in outputs.items():
        path = args.folder / filename
        if args.write:
            path.write_text(body)
        ev.check(path.read_text() == body, f"Stale {filename}")
    print(outputs["summary.csv"], end="")
