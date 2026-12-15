"""Pool the same 24 public requests across pre-specified runs, offline.

Read the per-study records alongside their dedicated checks in verify.py.
Keep the generated tokens (which differ across quantizations) in the rate
calculation. The two tags and all repeats of one prompt form one cluster.
"""

import argparse
import csv
import io
from functools import cache
from statistics import median

import block_check
import evidence as ev
import expert_check
import greedy_check
import matchup
import public_control_chart
import search_check

ROOT = ev.OUT.parent
PROFILE = greedy_check.PROFILE
ISOLATED = "Transformers/isolated"
PRIMARY = "head-qkv/C"
# Each experiment has a separate record check. Do not skip missing inputs.
STUDIES = ("search", "experts", "wide", "head-qkv")


def fingerprint(data):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Measurement changed",
    )


def rate(rows):
    return (
        1000 * sum(x["output_tokens"] for x in rows) / sum(x["total_ms"] for x in rows)
    )


def prompts(rows):
    """Interleave tags and runs of the same prompt without weighting short runs twice."""
    ev.check(len(rows) > 0 and len(rows) % 24 == 0, "Incomplete public workload")
    groups = [rows[i::12] for i in range(12)]
    for i, group in enumerate(groups):
        expected = [f"c1r{r}n{i}" for r in (1, 2)] * (len(rows) // 24)
        ev.check([x["tag"] for x in group] == expected, "Different prompt order")
    return groups


def contrasts(a, b, *, metric=rate):
    """First over second. The omit-one range is a sensitivity check, not a CI."""
    aa, bb = prompts(a), prompts(b)
    ratios = [metric(x) / metric(y) for x, y in zip(aa, bb, strict=True)]

    def without(groups, stop):
        return metric([x for j, g in enumerate(groups) if j != stop for x in g])

    omit = [without(aa, i) / without(bb, i) for i in range(12)]
    return {
        "primary_over_row": metric(a) / metric(b),
        "primary_faster_prompts": sum(x > 1 for x in ratios),
        "median_prompt_ratio": median(ratios),
        "omit_one_min": min(omit),
        "omit_one_max": max(omit),
    }


def scores(stock, runs, *, vllm=False, pieces=False):
    pooled = []
    exact = []
    for run in runs:
        if pieces:
            run = dict(
                run,
                samples=[
                    dict(x, text_sha256=x["pieces_sha256"]) for x in run["samples"]
                ],
            )
        checked = matchup.compare_rows(stock, run, vllm=vllm)
        exact.append(checked["same_ids"])
        pooled.extend(run["samples"])
    ev.check(
        len(exact) > 0
        and (all(i is None for i in exact) or all(i is not None for i in exact)),
        "Incomplete evidence",
    )
    totals = search_check.aggregate(pooled)
    return pooled, {
        "requests": len(pooled),
        "output_tokens": totals["output_tokens"],
        "at_limit": sum(x["stop"] == "length" for x in pooled),
        "matching_ids": None if exact[0] is None else sum(exact),
        "first_ms_median": median(x["ttft_ms"] for x in pooled),
        "decode_median": median(x["decode_tok_s"] for x in pooled),
        "decode": totals["decode_tok_s"],
        "end_to_end": totals["e2e_tok_s"],
        **{
            f"{name}_end_to_end": rate([x for x in pooled if x["kind"] == name])
            for name in ("code", "prose", "json", "reason")
        },
    }


@cache
def natural(profile):
    qs = ev.read(ev.OUT / f"{profile}-answers.json")["answers"]
    structured = ev.read(ev.OUT / f"{profile}.json")["quality"]["checks"]
    return {
        "kmmlu": [ev.fingerprint(x["output"]) for x in qs],
        "json": [ev.fingerprint(x["output"]) for x in structured],
    }


# The first 192 tokens of the first tag were used to develop the draft
# policy on these four prompts. Remove both tags and every repeat together.
DRAFT_DEVELOPMENT = frozenset((0, 5, 8, 10))


def other_eight(control, variant, metric):
    """Sensitivity to development overlap. These are still public prompts."""

    def subset(rows):
        groups = [g for i, g in enumerate(prompts(rows)) if i not in DRAFT_DEVELOPMENT]
        ev.check(len(groups) == 8, "Incorrect prompt subset")
        return groups, metric([x for group in groups for x in group])

    a, before = subset(control)
    b, after = subset(variant)
    wins = sum(metric(y) > metric(x) for x, y in zip(a, b, strict=True))
    return before, after, after / before, wins


def paired_table(rows):
    """Use the pre-specified within-process controls for the effects of a single change."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "control",
            "variant",
            "metric",
            "variant_over_control",
            "faster_prompts",
            "median_prompt_ratio",
            "omit_one_min",
            "omit_one_max",
            "control_other_8",
            "variant_other_8",
            "ratio_other_8",
            "faster_other_8",
        ]
    )

    def decode(items):
        return search_check.aggregate(items)["decode_tok_s"]

    for study in ("search", "experts", "wide", "head-qkv", "gate-kv"):
        if study not in STUDIES:
            continue
        if study == "search":
            comparisons = ("AB",)
        else:
            comparisons = (
                expert_check.PAIRS
                if study in ("experts", "head-qkv", "gate-kv")
                else expert_check.WIDE_PAIRS
            )
        for left, right in comparisons:
            before, after = f"{study}/{left}", f"{study}/{right}"
            for label, fn in (("decode", decode), ("end_to_end", rate)):
                result = contrasts(rows[after], rows[before], metric=fn)
                writer.writerow(
                    [
                        before,
                        after,
                        label,
                        *(
                            f"{v:.8f}" if isinstance(v, float) else v
                            for v in (
                                *result.values(),
                                *other_eight(rows[before], rows[after], fn),
                            )
                        ),
                    ]
                )
    return out.getvalue()


def series(*, paired=False):
    initial = ev.read(ROOT / "matchup.json")["modes"]
    ref = ev.read(ROOT / "public-isolated.json")
    fingerprint(ref)
    stock = ref["public"]
    pool, results = {}, {}

    def add(key, file, docs, kind, grade=None):
        ev.check(key not in pool, "Repeated condition")
        rows, summary = scores(
            stock,
            docs,
            vllm=file in ("community/vllm-0.json", "community/vllm-7.json"),
            pieces=file.startswith("velo/"),
        )
        if kind == "original":
            ev.check(
                summary["matching_ids"] == summary["requests"], "Different BF16 output"
            )
        if key in initial:
            previous = initial[key]
            ev.check(
                abs(summary["end_to_end"] - previous["wall"]) < 1e-6
                and summary["matching_ids"] == previous["same_ids"]
                and summary["decode_median"] == previous["decode"],
                "Check matchup.json first",
            )
        pool[key] = rows
        results[key] = {
            "kind": kind,
            **summary,
            "kmmlu": grade["kmmlu"] if grade else None,
            "json": grade["json"] if grade else None,
            "record": file,
        }

    def new(key, file, profile, docs, audit=None):
        grade = None
        if audit is not None:
            ev.check(audit["natural"] == natural(profile), "Incorrect natural answers")
            grade = initial[f"KREW/{profile}/dfauto"]
        add(key, file, docs, "original" if profile == PROFILE else "weight-only", grade)

    for name, row in initial.items():
        file = row["file"]
        add(name, file, [ev.read(ROOT / file)["public"]], row["kind"], row)
    add(ISOLATED, "public-isolated.json", [stock], "original")

    def repeat(study, file, order, *, field="method", profile=PROFILE):
        d = ev.read(ROOT / file)
        fingerprint(d)
        ev.check(
            d["profile"] == profile and "".join(x[field] for x in d["runs"]) == order,
            "Changed study order",
        )
        for key in sorted(set(order)):
            runs = [x for x in d["runs"] if x[field] == key]
            proof = [r["audit"] for r in runs if "audit" in r]
            if key == d.get("audit_method", "C" if study == "experts" else None):
                proof.append(d["audit"])
            ev.check(len(proof) <= 1, "Ambiguous quality evidence")
            new(
                f"{study}/{key}",
                file,
                profile,
                [r["public"] for r in runs],
                proof[0] if proof else None,
            )

    if "search" in STUDIES:
        repeat("search", "search/alternating.json", search_check.ORDER, field="search")
    for study in ("experts", "wide", "head-qkv", "gate-kv"):
        if study in STUDIES:
            repeat(study, f"{study}/experts.json", expert_check.ORDER)
    if "draft-blocks" in STUDIES:
        for profile in block_check.PROFILES:
            repeat(
                f"draft-blocks/{profile}",
                f"draft-blocks/{profile}.json",
                block_check.ORDER,
                profile=profile,
            )
    for profile in (PROFILE, *greedy_check.LOWBIT):
        if ("greedy" if profile == PROFILE else "greedy-lowbit") not in STUDIES:
            continue
        prefix = "greedy/" if profile == PROFILE else f"greedy/{profile}/"
        for method in greedy_check.deployments(profile):
            key = prefix + method
            file = key + ".json"
            d = ev.read(ROOT / file)
            fingerprint(d)
            ev.check(
                d["method"] == method and d["profile"] == profile,
                "Unexpected execution profile",
            )
            new(key, file, profile, [d["public"]], d)
    for key, values in pool.items():
        results[key].update(contrasts(pool[PRIMARY], values))
    return (results, paired_table(pool)) if paired else results


def table(rows):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    fields = list(rows[PRIMARY])
    writer.writerow(["mode", *fields])
    for key in sorted(rows, key=lambda k: (-rows[k]["end_to_end"], k)):
        values = [rows[key][name] for name in fields]
        writer.writerow(
            [key, *(f"{x:.6f}" if isinstance(x, float) else x for x in values)]
        )
    return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result, effects = series(paired=True)
    for file, expected in (
        ("public-panel.csv", table(result)),
        ("public-controls.csv", effects),
        ("public-controls.svg", public_control_chart.render(result, effects, STUDIES)),
    ):
        path = ROOT / file
        if args.write:
            path.write_text(expected)
        ev.check(path.read_text() == expected, f"Stale public comparison in {file}")
    print(
        f"{len(result)} conditions, {sum(x['requests'] for x in result.values())} public requests"
    )
