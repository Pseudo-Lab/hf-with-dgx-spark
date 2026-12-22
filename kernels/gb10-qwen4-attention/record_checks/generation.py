"""Validate single-request traces, generation, grading and graph setup."""

import itertools
import json
import math
import statistics as stats
from collections import Counter

from .common import (
    BASE,
    VOCAB,
    check_trace,
    paired,
    read,
    require,
    timing_medians,
    verify_environment,
)

MODES = (
    "baseline",
    "single",
    "linear",
    "indexed",
    "attention",
    "mix",
    "suite",
    "graph",
)
FIXED = ("baseline", "suite", "graph")
PAIRS = (
    ("baseline", "default"),
    ("attention", "default"),
    ("baseline", "single"),
    ("baseline", "linear"),
    ("baseline", "indexed"),
    ("baseline", "mix"),
    ("single", "linear"),
    ("single", "indexed"),
    ("single", "attention"),
    ("attention", "mix"),
    ("mix", "suite"),
    ("single", "suite"),
    ("baseline", "attention"),
    ("baseline", "suite"),
    ("suite", "graph"),
    ("baseline", "graph"),
)


def timings(data, short, *, independent=False):
    names = MODES if short else FIXED
    repeats = 16 if short else 6
    tokens = 32 if short else 128
    match = "matches_prior_baseline" if short else "matches_baseline"
    lengths = {"short": 49, "code": 847}
    if independent:
        lengths["switch"] = 5118
        names = ("baseline", "attention", "default")
        repeats = 6
        tokens = 32
        match = "matches_baseline"
    result = {}
    require(set(data) == set(lengths), "Incomplete timing panel")
    for name, expected in lengths.items():
        case = data[name]
        rows = case["runs"]
        require(
            len(rows) == repeats
            and case["input_tokens"] == expected
            and case["warmup"] == 1
            and case["new_tokens"] == tokens,
            name,
        )
        require(
            all(
                set(r["order"]) == set(names) and len(r["order"]) == len(names)
                for r in rows
            ),
            "Order",
        )
        for i in range(len(names)):
            require(
                Counter(r["order"][i] for r in rows) == dict.fromkeys(names, 2),
                "Timing positions",
            )
        transitions = Counter(p for r in rows for p in itertools.pairwise(r["order"]))
        require(
            transitions == dict.fromkeys(itertools.permutations(names, 2), 2),
            "Timing carryover",
        )
        medians = timing_medians(case, name, names, tokens, match)
        result[name] = {
            "input_tokens": expected,
            "new_tokens": tokens,
            "pairs": repeats,
            "identical_generations": repeats * len(names),
            "medians": medians,
            "comparisons": [
                paired(rows, x, y) for x, y in PAIRS if x in names and y in names
            ],
        }
    return result


def standalone(data, traces_raw, model):
    verify_environment(model, data["environment"], seed=42)
    startup = data["startup"]
    require(
        [r["mode"] for r in startup] == ["baseline", "default", "default"]
        and startup[1]["cubin_files_before"] == 0 < startup[2]["cubin_files_before"]
        and all(
            r["matches_baseline"]
            and r["including_context_ms"] >= r["total_ms"] > r["ttft_ms"] > 0
            and r["additional_peak_bytes"] > 0
            for r in startup
        ),
        "Cold start",
    )
    cases = data["cases"]
    results = timings(cases, True, independent=True)
    for name, case in cases.items():
        variants = case["alternatives"]
        keys = case["input_tokens"] + 1
        require(
            [r["layer"] for r in variants] == list(range(3, 40, 4)),
            "Attention layers",
        )
        totals = Counter()
        for row in variants:
            diffs = row["different_elements"]
            require(
                row["keys"] == keys
                and row["visible"] == min(keys, 2048 + keys % 4)
                and set(diffs)
                == {
                    "gb10",
                    "eager",
                    "math",
                    "repeat_kv",
                    "compact_efficient",
                    "compact_flash",
                    "flex_triton",
                    "flex_triton_decode",
                }
                | ({"cudnn"} if row["cudnn_available"] else set())
                and type(row["cudnn_available"]) is bool
                and row["bf16_elements"] == 4096
                and diffs["gb10"] == 0
                and all(0 <= x <= row["bf16_elements"] for x in diffs.values()),
                f"Alternate attention {name}",
            )
            totals.update(diffs)
        results[name]["alternatives"] = {
            "compared_per_method": sum(r["bf16_elements"] for r in variants),
            "different_elements": dict(totals),
            "cudnn_available_layers": sum(v["cudnn_available"] for v in variants),
        }
        raw = case["audit"]
        ids = raw["baseline"]["ids"]
        if name != "switch":
            require(ids == traces_raw[name]["runs"]["baseline"]["ids"], name)
        for mode in ("baseline", "attention", "default", "graph"):
            row = raw[mode]
            check_logits(row, 32, ids)
            calls = {}
            if mode != "baseline":
                calls.update(
                    _recurrent=30 * 31, verified_decay=30 * 31, _decode=10 * 31
                )
                if name == "switch":
                    # The first two cached steps have 5119 and 5120 keys.
                    calls["_parallel_tiles"] = 10 * 29
                if mode == "default":
                    calls["_project"] = 80 * 31
                if mode == "graph":
                    calls["replay"] = 120 * 31
            require(dict(row["calls"]) == calls, f"Standalone launches {name} {mode}")
        results[name]["audit_per_candidate"] = {
            "tokens": len(ids),
            "fp32_logits": len(ids) * VOCAB,
            "fp32_scores": len(ids) * VOCAB,
            "different_elements": 0,
            "calls_by_mode": {k: v["calls"] for k, v in raw.items()},
        }
    return results


def audit(row, mode, steps, prompts=1):
    require(row["reference_calls"] == 0, "Unexpected single-pass RMSNorm reference")
    calls = row["optimized_calls"]
    if mode == "baseline":
        require(row["calls"] == 0 and not calls, "Contaminated baseline")
        return
    require(row["calls"] == steps * 30 and row["elements"] > 0, "Gated norm coverage")
    decode = steps - prompts
    needed = {
        "chunk": prompts * 30,
        "causal_prefill": prompts * 30,
        "causal_step": decode * 30,
        "recurrent": decode * 30,
        "verified_decay": decode * 30,
        "norm_rope": 40 * steps,
        "select": 10 * steps,
        "mask": 10 * steps,
        "compress": 10 * steps,
        "sdpa": 10 * decode,
    }
    if mode in ("suite", "graph"):
        needed.update(attention_gate=10 * steps)
        if mode == "suite":
            needed.update(
                expert_projection=80 * decode, mix=81 * steps, group_norm=84 * steps
            )
        else:
            needed.update(
                replay=120 * decode,
                mix=steps + 80 * prompts,
                group_norm=4 * steps + 80 * prompts,
            )
    require(
        Counter(calls) == Counter(needed),
        f"Launch counts {mode} {calls} expected {needed}",
    )


def traces(data, prior):
    stages = {
        "short": (49, 32),
        "code": (847, 32),
        "boundary": (2047, 9),
        "wide": (8192, 9),
    }
    require(set(data) == set(stages), "Missing trace")
    totals, by_dtype, launches = {}, {}, {}
    for name, (n, steps) in stages.items():
        case = data[name]
        require((case["input_tokens"], case["new_tokens"]) == (n, steps), name)
        runs = case["runs"]
        baseline = runs["baseline"]
        if name in prior:
            old = prior[name]
            expected = old["output_token_ids"][old["pairs"][0]["baseline"]["output"]]
            require(baseline["ids"] == expected, f"Historical tokens {name}")
        for mode in ("baseline", "attention", "suite", "graph"):
            row = runs[mode]
            audit(row["audit"], mode, steps)
            check_logits(row, steps, baseline["ids"])
            check_trace(row["trace"], baseline["trace"], range(n, n + steps), mode)
            t = totals.setdefault(mode, Counter())
            launches.setdefault(mode, Counter()).update(row["audit"]["optimized_calls"])
            for info in row["trace"].values():
                by_dtype.setdefault(mode, Counter())[info["dtype"]] += info["elements"]
            t["rms_gated_calls"] += row["audit"]["calls"]
            t["reference_calls"] += row["audit"]["reference_calls"]
            t["steps"] += steps
            t["fp32_logits"] += row["fp32_logits"]
            t["fp32_scores"] += row["fp32_scores"]
            t["trace_tensors"] += sum(d["tensors"] for d in row["trace"].values())
            t["trace_elements"] += sum(d["elements"] for d in row["trace"].values())
            t["different_elements"] += row["different_logits"] + row["different_scores"]
    del totals["baseline"]
    return {
        mode: {
            **counts,
            "elements_by_dtype": by_dtype[mode],
            "optimized_calls": launches[mode],
        }
        for mode, counts in totals.items()
    }


def check_logits(row, steps, ids):
    require(
        row["matches_baseline"]
        and row["ids"] == ids
        and len(ids) == steps
        and all(type(t) is int and 0 <= t < VOCAB for t in ids),
        "Token mismatch",
    )
    require(
        row["fp32_logits"] == row["fp32_scores"] == steps * VOCAB, "Vocabulary coverage"
    )
    require(
        row["different_logits"] == row["different_scores"] == 0,
        "Logit / score mismatch",
    )


def sampled(rows):
    require(
        [(r["seed"], r["left_padding"]) for r in rows]
        == [(741, 0), (2026, 7), (1907, 11)],
        "Sampling cases",
    )
    for case in rows:
        require(
            (case["temperature"], case["top_p"], case["top_k"]) == (0.7, 0.9, 40),
            "Sampling parameters",
        )
        for mode in FIXED:
            row = case["runs"][mode]
            require(row["matches_rng"], "Sampling RNG drift")
            check_logits(row, 32, case["runs"]["baseline"]["ids"])
            audit(row["audit"], mode, 32)
    return {
        "cases": len(rows),
        "new_tokens": 32 * len(rows),
        "fp32_logits": 32 * len(rows) * VOCAB,
        "fp32_scores": 32 * len(rows) * VOCAB,
        "different_elements": 0,
    }


def long_answers(rows, history):
    total = 0
    calls = {m: Counter() for m in FIXED}
    require(set(rows) == {"short", "code"}, "Missing EOS comparison")
    for name, case in rows.items():
        old = history["cases"][name]["baseline"]
        steps = old["length_with_eos"]
        for mode in FIXED:
            r = case[mode]
            require(
                r["matches_historical_answer"]
                and r["eos"]
                and r["length_with_eos"] == steps,
                name,
            )
            require(r["ids_sha256"] == old["ids_sha256"], "Long answer IDs")
            require(
                r["different_logits"] == 0
                and r["fp32_logits"] == steps * VOCAB
                and r["logits_sha256"] == case["baseline"]["logits_sha256"]
                and len(r["logits_sha256"]) == 64
                and set(r["logits_sha256"]) <= set("0123456789abcdef"),
                "Long logits",
            )
            audit(r["audit"], mode, steps)
            calls[mode].update(r["audit"]["optimized_calls"])
            calls[mode].update(
                rms_gated=r["audit"]["calls"], reference=r["audit"]["reference_calls"]
            )
        total += steps
    return {
        "tokens_including_eos": total,
        "calls_by_mode": calls,
        "fp32_logits": total * VOCAB,
        "different_logits": 0,
    }


def quality(root):
    report = read(root / "quality.json")
    exam = read(root / "exam.jsonl")
    structured = read(root / "structured.json")
    require(len(exam) == 250 and len(structured) == 32, "Truncated evaluation")
    old_exam = read(BASE / "quality/kmmlu.jsonl")
    old_structured = read(BASE / "quality/checks.jsonl")
    for row, old in zip(exam, old_exam, strict=True):
        require(
            (row["subject"], row["row"]) == (old["subject"], old["row"]), "KMMLU order"
        )
        require(
            row["all_scores_equal"]
            and 0 <= row["baseline"]["id"] < VOCAB
            # In the pinned tokenizer, letter IDs A through D are 32 through 35.
            and {32: "A", 33: "B", 34: "C", 35: "D"}.get(row["baseline"]["id"], "other")
            == old["baseline"]["token"]
            and row["baseline"] == row["suite"]
            and all(
                row["suite"][k] == old["baseline"][k]
                for k in ("correct", "choice_correct")
            )
            and row["suite"]["matches_prior_baseline"],
            "KMMLU output",
        )
    pairs = zip(structured, old_structured, strict=True)
    for i, (row, old) in enumerate(pairs, 1):
        try:
            parsed = json.loads(row["baseline"]["text"])
        except ValueError:
            parsed = None
        correct = (
            row["baseline"]["eos"]
            and isinstance(parsed, list)
            and all(type(x) is int for x in parsed)
            and parsed == old["expected"]
        )
        require(
            row["case"] == i
            and row["baseline"]["correct"] is correct
            and row["task"] == old["task"]
            and row["baseline"] == row["suite"]
            and all(row["suite"][k] == v for k, v in old["baseline"].items())
            and row["suite"]["matches_prior_baseline"],
            "Structured task",
        )
    a, b = report["exam"], report["structured"]
    require(
        a["identical_tokens"] == a["identical_vocab_scores"] == a["cases"] == 250,
        "Exam summary",
    )
    require(b["identical_sequences"] == b["cases"] == 32, "Structured summary")
    for rows, summary in ((exam, a), (structured, b)):
        require(summary["baseline"] == summary["suite"], "Grade change")
        for key, value in summary["suite"].items():
            require(sum(row["suite"][key] for row in rows) == value, key)
    audit(a["audit"], "suite", len(exam), len(exam))
    audit(b["audit"], "suite", b["tokens"], len(structured))
    # Both suites match every baseline grade above. Count the earlier
    # changes individually so that gains and losses cannot cancel out.
    previous = {}
    for label, rows, field in (
        ("kmmlu_generated", old_exam, "correct"),
        ("kmmlu_best_choice", old_exam, "choice_correct"),
        ("json", old_structured, "correct"),
    ):
        previous[label] = {
            "originally_correct": sum(
                r["baseline"][field] and not r["triton"][field] for r in rows
            ),
            "originally_wrong": sum(
                not r["baseline"][field] and r["triton"][field] for r in rows
            ),
            "now_different": 0,
        }
    return {
        "prior_grade_changes": previous,
        "exam": a["suite"],
        "exam_first_token_scores": VOCAB * len(exam),
        "structured": b["suite"],
        "structured_tokens": b["tokens"],
    }


def graph_setup(setup, short, sustained):
    """Estimate how many requests repay a warm capture, excluding JIT."""
    measured = {k: setup[k]["warm_median_ms"] for k in ("suite", "graph")}
    extra = measured["graph"] - measured["suite"]
    cases = []
    for panel in (short, sustained):
        for name, case in panel.items():
            gain = stats.median(
                r["suite"]["total_ms"] - r["graph"]["total_ms"] for r in case["runs"]
            )
            cases.append(
                {
                    "prompt": name,
                    "new_tokens": case["new_tokens"],
                    "median_saved_ms": gain,
                    "requests_to_recover": max(1, math.ceil(extra / gain))
                    if gain > 0
                    else None,
                }
            )
    return {"warm_ms": measured, "additional_ms": extra, "estimates": cases}
