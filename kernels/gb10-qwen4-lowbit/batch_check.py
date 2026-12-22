"""Audit equal-work single and concurrent GB10 runs without a model or GPU."""

import argparse
import csv
import io
import json
import re
from pathlib import Path
from statistics import median

import evidence as ev
import public_suite
import summarize
import trace_check

OUT = ev.OUT.parent / "batch"
LOWBIT = ("compact-fast", "channel-4")
WIDTHS = (1, 2, 3, 4, 6, 8, 12)
N = 24
COUNT = 64
REPS = 3
NATURAL = tuple(range(0, 240, 10))
SOURCES = {
    "batch_run.py",
    "batch_check.py",
    "answer_trace.py",
    "benchmark_model.py",
    "accuracy.py",
    "boundary.py",
    "public_suite.py",
    "quality.py",
    "record.py",
    "study.py",
    "evidence.py",
    "experiment.py",
    "trace_check.py",
    "summarize.py",
    "verify_weights.py",
}


def order(pass_id):
    if pass_id == 0:
        return list(range(N))
    if pass_id == 1:
        return list(reversed(range(N)))
    if pass_id == 2:
        return [(7 * i + 5) % N for i in range(N)]
    raise ValueError("Unexpected pass")


def groups(pass_id, width):
    if type(width) is not int or width not in WIDTHS:
        raise ValueError("Unsupported group")
    codes = order(pass_id)
    return [codes[j : j + width] for j in range(0, N, width)]


def rates(rows, w, *, requests=N):
    """One pass over an identical mix at every width, including group barriers."""
    count = COUNT * requests
    first = [r["ttft_ms"] for r in rows]
    total = sum(r["total_ms"] for r in rows)
    decode = sum(r["decode_ms"] for r in rows)
    n = (COUNT - 1) * requests
    return {
        "prefill_to_first_ms": median(first),
        "last_ms": median(r["total_ms"] for r in rows),
        "wall_seconds": total / 1000,
        "wall_tok_s": 1000 * count / total,
        "decode_tok_s": 1000 * n / decode,
        "slot_tok_s": 1000 * n / (decode * w),
    }


def validate_groups(rows, traces, expected):
    for group, indices in zip(rows, expected, strict=True):
        ev.check(
            group["requests"] == indices
            and all(type(i) is int for i in group["requests"])
            and type(group["count"]) is int
            and group["count"] == COUNT,
            "Work changed",
        )
        ev.check(
            group["output_sha256"] == [traces[j]["output_sha256"] for j in indices],
            "Different timed IDs",
        )
        first, decode, total = (group[k] for k in ("ttft_ms", "decode_ms", "total_ms"))
        ev.check(
            all(ev.finite(v) and v > 0 for v in (first, decode, total))
            and first + decode <= total + 0.001,
            "Invalid arrival times",
        )


def validate_trials(observations, traces, width):
    trials = []
    ev.check(len(observations) == REPS, "Missing repetition")
    for i, rows in enumerate(observations):
        ev.check(len(rows) * width == N, "Missing group")
        validate_groups(rows, traces, groups(i, width))
        trials.append(rates(rows, width))
    return {
        "runs": trials,
        **{key: median(t[key] for t in trials) for key in trials[0]},
    }


def header(data, prior, git, *, sources=SOURCES):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Changed measurements",
    )
    trace_check.environment(data, prior)
    ev.check(
        data["traces_sha256"] == ev.fingerprint(prior["traces"]), "Wrong serial output"
    )
    ev.check(set(data["sources"]) == sources, "Missing client or protocol")
    ev.check(
        set(data["build"])
        == {x.name for x in (ev.HERE, summarize.ATTN, summarize.RMS)},
        "Build set changed",
    )
    for item in data["build"].values():
        for k in ("kernel", "kernel-builder"):
            meta = item[k]
            ev.check(
                not meta["dirty"] and re.fullmatch("[0-9a-f]{40}", meta["commit"]),
                "Not a clean build",
            )
    origin = data["build"][ev.HERE.name]["kernel"]["commit"]
    for f, digest in data["sources"].items():
        ev.sha(digest)
        if git:
            path = summarize.SOURCES.get(f, ev.HERE) / f
            ev.check(
                summarize.historical(origin, path) == digest, "Different source " + f
            )


def controls(records, profile=None):
    ev.check(profile is None or profile in LOWBIT, "Unknown batch profile")
    base = ev.read(records / ((profile or "reference") + ".json"))
    ev.validate(base, ev.read(records / "reference.json"))
    native = ev.read(records.parent / "public-reference.json")["public"]
    ev.check(
        native["sha256"] == public_suite.BENCH_SHA and len(native["samples"]) == N,
        "Public input pin",
    )
    if profile:
        prior = ev.read(records.parent / "accelerated" / profile / "plain.json")
        ev.check(
            prior["profile"] == profile
            and prior["mode"] == "plain"
            and prior["verified"]
            == ev.fingerprint({k: v for k, v in prior.items() if k != "verified"}),
            "Missing independently restored single-request model",
        )
        answers = prior["answers"]
    else:
        answers = ev.read(records.parent / "answer-traces/reference.json")["traces"]
    generated = ev.read(records / ((profile or "lossless-plus") + "-answers.json"))[
        "answers"
    ]
    trace_check.answers(answers, base["quality"]["kmmlu"], generated)
    return base, native["samples"], [answers[k] for k in NATURAL]


def audit_native(data, base, questions, git, *, sources=SOURCES, count=COUNT):
    header(data, base, git, sources=sources)
    ev.check(
        data["profile"] == base["profile"]
        and len(data["fixed"]) == len(questions)
        and (
            data["profile"] == "reference"
            and "restored" not in data
            or data["profile"] in LOWBIT
            and data.get("restored") == base["weights"]
        ),
        "Missing native rows",
    )
    cells = 0
    for case, prompt in zip(data["fixed"], questions, strict=True):
        ev.check(
            case["ids_sha256"] == prompt["ids_sha256"]
            and case["prompt"] == prompt["prompt_tokens"]
            and case["output"] == count,
            "Unexpected input or output length",
        )
        for key in ("scores_sha256", "raw_sha256"):
            ev.check(len(case[key]) == 1, "Missing trace")
            ev.sha(case[key][0])
        ev.sha(case["output_sha256"])
        ev.sha(case["prompt_sha256"])
        cells += ev.cache_size(case["state"], case["prompt"] + count - 1)
    return cells


def audit(data, native, base, previous, questions, answers, git):
    cells = audit_native(native, base, questions, git)
    header(data, previous, git)
    ev.check(
        data["profile"]
        == previous["profile"]
        == ("lossless-plus" if base["profile"] == "reference" else base["profile"])
        and data["reference_sha256"] == native["verified"]
        and data["weights"] == previous["weights"]
        and data["build"] == native["build"]
        and data["sources"] == native["sources"],
        "Wrong release, weights or reference",
    )
    screened = data["profile"] == "lossless-plus"
    ev.check(data["head_bytes"] == (335728640 if screened else 0), "Wrong W5 index")
    ev.check(
        type(data["peak_bytes"]) is int and data["peak_bytes"] > data["head_bytes"],
        "Invalid peak",
    )
    ev.check(set(data["widths"]) == set(map(str, WIDTHS)), "Missing widths")
    summary = {}
    for w in WIDTHS:
        rec = data["widths"][str(w)]
        ev.check(
            rec["full"] == ev.fingerprint(native["fixed"])
            and rec["natural"] == ev.fingerprint(answers),
            "Logits, termination or final state differ",
        )
        ev.check(
            rec["head_positions"] == (REPS * N * (COUNT - 1) if screened else 0),
            "Unverified fast path coverage",
        )
        ev.check(rec["guards"] == (0 if w == 1 else 6), "Missing rejection checks")
        ev.check(ev.finite(rec["setup_s"]) and rec["setup_s"] >= 0, "Invalid setup")
        stats = validate_trials(rec["timed"], native["fixed"], w)
        base_mode = summary.get("1", stats)
        stats["group_gain"] = stats["wall_tok_s"] / base_mode["wall_tok_s"]
        summary[str(w)] = stats
    return {
        "widths": summary,
        "profile": data["profile"],
        "reference": base["profile"],
        "positions_per_width": N * COUNT,
        "logits_per_width": N * COUNT * ev.V,
        "scores_per_width": N * COUNT * ev.V,
        "natural_logits_per_width": sum(t["tokens"] for t in answers) * ev.V,
        "cache_elements_per_width": cells,
        "total_timed_requests": N * len(WIDTHS) * REPS,
        "peak_gib_all_widths": data["peak_bytes"] / 2**30,
    }


def serialize(out):
    text = io.StringIO()
    w = csv.writer(text, lineterminator="\n")
    columns = (
        "prefill_to_first_ms",
        "last_ms",
        "wall_seconds",
        "wall_tok_s",
        "decode_tok_s",
        "slot_tok_s",
        "group_gain",
    )
    w.writerow(["requests_per_group", *columns])
    for n, row in out["widths"].items():
        w.writerow([n, *(round(row[k], 5) for k in columns)])
    return text.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    p.add_argument("--lowbit", choices=LOWBIT)
    a = p.parse_args()
    base, qs, answers = controls(a.records, a.lowbit)
    prev = ev.read(a.records / ((a.lowbit or "lossless-plus") + ".json"))
    result = audit(
        ev.read(a.folder / "batch.json"),
        ev.read(a.folder / "reference.json"),
        base,
        prev,
        qs,
        answers,
        a.git,
    )
    for name, body in (
        ("summary.csv", serialize(result)),
        ("summary.json", json.dumps(result, allow_nan=False, indent=2) + "\n"),
    ):
        path = a.folder / name
        if a.write:
            path.write_text(body)
        ev.check(path.read_bytes() == body.encode(), "Stale " + name)
    print(serialize(result))
