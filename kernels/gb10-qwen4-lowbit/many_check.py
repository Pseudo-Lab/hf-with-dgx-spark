"""Verify exact independent Qwen4 batches against Transformers without a GPU."""

import argparse
import csv
import io
import json
from pathlib import Path

import batch_check as batch
import evidence as ev
import expert_check as expert
import final_summary
import holdout

OUT = ev.OUT.parent / "many"
N = 64
ORDER = "ABCDDCBA"
WIDTH = {"A": 16, "B": 32, "C": 64, "D": 64}
SOURCES = batch.SOURCES | {
    "many_run.py",
    "many_check.py",
    "expert_run.py",
    "expert_check.py",
    "final_summary.py",
    "holdout.py",
    "wiki_trace.py",
    "accelerated.py",
}


def selected():
    # Midpoints of 32 equal bins, chosen without looking at answers or
    # generated lengths. Alternate the language for distinct math items.
    ids = []
    for i in range(32):
        ids.extend(
            ((2 * i + 1) * 250 // 64, 250 + 2 * ((2 * i + 1) * 100 // 64) + i % 2)
        )
    return ids


def groups(step):
    order = list(range(N))
    if step >= 4:
        order.reverse()
    width = WIDTH[ORDER[step]]
    return [order[j : j + width] for j in range(0, N, width)]


def natural_groups():
    # Never mix the 32-token and 384-token limits. Include both tails.
    return [
        list(range(j, min(j + N, b)))
        for a, b in ((0, 250), (250, 450))
        for j in range(a, b, N)
    ]


def controls(records, panel, git):
    base = ev.read(records / "reference.json")
    target = ev.read(records / "lossless-plus.json")
    ev.validate(base, base)
    ev.validate(target, base)
    answers = ev.read(panel / "reference.json")
    final_summary.audit(answers, answers, base, git)
    rows = answers["results"]
    ev.check(
        len(rows) == 450 and len({r["ids_sha256"] for r in rows}) == 450,
        "Repeated holdout prompt",
    )
    samples = [rows[i] for i in selected()]
    ev.check(
        [r["task"] for r in samples] == ["kmmlu", "ko", "kmmlu", "en"] * 16
        and len({r["row"] for r in samples if r["task"] != "kmmlu"}) == 32,
        "Unexpected fixed selection",
    )
    return base, target, answers


def audit_reference(native, base, answers, git):
    ev.check(
        native["answers_sha256"] == answers["verified"]
        and native["selection"] == selected()
        and len(native["fixed"]) == N,
        "Wrong reference or selection",
    )
    questions = []
    for case, idx in zip(native["fixed"], selected(), strict=True):
        n = case["prompt"]
        ev.check(type(n) is int and 0 < n <= 2049 - batch.COUNT, "Bad context length")
        questions.append(
            {"ids_sha256": answers["results"][idx]["ids_sha256"], "prompt_tokens": n}
        )
    return batch.audit_native(native, base, questions, git, sources=SOURCES)


def positive(value):
    return ev.finite(value) and value > 0


def layout(row, target):
    expert.check_qkv(row["qkv_native"], False)
    expert.check_qkv(row["qkv"], True)
    expert.check_gates("C", row["gate_kv"])
    extra = expert.extra_size(row["extra"], True) - expert.extra_size(
        row["extra_native"], False
    )
    storage = expert.footprint(True, target["model_bytes"])
    storage["total"] += extra + row["qkv"]["bytes"] - row["qkv_native"]["bytes"]
    ev.check(
        row["storage"] == storage
        and row["prefill_bytes"] == expert.greedy.RESIDENT
        and row["head_bytes"] == expert.GROUPED_INDEX
        and row["screen_bits"] == 4
        and row["capacity"] == 2048
        and row["draft"] is False
        and positive(row["capture_s"]),
        "Different cache, proposal or weights",
    )


def candidate(data, native, base, target, answers, git):
    cells = audit_reference(native, base, answers, git)
    batch.header(data, target, git, sources=SOURCES)
    ev.check(
        data["profile"] == target["profile"] == "lossless-plus"
        and data["weights"] == target["weights"]
        and data["reference_sha256"] == native["verified"]
        and data["answers_sha256"] == answers["verified"]
        and data["sources"] == native["sources"]
        and data["build"] == native["build"],
        "Different build, client or control",
    )
    layout(data, target)
    return cells


def check_run(run, step, fixed, storage):
    method = ORDER[step]
    width = WIDTH[method]
    schedule = groups(step)
    expected = [fixed[i] for part in schedule for i in part]
    ev.check(
        type(run["step"]) is int
        and run["step"] == step
        and run["method"] == method
        and type(run["width"]) is int
        and run["width"] == width
        and run["combined"] is (method != "D")
        and all(
            type(run[k]) is int for k in ("expert_width", "guard_count", "screened")
        )
        and run["expert_width"] == (width if method != "D" else 16)
        and run["guard_count"] == 6
        and run["screened"] == (batch.COUNT - 1) * N
        and run["full"] == ev.fingerprint(expected)
        and type(run["peak_bytes"]) is int
        and run["peak_bytes"] > storage
        and positive(run["setup_s"])
        and len(run["timed"]) == len(schedule),
        "Different method, serial proof, guarded calls or workload",
    )
    batch.validate_groups(run["timed"], fixed, schedule)


def validate(data, native, base, target, answers, *, git):
    cells = candidate(data, native, base, target, answers, git)
    ev.check(len(data["runs"]) == len(ORDER), "Wrong number of passes")
    rows = {key: [] for key in WIDTH}
    for step, run in enumerate(data["runs"]):
        check_run(run, step, native["fixed"], data["storage"]["total"])
        rows[run["method"]].append(run)
    stats = {}
    for method, width in WIDTH.items():
        runs = rows[method]
        samples = [g for run in runs for g in run["timed"]]
        stats[method] = {
            "width": width,
            "expert_width": runs[0]["expert_width"],
            "passes": [batch.rates(run["timed"], width, requests=N) for run in runs],
            "total": batch.rates(samples, width, requests=N * len(runs)),
            "max_allocated": max(run["peak_bytes"] for run in runs),
            "setup_s": [run["setup_s"] for run in runs],
        }
    ratios = {}
    for pair in ("DC", "AC", "AB", "BC", "AD"):
        a, b = (stats[key] for key in pair)
        ratios[pair] = {
            k: {
                "total": b["total"][k] / a["total"][k],
                "passes": [
                    y[k] / x[k] for x, y in zip(a["passes"], b["passes"], strict=True)
                ],
            }
            for k in ("decode_tok_s", "wall_tok_s", "slot_tok_s")
        }
    return {
        "summary": stats,
        "comparisons": ratios,
        "timed_requests": N * len(ORDER),
        "proof_requests": N * len(ORDER),
        "raw_logits": ev.V * N * batch.COUNT * len(ORDER),
        "state_elements": cells * len(ORDER),
        "distinct_prompts": N,
        "decoded_positions": N * (batch.COUNT - 1) * len(ORDER),
    }


def natural_case(indices, labels):
    return [
        {
            k: labels[i][k]
            for k in ("ids_sha256", "output_sha256", "length", "eos", "logits_sha256")
        }
        for i in indices
    ]


def check_tail(row, indices, labels):
    targets = natural_case(indices, labels)
    lengths = [t["length"] for t in targets]
    start, stop, total = (row[k] for k in ("first_ns", "last_ns", "total_ns"))
    ev.check(
        row["requests"] == indices
        and all(type(i) is int for i in row["requests"])
        and all(type(row[k]) is int for k in ("width", "limit", "screened"))
        and all(type(n) is int for n in row["lengths"])
        and row["width"] == len(indices)
        and row["output_sha256"] == [t["output_sha256"] for t in targets]
        and row["full"] == ev.fingerprint(targets)
        and row["lengths"] == lengths
        and row["limit"] == holdout.LIMITS[labels[indices[0]]["task"]]
        and row["screened"] == (max(lengths) - 1) * len(indices)
        and all(type(x) is int and x > 0 for x in (start, stop, total))
        and start < stop <= total
        and type(row["peak_bytes"]) is int
        and row["peak_bytes"] > 0,
        "Changed natural responses, limits, screening count or clock",
    )


def natural_stats(rows, indices, labels):
    samples = [labels[i] for i in indices]
    correct = sum(t["correct"] for t in samples)
    useful = sum(t["length"] - 1 for t in samples)
    slots = sum(x["screened"] for x in rows)
    seconds = sum(x["total_ns"] for x in rows) / 1e9
    decode = sum(x["last_ns"] - x["first_ns"] for x in rows) / 1e9
    tokens = useful + len(samples)
    return {
        "requests": len(samples),
        "tokens": tokens,
        "correct": correct,
        "raw_logits": tokens * ev.V,
        "wall_seconds": seconds,
        "wall_tok_s": tokens / seconds,
        "seconds_per_correct": seconds / correct,
        "decode_tok_s": useful / decode,
        "useful_positions": useful,
        "executed_positions": slots,
        "utilization": useful / slots,
    }


def natural(data, native, base, target, answers, *, git):
    candidate(data, native, base, target, answers, git)
    labels = answers["results"]
    groups = natural_groups()
    for row, indices in zip(data["runs"], groups, strict=True):
        check_tail(row, indices, labels)
        ev.check(row["peak_bytes"] > data["storage"]["total"], "Unaccounted model")
    widths = {str(len(g)) for g in groups}
    ev.check(
        data["setup_s"].keys() == widths
        and all(
            isinstance(times, list)
            and len(times) == sum(len(g) == int(width) for g in groups)
            and all(positive(t) for t in times)
            for width, times in data["setup_s"].items()
        ),
        "Unexpected graph preparation",
    )
    result = {}
    for name, begin, end in (("all", 0, 450), ("kmmlu", 0, 250), ("math", 250, 450)):
        subset = [r for r in data["runs"] if begin <= r["requests"][0] < end]
        result[name] = natural_stats(subset, range(begin, end), labels)
    return result


def table(summary):
    f = io.StringIO()
    writer = csv.writer(f, lineterminator="\n")
    fields = list(summary["A"]["total"])
    writer.writerow(["method", "width", "expert_width", "pass", *fields])
    for method, info in summary.items():
        for label, values in zip(
            ("first", "second", "all"), [*info["passes"], info["total"]], strict=True
        ):
            writer.writerow(
                [
                    method,
                    info["width"],
                    info["expert_width"],
                    label,
                    *(values[k] for k in fields),
                ]
            )
    return f.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--holdout", type=Path, default=final_summary.DEST)
    p.add_argument("--git", action="store_true")
    p.add_argument("--natural", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    refs = controls(a.records, a.holdout, a.git)
    native = ev.read(a.folder / "reference.json")
    fixed = validate(ev.read(a.folder / "fixed.json"), native, *refs, git=a.git)
    data = {
        "summary.json": json.dumps(fixed, allow_nan=False, indent=2) + "\n",
        "summary.csv": table(fixed["summary"]),
    }
    if a.natural:
        open_end = natural(ev.read(a.folder / "natural.json"), native, *refs, git=a.git)
        data["natural-summary.json"] = (
            json.dumps(open_end, allow_nan=False, indent=2) + "\n"
        )
    for file, text in data.items():
        path = a.folder / file
        if a.write:
            path.write_text(text)
        ev.check(path.read_text() == text, "Stale " + file)
    print(data["summary.csv"], end="")
    if a.natural:
        print(open_end["all"])


if __name__ == "__main__":
    main()
