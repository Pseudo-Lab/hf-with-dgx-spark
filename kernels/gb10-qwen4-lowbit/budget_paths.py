"""Compare resident weight bytes, paired holdout outcomes and WikiText perplexity offline."""

import argparse
import csv
from fractions import Fraction
from io import StringIO

import blend_plan as layer
import budgets
import evidence as ev
import footprint
import micro_check

PANEL = ev.OUT.parent
DOC = PANEL.parent / "quantization.md"
TARGET = PANEL / "budget-paths.csv"
BEGIN = "<!-- budget-paths:begin -->"
END = "<!-- budget-paths:end -->"
EARLY = ("channel-3", "compact-fast", "channel-4", "coupled-4")
PARITY = ("ring-mid", "parity-h16")
LAYERS = ("spread4", "blend4", "channel4")
INDIVIDUAL = ("expert4", "expert35")
COUNTS = {
    "model": budgets.PARAMETERS,
    "text": footprint.TEXT,
    "expert": budgets.EXPERTS,
}
PROFILE_NAMES = ("reference", *EARLY, *PARITY, "microscale", *LAYERS, *INDIVIDUAL)


def sizes(model, expert):
    """Integer bytes include shared tables once and registered int64s in model only."""
    ev.check(
        type(model) is type(expert) is int
        and model <= 2 * budgets.PARAMETERS + layer.PERSISTENT
        and 0 < expert <= 2 * budgets.EXPERTS,
        "Invalid payload",
    )
    text = model - 2 * footprint.VISION - layer.PERSISTENT
    ev.check(expert < text, "Inconsistent expert subset")
    return {"model": model, "text": text, "expert": expert}


def storage(profile, d):
    if profile == "reference":
        ev.check(d["model_bytes"] == budgets.PARAMETERS * 2 + layer.PERSISTENT, "BF16")
        return sizes(d["model_bytes"], 2 * budgets.EXPERTS)
    if profile in EARLY + PARITY:
        s = d["storage"]
        shared = s.get("shared_bytes", 0)
        expert = s["expert_codes_bytes"] + s["expert_metadata_bytes"]
        ev.check(
            d["model_bytes"] == s["model_bytes"] + layer.PERSISTENT
            and s["model_bytes"]
            == expert + s["ple_bytes"] + s["packed_linear_bytes"] + s["other_bytes"]
            and shared == (4160 if profile == "parity-h16" else 0),
            "Inconsistent resident weight accounting",
        )
        return sizes(d["model_bytes"] + shared, expert + shared)
    if profile in INDIVIDUAL:
        total, expert = d["target_bytes"], d["expert_bytes"]
    elif profile in LAYERS + ("microscale",):
        total = d["model_bytes"]
        expert = (
            sum(m["bytes"] for m in d["matrices"])
            if profile == "microscale"
            else sum(d["matrices"])
        )
    else:
        raise ValueError("Unexpected profile")
    ev.check(
        len(d["matrices"]) == 80
        and (profile not in INDIVIDUAL or expert == sum(d["matrices"]))
        and total == layer.NON_EXPERT + layer.PERSISTENT + expert
        and (
            d["tables"] == layer.TABLES
            if profile != "microscale"
            else expert == budgets.EXPERTS // 2
        ),
        "Inconsistent W3/P4 tables",
    )
    return sizes(total + layer.TABLES, expert + layer.TABLES)


def sources(k):
    if k in ("reference", *EARLY):
        return f"lowbit/{k}", f"lowbit/{k}", f"holdout/{k}"
    if k in PARITY:
        return f"parity-model/{k}", f"parity-model/{k}", f"parity-model/answers450/{k}"
    if k == "microscale":
        return "microscale/weights", "microscale/classic", "microscale/answers"
    if k in LAYERS:
        folder = ("channel4/" if k == "channel4" else "blend4/") + k
        return folder + "/target", folder + "/classic", folder + "/answers"
    if k in INDIVIDUAL:
        folder = "expert-widths/" + k
        return folder + "/selected", folder + "/native", folder + "/selected"
    raise ValueError("Unknown source")


def outcomes(ref, d):
    x, y = ref["results"], d["results"]
    ev.check(
        len(x) == len(y) == 450
        and all(
            a["task"] == b["task"]
            and a["ids_sha256"] == b["ids_sha256"]
            and type(a["correct"]) is type(b["correct"]) is bool
            and (
                a["output_sha256"] != b["output_sha256"] or a["correct"] == b["correct"]
            )
            for a, b in zip(x, y, strict=True)
        ),
        "Mismatched 450 questions",
    )
    q = micro_check.outcomes(ref, d)
    ev.check(
        [q[k]["requests"] for k in ("kmmlu", "ko", "en")] == [250, 100, 100]
        and q["all"]["baseline"] == 306,
        "Unexpected tasks or reference",
    )
    all_tasks = q["all"]
    return {
        **{
            k: all_tasks[k]
            for k in ("same_ids", "wrong_to_correct", "correct_to_wrong", "correct")
        },
        **{k: q[k]["correct"] for k in ("kmmlu", "ko", "en")},
        "tokens": sum(a["length"] for a in y),
    }


def collect(panel=PANEL):
    def read(name):
        return ev.read(panel / (name + ".json"))

    ref = read("holdout/reference")
    rows = []
    for k in PROFILE_NAMES:
        paths = sources(k)
        data = {p: read(p) for p in dict.fromkeys(paths)}
        ev.check(
            all(
                d["profile"] == k and d["revision"] == ev.REVISION
                for d in data.values()
            ),
            "Different checkpoint or packing",
        )
        payload, scores, answers = (data[p] for p in paths)
        cost = storage(k, payload)
        rates = ev.distribution(scores["wiki"], exact=k == "reference")
        ev.check(rates["targets"] == 297047, "Missing WikiText positions")
        rows.append(
            {
                "profile": k,
                **{scope + "_bytes": cost[scope] for scope in COUNTS},
                **{
                    scope + "_bpw": 8 * cost[scope] / total
                    for scope, total in COUNTS.items()
                },
                "ppl": rates["ppl"],
                **outcomes(ref, answers),
                **{
                    tag + "_source": p + ".json"
                    for tag, p in zip(
                        ("weights", "wiki", "answers"), paths, strict=True
                    )
                },
            }
        )
    return sorted(rows, key=lambda row: (row["model_bytes"], row["profile"]))


def select(rows, scope, limit):
    if scope not in COUNTS or limit <= 0:
        raise ValueError("Specify a positive limit and a known denominator")
    return [row for row in rows if 8 * row[scope + "_bytes"] <= limit * COUNTS[scope]]


def encode(rows):
    text = StringIO()
    w = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return text.getvalue()


def table(rows):
    cells = [
        "| 가중치 | 전체 바이트 | 비전 포함 | 텍스트 | 전문가 | PPL ↓ | 원본과 같은 답 | 새 정답 | 놓친 정답 | 정답 /450 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        cells.append(
            f"| [{r['profile']}](gb10-01/{r['answers_source']}) | {r['model_bytes']:,} "
            f"| {r['model_bpw']:.6f} | {r['text_bpw']:.6f} | {r['expert_bpw']:.6f} "
            f"| {r['ppl']:.5f} | {r['same_ids']} | {r['wrong_to_correct']} "
            f"| {r['correct_to_wrong']} | {r['correct']} |"
        )
    return "\n".join(cells)


def verify(rows, write):
    raw = encode(rows)
    before = DOC.read_text()
    ev.check(
        before.count(BEGIN) == before.count(END) == 1
        and before.index(BEGIN) < before.index(END),
        "Missing budget table",
    )
    doc = (
        before.split(BEGIN)[0]
        + BEGIN
        + "\n\n"
        + table(rows)
        + "\n\n"
        + END
        + before.split(END)[1]
    )
    if write:
        TARGET.write_text(raw)
        DOC.write_text(doc)
    ev.check(
        TARGET.read_text() == raw and DOC.read_text() == doc,
        "Stale capacity or score table",
    )


def limit_arg(value):
    try:
        n = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("Invalid bits-per-weight limit") from exc
    if n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive bits-per-weight limit")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--scope", choices=COUNTS, default="model")
    p.add_argument("--limit", type=limit_arg, default=Fraction(4))
    a = p.parse_args()
    rows = collect()
    verify(rows, a.write)
    subset = select(rows, a.scope, a.limit)
    print(len(subset), "/", len(rows), "within", a.limit, a.scope, "bits per weight")
    print(table(subset))


if __name__ == "__main__":
    main()
