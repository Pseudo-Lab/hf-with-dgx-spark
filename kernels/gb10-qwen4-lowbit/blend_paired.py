"""Pair exact Qwen4 response records and paired WikiText blocks across mixed layouts.

Only audit pre-existing model runs. Report the moving-block resampling of corpus
loss, and stratified question-level draws of accuracy and correct answers/minute.
Keep the first-logit margin check separate from unrestricted, parsed answers.
"""

import argparse
import json
from pathlib import Path

import answer_effects as effects
import answer_time
import blend_check as blend
import evidence as ev
import h16_margins as margins
import paired
import quant_compare as quant
import w3_compare

LAYOUTS = ("spread4", "blend4", "channel4")
BASES = ("attn-proj", "ring-mid", "microscale")


def comparisons(layouts):
    ev.check(layouts in (LAYOUTS[:2], LAYOUTS), "Unknown four-bit layouts")
    return (
        ("reference", "attn-proj"),
        *((a, b) for i, b in enumerate(layouts) for a in (*BASES, *layouts[:i])),
    )


def collect(panel, mixed, layouts, git):
    refs = blend.references(panel, git)
    sources = blend.peer.reference_times(refs["original"], panel / "lowbit", panel, git)
    sources["ring-mid"] = refs["w3_labels"]["results"], refs["w3"]["timed"]
    sources["microscale"] = refs["p4_labels"]["results"], refs["p4_labels"]["timed"]
    classic = {
        "attn-proj": refs["ref"],
        "ring-mid": refs["w3_control"],
        "microscale": refs["p4_control"],
    }
    for name in layouts:
        folder = mixed / ("channel4" if name == "channel4" else "blend4")
        w = ev.read(folder / "weights.json")
        plans = blend.weights(w, refs, git=git)
        ev.check(name in plans, "Missing mixed weight plan")
        target, c, d = [
            ev.read(folder / name / (step + ".json"))
            for step in ("target", "classic", "answers")
        ]
        blend.target(target, refs, w, name, git=git)
        blend.classic(c, refs, w, target, name, git=git)
        blend.answers(d, refs, w, target, c, name, git=git)
        classic[name] = c
        sources[name] = d["results"], d["timed"]
    series = {}
    for name, (rows, clocks) in sources.items():
        answer_time.response.match(clocks, rows)
        series[name] = rows, [c["total_ns"] / 1e6 for c in clocks]
    return series, {k: v["wiki"] for k, v in classic.items()}


def restricted(rows):
    """Read four scores, without inferring a free-generation token from them."""
    first = [
        {
            "subject": r["subject"],
            "row": r["row"],
            "ids_sha256": r["ids_sha256"],
            "scores": r["option_logits"],
            "choice": effects.rank(r)[0],
            "choice_correct": r["choice"],
        }
        for r in rows
    ]
    return first, rows


def breakdown(left, right):
    groups = {}
    for task in ("kmmlu", "ko", "en"):
        a, b = ([r for r in rows if r["task"] == task] for rows in (left, right))
        groups[task] = effects.compare(a, b)
        if task == "kmmlu":
            groups["margins"] = margins.analyze(restricted(a), restricted(b))
    return groups


def corpus(left, right):
    ev.check(left["ids_sha256"] == right["ids_sha256"], "Mismatched corpus")
    a, b = left["blocks"], right["blocks"]
    return quant.loss_change(a, b)


def assess(series, wiki, layouts, repeats=paired.REPEATS):
    pairs = comparisons(layouts)
    names = {k: k for k in ("reference", *BASES, *layouts)}
    ev.check(wiki.keys() == names.keys() - {"reference"}, "Wrong WikiText coverage")
    data = w3_compare.assess(series, repeats, names=names, pairs=pairs)
    data["wiki_repeats"] = quant.REPEATS
    data["wiki_window"] = quant.WINDOW
    data["wiki_seed"] = quant.SEED
    for row in data["pairs"][1:]:
        x, y = row["before"], row["after"]
        detail = breakdown(series[x][0], series[y][0])
        for k, target in (
            ("same_output", "matches"),
            ("gained", "gained"),
            ("lost", "lost"),
        ):
            ev.check(
                sum(detail[t][k] for t in ("kmmlu", "ko", "en")) == row[target],
                "Inconsistent grades",
            )
        row["questions"] = detail
        row["wiki"] = corpus(wiki[x], wiki[y])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=blend.OUT.parent)
    parser.add_argument("--mixed", type=Path)
    parser.add_argument("--channels", action="store_true")
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    layouts = LAYOUTS if args.channels else LAYOUTS[:2]
    mixed = args.mixed or args.inputs
    data = assess(*collect(args.inputs, mixed, layouts, args.git), layouts)
    raw = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    target = mixed / ("channel4" if args.channels else "blend4") / "paired.json"
    if args.write:
        target.write_bytes(raw)
    ev.check(target.read_bytes() == raw, "Stale mixed-layout contrasts")
    print(len(data["pairs"]) - 1, "contrasts,", data["clusters"], "question clusters")


if __name__ == "__main__":
    main()
