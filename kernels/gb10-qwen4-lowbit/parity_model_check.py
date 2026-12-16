"""Offline crossover and quality audit for a paired Qwen4 H16 conversion."""

import argparse
import csv
import io
import json
from pathlib import Path

import budgets
import evidence as ev
import footprint
import parity_inventory as inv
import plans
import quant_compare as qc
import summarize

OUT = ev.OUT.parent / "parity-model"
PEERS = ("hybrid", "channel-4")
MEASURED = (*PEERS, *inv.NAMES)


def checked_profiles(folder, records, git):
    raw = ev.read(records / "reference.json")
    base = ev.validate(raw, raw)
    summarize.sources(raw, git)
    original = ev.read(records / "lossless-plus.json")
    natural = ev.read(records / "lossless-plus-answers.json")
    ev.validate(original, raw)
    ev.continuations(natural, original, natural)
    summarize.sources(original, git)
    summarize.sources(natural, git, answers=True)
    models = {}
    stats = {}
    outputs = {}
    for name in MEASURED:
        root = folder if name in inv.NAMES else records
        run = ev.read(root / (name + ".json"))
        answers = ev.read(root / (name + "-answers.json"))
        ev.check(
            run["profile"] == name
            and (run["options"], run["storage"]) == plans.layout(name, records),
            "Unexpected weight plan",
        )
        m = ev.validate(run, raw)
        m.update(summarize.compare(m, base, run, raw))
        m["quality"]["leading"] = ev.continuations(answers, run, natural)
        summarize.sources(run, git)
        summarize.sources(answers, git, answers=True)
        stats[name] = m
        outputs[name] = answers["answers"]
        models[name] = run
    a, b = (models[k] for k in inv.NAMES)
    ev.check(
        a["build"] == b["build"]
        and a["sources"] == b["sources"]
        and len({v["kernel"]["commit"] for v in a["build"].values()}) == 1
        and a["weights"] == b["weights"]
        and a["interleaved"] == b["interleaved"]
        and a["cache"]["bytes"] > a["model_bytes"]
        and b["cache"]["bytes"] > b["model_bytes"],
        "Unmatched builds or incomplete weight comparisons",
    )
    return models, stats, outputs, raw, natural["answers"]


def compare(models, stats, outputs, raw, baseline):
    # Include the storage of the shared lookup tables.
    layouts = {
        name: qc.layout(name, model, stats[name]) for name, model in models.items()
    }
    contrasts = {}
    for name in (inv.BASE, *PEERS):
        a, b = models[name], models[inv.CODED]
        entry = qc.compare(a, b, outputs[name], outputs[inv.CODED])
        ev.check(
            entry["same_widths_control"] == (name == inv.BASE),
            "Different control width",
        )
        contrasts[name] = entry
    rows = table(models, stats, raw, baseline, layouts, MEASURED)
    ev.check(
        contrasts[inv.BASE]["changed_layer_pairs"] == 0
        and contrasts[inv.BASE]["model_bytes_delta"] == 12 * budgets.EXPERTS // 128,
        "Different base",
    )
    return rows, {
        "controls": contrasts,
        "layouts": layouts,
        "resampling": {"repeats": qc.REPEATS, "window": qc.WINDOW, "seed": qc.SEED},
    }


def table(models, stats, raw, baseline, layouts, names):
    initial = ev.validate(raw, raw)
    initial["quality"]["leading"] = {
        "correct": sum(item["correct"] for item in baseline)
    }
    rows = []
    for key in ("reference", *names):
        m = initial if key == "reference" else stats[key]
        q = m["quality"]
        info = layouts.get(key, {})
        run = raw if key == "reference" else models[key]
        size = run["model_bytes"] - 280 + run.get("storage", {}).get("shared_bytes", 0)
        row = {
            "name": key,
            "model_bytes": size,
            "model_bpw": 8 * size / budgets.PARAMETERS,
            "text_bpw": 8 * (size - 2 * footprint.VISION) / footprint.TEXT,
            "expert_bpw": info.get("resident_expert_bpw", info.get("expert_bpw", 16)),
            "peak_gib": run["timing"]["peak"] / (1 << 30),
            "load_peak_gib": run.get("load_peak", 0) / (1 << 30)
            if "load_peak" in run
            else None,
            "ppl": m["wiki"]["ppl"],
            "targets": m["wiki"]["targets"],
            "argmax_agreement": m["wiki"]["agreement"],
            "kl": m["wiki"]["mean_kl"],
            "first": q["kmmlu"]["correct"],
            "restricted": q["choice"]["correct"],
            "leading": q["leading"]["correct"],
            "json": q["json"]["correct"],
        }
        for prompt in ev.CASES:
            timed = m["timing"][prompt]["128"]
            row[prompt + "_ttft_ms"] = timed["ttft_ms"]["median"]
            row[prompt + "_decode"] = timed["decode_tok_s"]["median"]
            row[prompt + "_forced"] = (
                m["forced"][prompt]["128"]["decode_tok_s"]["median"]
                if key != "reference"
                else None
            )
        rows.append(row)
    return rows


def report(folder, records, *, git, private=None, write=False):
    values = checked_profiles(folder, records, git)
    models = values[0]
    payload = folder / "payload.json"
    if private is not None:
        scan = inv.audit(private, models)
        if write:
            payload.write_text(json.dumps(scan, indent=2) + "\n")
        ev.check(ev.read(payload) == scan, "Changed private cache")
    inv.validate(ev.read(payload), models)
    rows, detail = compare(*values)
    return save(folder, rows, detail, write)


def save(folder, rows, detail, write):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    for name, body in (
        ("summary.csv", out.getvalue()),
        ("comparisons.json", json.dumps(detail, allow_nan=False, indent=2) + "\n"),
    ):
        file = folder / name
        if write:
            file.write_text(body)
        ev.check(file.read_bytes() == body.encode(), "Stale parity report " + name)
    return out.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--private", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    print(
        report(a.folder, a.records, git=a.git, private=a.private, write=a.write), end=""
    )
