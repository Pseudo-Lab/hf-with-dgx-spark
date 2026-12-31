"""Compare W3 Rust against GSQ-RCO on both panels without conflating their timers."""

import argparse
import json
from pathlib import Path

import evidence as ev
import gsq_check as gsq
import gsq_inventory as inventory
import public_panel as public
import w3_compare as comparison
import w3_compare_chart as chart
import w3_public_check as check

TARGET = "ring-rust"
NAMES = {
    "reference": "Transformers BF16",
    "attn-proj": "KREW 무손실",
    "ring-mid": "KREW W3 Triton",
    TARGET: "KREW W3 Rust",
    "parity-h16": "KREW W3 H16",
    **{k: comparison.NAMES[k] for k in comparison.paired.PEERS},
    "iq2-s-plain": "GSQ IQ2_S",
    "iq2-s": "GSQ IQ2_S + MTP",
    "iq3-xxs": "GSQ IQ3_XXS + MTP",
    "q3-k": "GSQ Q3_K + MTP",
}
EXTERNAL = (*comparison.paired.PEERS, *gsq.MODES)
PAIRS = (
    ("reference", "attn-proj"),
    *((k, TARGET) for k in ("attn-proj", "ring-mid", "parity-h16", *EXTERNAL)),
    ("iq2-s-plain", "iq2-s"),
)


def rust(panel, series, git):
    # All the verified generated sequences and proposal decisions are
    # identical to the old W3 implementation. Charge the new wall times.
    audit = comparison.audit
    base = ev.read(panel / "holdout/reference.json")
    control, labels = audit.paired_control(
        panel / "parity-model", "ring-mid", panel / "lowbit", base, git
    )
    prior = ev.read(panel / "h16-answers/ring-mid.json")
    data = ev.read(panel / "w3-mma/ring-mid.json")
    audit.audit(data, control, labels, git=git, rust_w3=True)
    ev.check(
        labels["results"] == series["ring-mid"][0]
        and data["full"] == prior["full"]
        and prior["source_matrices"] == data["source_matrices"],
        "Different W3 control or logits",
    )
    comparison.answer_time.response.match(data["timed"], labels["results"])
    return labels["results"], [r["total_ns"] / 1e6 for r in data["timed"]]


def panel_rates(stock, runs):
    summaries = {}
    samples = {}
    ev.check(runs.keys() == {TARGET, "ring-mid", *EXTERNAL}, "Missing public run")
    for k, records in runs.items():
        ev.check(
            len(records) == (2 if k in ("ring-mid", TARGET) else 1),
            "Different repeat count",
        )
        samples[k], summaries[k] = public.scores(stock, records, vllm=k == "vllm-7")
    ratios = {}
    for k in ("ring-mid", *EXTERNAL):
        x, y = samples[k], samples[TARGET]
        other = public.other_eight(x, y, public.rate)
        ratios[k] = {
            **public.contrasts(y, x),
            "other_eight_ratio": other[2],
            "faster_other_eight": other[3],
        }
    return {"rates": summaries, "rust_over_row": ratios}


def assemble(panel, git):
    run = ev.read(panel / "w3-mma/public.json")
    ctrl = check.controls(panel, panel / "lowbit", git)
    raw = check.verify(run, *ctrl, git)
    ev.check(
        raw == ev.read(panel / "w3-mma/public-summary.json"), "Stale public summary"
    )
    stock = ctrl[-1]["public"]
    runs = {
        k: [v["public"] for v in run["runs"] if v["method"] == m]
        for k, m in ((TARGET, "C"), ("ring-mid", "D"))
    }
    for key in comparison.paired.PEERS:
        runs[key] = [ev.read(panel / "community" / (key + ".json"))["public"]]
    series = comparison.collect(panel, panel / "h16-answers", git=git)
    series[TARGET] = rust(panel, series, git)
    folder = panel / "gsq"
    ledger = (folder / "tensors.csv").read_bytes().decode()
    ev.check(
        inventory.calculate(ledger, panel).encode()
        == (folder / "sizes.csv").read_bytes(),
        "Check the storage table first",
    )
    controls = gsq.controls(panel, git)
    for key in gsq.MODES:
        study = ev.read(folder / (key + ".json"))
        gsq.audit(study, key, *controls, git=git)
        rows = study["graded"]["results"]
        series[key] = rows, [s["total_ms"] for s in rows]
        runs[key] = [study["public"]]
    speed = panel_rates(stock, runs)
    ev.check(
        speed["rates"][TARGET] == raw["rust"]
        and speed["rates"]["ring-mid"] == raw["triton"],
        "Different pooled W3 public runs",
    )
    return {
        "public": speed,
        "answers": comparison.assess(series, names=NAMES, pairs=PAIRS),
    }


def report(panel, *, git, write):
    data = assemble(panel, git)
    for name, body in (
        ("peers.json", json.dumps(data, indent=2, allow_nan=False) + "\n"),
        ("peers.svg", chart.render(data["answers"]["rates"], NAMES, extended=True)),
    ):
        path = panel / "gsq" / name
        if write:
            path.write_text(body, encoding="utf-8")
        ev.check(path.read_bytes() == body.encode(), "Stale comparison " + name)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", default=ev.OUT.parent, type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = report(a.panel, git=a.git, write=a.write)
    print(
        "Verified",
        len(result["answers"]["rates"]),
        "answer panels and",
        len(result["public"]["rates"]),
        "public speed panels",
    )
