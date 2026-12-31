"""Reconcile striped/full-model bytes, all dispatches, answer pairs and fixed timings."""

import argparse
import json
from pathlib import Path

import evidence as ev
import matrix_model_check as prior
import stripe_kernel_check as kernel

packet = prior.packet
base = packet.base
ARM = prior.ARM
OUT = ev.OUT.parent / "stripe-model"
TAGS = ("direct2", ARM)
ORDER = (*TAGS, *reversed(TAGS))
SOURCES = (
    prior.SOURCES | kernel.SOURCES | {"stripe_model_check.py", "stripe_model_run.py"}
)


def storage(plan, arm, tag):
    ev.check(tag in TAGS and arm == ARM, "Expected the 2-bit embedding")
    ref = packet.storage(plan, arm, ARM)
    n = ref["bytes"] + kernel.stripe.BYTES
    ev.check(n <= kernel.stripe.score.BUDGET, "Exceeds the three-bit budget")
    return {
        "bytes": n,
        "codes": ref["codes"],
        "scales": kernel.stripe.BYTES,
        "bpw": 8 * n / kernel.stripe.ELEMENTS,
    }


def calls(plan, arm, tag, *, grouped):
    storage(plan, arm, tag)
    if grouped:
        return ["lane_jobs", "stripe84_batch_up", "stripe84_batch_down"] * 40
    family = "stripe84_token_" if tag == ARM else "stripe84_"
    return [family + "up", family + "down"] * 40


def references(inputs, git):
    refs, controls, old, _, plan, grams, anchors = prior.references(inputs, git)
    fit, width = kernel.stripe.verify(inputs / "stripe-grid", inputs, git)
    raw, report = kernel.verify(inputs / "stripe-kernel", inputs, git)
    size = storage(plan, ARM, ARM)
    ev.check(
        width["bytes"] == size["bytes"]
        and report["expert_bytes"] == size["codes"] + size["scales"] + 80 * 2048,
        "Changed size",
    )
    return (
        refs,
        controls,
        fit,
        {"dense": raw, "levels": old["levels"]},
        plan,
        grams,
        anchors,
    )


def identities(inputs, arm):
    return packet.identities(inputs, arm) | {"dense": inputs[3]["dense"]["verified"]}


def same(rows, layers):
    expected = [r for layer in layers for r in layer["projections"]]
    ev.check(len(expected) == len(rows) == 80, "Incomplete experts")
    elapsed = 0
    for i, (r, ref) in enumerate(zip(rows, expected, strict=True)):
        ev.check(
            r["matrix"] == i
            and {k: v for k, v in r.items() if k != "load_ns"}
            == {k: v for k, v in ref.items() if k != "bf16"}
            and type(r["load_ns"]) is int
            and r["load_ns"] > 0,
            "Different expert from the dense test",
        )
        elapsed += r["load_ns"]
    return elapsed


def conversion(d, inputs):
    elapsed = same(d["matrices"], inputs[3]["dense"]["layers"])
    ev.check(
        type(d["prepare_ns"]) is int and elapsed < d["prepare_ns"],
        "Bad preparation totals",
    )
    return {
        "verified_experts_s": d["prepare_ns"] / 1e9,
        "ple_s": packet.mix.embedding(d, inputs[5], 2),
        "checked_values": packet.budgets.EXPERTS,
    }


def audit(d, inputs, arm, git):
    refs, controls, _, ctl, plan, _, _ = inputs
    ev.check(arm == ARM, "Expected striped projection")
    packet.retrieval_check.provenance(
        d, refs[0], SOURCES, git, builds=packet.search_check.BUILDS
    )
    ev.check(
        all(d["sources"][k] == v for k, v in ctl["dense"]["source"].items()),
        "The decoder changed after dense verification",
    )
    if git:
        rev = d["build"][ev.HERE.name]["kernel"]["commit"]
        ev.check(
            kernel.summarize.historical(rev, ev.HERE / kernel.DEVICE) == kernel.PTX,
            "Unexpected PTX",
        )
    sizes = {tag: storage(plan, arm, tag) for tag in TAGS}

    def spec(tag):
        return (
            sizes[tag]["bytes"],
            calls(plan, arm, tag, grouped=False),
            calls(plan, arm, tag, grouped=True),
        )

    return packet.mix.paired_report(
        d,
        refs,
        controls,
        arm,
        identities(inputs, arm),
        conversion(d, inputs),
        sizes,
        spec,
        ORDER,
        TAGS,
    )


def compare(old, new):
    for key in (
        "arm",
        "anchors",
        "controls",
        "assignment",
        "bits",
        "capacity",
        "fit",
        "panel",
        "ple_fit",
        "revision",
        "source",
        "model",
        "inputs",
    ):
        ev.check(old[key] == new[key], "Different " + key)
    for x, y in zip(old["shards"], new["shards"], strict=True):
        ev.check(
            x["source"] == y["source"] and x["packed"] == y["packed"],
            "Changed embedding",
        )
    for a, b in zip(old["matrices"], new["matrices"], strict=True):
        ev.check(
            a["input"] == b["source"] and a["canonical"] != b["words"],
            "Changed expert or stale codes",
        )

    def results(d):
        return [r["result"] for r in d["passes"][0]["answers"]]

    return base.panel.contrasts(
        {"control": {"results": results(old)}}, results(new), controls=("control",)
    )["control"]


def study(folder, inputs, git):
    new = ev.read(folder / (ARM + ".json"))
    result = audit(new, references(inputs, git), ARM, git)
    out = {
        "record": new["verified"],
        "parent": new["fit_all"],
        "dense": new["dense"],
        "model": result,
        "contrasts": {},
    }
    for label, spec in (("global", packet), ("matrix", prior)):
        old = ev.read(inputs / spec.OUT.name / (ARM + ".json"))
        spec.audit(old, spec.references(inputs, git), ARM, git)
        out["contrasts"][label] = {
            "record": old["verified"],
            "paired": compare(old, new),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    out = study(a.folder, a.inputs, a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(
            json.dumps(out, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
        )
    ev.check(ev.read(path) == out, "Stale report")
    print(
        out["model"]["rates"],
        [v["paired"]["delta_pp"] for v in out["contrasts"].values()],
    )
