"""Run both routes against identical two-bank weights and compare answer pairs."""

import argparse
import json
from pathlib import Path

import evidence as ev
import quint_kernel_check as kernel
import stripe_model_check as stripe

prior = stripe.prior
packet = stripe.packet
base = stripe.base
ARM = stripe.ARM
OUT = ev.OUT.parent / "dual-model"
TAGS = ("packed2", ARM)
ORDER = (*TAGS, *reversed(TAGS))
SOURCES = (
    stripe.SOURCES
    | kernel.PROFILE.sources
    | {"dual_model_check.py", "dual_model_run.py"}
)
same = stripe.same
conversion = stripe.conversion


def select(summary):
    # The decode workload has exactly one live position. Choose a
    # static pair of warp counts before loading any generation results.
    scores = summary["sum_layer_medians_us"]["1"]
    candidates = kernel.NAMES[1:]
    ev.check(
        all(ev.finite(scores[k]) and scores[k] > 0 for k in candidates),
        "Invalid timing",
    )
    best = min(candidates, key=lambda k: (scores[k], k))
    return kernel.PROFILE.warps[best]


def identities(inputs, arm):
    return stripe.identities(inputs, arm) | {"token_warps": inputs[3]["token_warps"]}


SAVED = 80 * (2048 - kernel.PROFILE.table_bytes)


def storage(plan, arm, tag):
    ev.check(tag in TAGS, "Unexpected decoder")
    ref = stripe.storage(plan, arm, ARM)
    n = ref["bytes"] - SAVED
    return ref | {"bytes": n, "bpw": 8 * n / kernel.core.stripe.ELEMENTS}


def calls(plan, arm, tag, *, grouped):
    storage(plan, arm, tag)
    family = "quint84" if tag == ARM else "dual84"
    return [
        k.replace("stripe84", family)
        for k in stripe.calls(plan, arm, ARM, grouped=grouped)
    ]


def references(inputs, git):
    refs, controls, _, _, plan, grams, anchors = prior.references(inputs, git)
    fit, width = kernel.dual.dual.verify(inputs / "dual-grid", inputs, git)
    raw, report = kernel.verify(inputs / "quint-kernel", inputs, git)
    size = storage(plan, ARM, ARM)
    ev.check(
        width["full"]["bytes"] - SAVED == size["bytes"]
        and report["expert_bytes"]
        == size["codes"] + size["scales"] + 80 * kernel.PROFILE.table_bytes,
        "Changed code, scale or lookup size",
    )
    return (
        refs,
        controls,
        fit,
        {"dense": raw, "levels": fit["levels"], "token_warps": select(report)},
        plan,
        grams,
        anchors,
    )


def audit(d, inputs, arm, git):
    refs, controls, _, ctl, plan, _, _ = inputs
    ev.check(arm == ARM, "Expected dual projection")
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
            kernel.core.summarize.historical(rev, ev.HERE / kernel.core.DEVICE)
            == kernel.PROFILE.ptx,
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
    for x, y in zip(old["matrices"], new["matrices"], strict=True):
        ev.check(
            all(x[k] == y[k] for k in ("source", "matrix", "scales"))
            and x["bytes"] - y["bytes"] == 2048 - kernel.PROFILE.table_bytes
            and all(x[k] != y[k] for k in ("packed", "words", "table")),
            "Unexpected stripe control",
        )
    # The global and matrix controls use the earlier field names.
    control = dict(
        old,
        matrices=[
            {"input": x["source"], "canonical": x["words"]} for x in old["matrices"]
        ],
    )
    return stripe.compare(control, new)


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
    for label, spec in (("global", packet), ("matrix", prior), ("stripe", stripe)):
        old = ev.read(inputs / spec.OUT.name / (ARM + ".json"))
        spec.audit(old, spec.references(inputs, git), ARM, git)
        out["contrasts"][label] = {
            "record": old["verified"],
            "paired": (compare if spec is stripe else stripe.compare)(old, new),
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
