"""Audit a fixed reconstruction choice in two full answer passes and an ABBA replay."""

import argparse
import json
from pathlib import Path

import dual_model_check as dual
import evidence as ev
import quint_trace_check as trace

base = dual.base
ARM = dual.ARM
TAGS = ("token", "pair8")
WARPS = (4, 8)
ORDER = (*TAGS, *reversed(TAGS))
OUT = ev.OUT.parent / "pair8-model"
SOURCES = (
    dual.SOURCES
    | trace.PROFILE.sources
    | {"pair8_model_check.py", "pair8_model_run.py"}
)


def storage(plan, arm, tag):
    ev.check(tag in TAGS and arm == ARM, "Wrong reconstruction policy")
    return dual.storage(plan, arm, ARM)


def calls(plan, arm, tag, *, grouped):
    storage(plan, arm, tag)
    base_calls = dual.calls(plan, arm, ARM, grouped=grouped)
    if grouped:
        return base_calls
    return [k.replace("_token_", f"_{tag}_") for k in base_calls]


def references(inputs, git):
    refs, controls, fit, source, plan, grams, anchors = dual.references(inputs, git)
    summary = trace.verify(inputs / trace.OUT.name, inputs, git)
    record = ev.read(inputs / trace.OUT.name / "measure.json")
    ev.check(
        all(record["warps"][k] == list(WARPS) for k in ("q48", "q48_pair8"))
        and summary["routes"] == trace.SHA
        and record["parent"] == source["dense"]["verified"],
        "Changed trace or upstream weights",
    )
    source = source | {"token_warps": list(WARPS), "trace": record}
    return refs, controls, fit, source, plan, grams, anchors


def identities(inputs, arm):
    return dual.identities(inputs, arm) | {
        "matched_trace": inputs[3]["trace"]["verified"]
    }


def matching(source, trace_source):
    ev.check(
        all(source.get(k) == v for k, v in trace_source.items()),
        "The route replay and full model used different kernels",
    )


def audit(d, inputs, arm, git):
    refs, controls, _, ctl, plan, _, _ = inputs
    ev.check(arm == ARM and d["arm"] == ARM, "Expected two-bit PLE")
    dual.packet.retrieval_check.provenance(
        d, refs[0], SOURCES, git, builds=dual.packet.search_check.BUILDS
    )
    matching(d["sources"], ctl["trace"]["source"])
    if git:
        rev = d["build"][ev.HERE.name]["kernel"]["commit"]
        core = dual.kernel.core
        ev.check(
            core.summarize.historical(rev, ev.HERE / core.DEVICE) == trace.PROFILE.ptx,
            "Wrong pair8 kernel",
        )
    sizes = {tag: storage(plan, arm, tag) for tag in TAGS}

    def route(tag):
        return (
            sizes[tag]["bytes"],
            calls(plan, arm, tag, grouped=False),
            calls(plan, arm, tag, grouped=True),
        )

    return dual.packet.mix.paired_report(
        d,
        refs,
        controls,
        arm,
        identities(inputs, arm),
        dual.conversion(d, inputs),
        sizes,
        route,
        ORDER,
        TAGS,
    )


def unchanged(reference, candidate):
    for k in ("proof", "tokens", "fp32_logits", "cache_values", "quality", "panel"):
        ev.check(reference[k] == candidate[k], "Different answer set or traces")
    ev.check(
        reference["storage"][ARM]
        == candidate["storage"][TAGS[0]]
        == candidate["storage"][TAGS[1]],
        "Different weight budget",
    )


def study(folder, inputs, git):
    d = ev.read(folder / (ARM + ".json"))
    current = references(inputs, git)
    result = audit(d, current, ARM, git)
    prior = ev.read(inputs / dual.OUT.name / (ARM + ".json"))
    old = dual.audit(prior, dual.references(inputs, git), ARM, git)
    unchanged(old, result)
    ev.check(
        prior["dense"] == d["dense"] and prior["fit_all"] == d["fit_all"],
        "Different fitted experts",
    )
    return {
        "record": d["verified"],
        "earlier": prior["verified"],
        "trace": d["matched_trace"],
        "model": result,
    }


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
        with path.open("x") as f:
            json.dump(out, f, indent=2, allow_nan=False)
            f.write("\n")
    ev.check(out == ev.read(path), "Stale comparison")
    print(out["model"]["rates"], out["model"]["proof"])
