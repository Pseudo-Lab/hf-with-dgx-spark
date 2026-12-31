"""Compare sign patterns at fixed rates using the same matched answers."""

import argparse
import json
from pathlib import Path

import evidence as ev
import pair_model_check as model
import table_contrasts as effects

# Reuse the exact five contrasts, paired draws and simultaneous bands.
# In this study both rows have identical sizes, fit steps chosen using
# the same independent weight panel and the same physical layouts.
NAMES = {
    "scalar25": "same25",
    "scalar35": "same35",
    "pair25": "walsh25",
    "pair35": "walsh35",
}
EFFECTS = {
    "scalar_width": "same_width",
    "pair_width": "walsh_width",
    "pair_at_25": "walsh_at_25",
    "pair_at_35": "walsh_at_35",
    "interaction": "interaction",
}


def identity(d, *, crossed=False):
    meta = {
        k: d[k]
        for k in (
            "build",
            "controls",
            "fit",
            "revision",
            "sources",
            "panel",
            "inputs",
            "source",
            "capacity",
        )
    }

    if crossed:
        # Different fit identities are intended. model.audit has already
        # checked each against the selected data and its own training DAG.
        # Keep the same kernel build and all common source fingerprints.
        del meta["fit"]
        common = model.SOURCES | (model.extra("walsh128") & model.extra("cross128"))
        meta["sources"] = {k: d["sources"][k] for k in sorted(common)}
    return meta


def policies(expanded, crossed=False):
    if crossed:
        ev.check(expanded, "Crossed training uses seven-bit tags")
        return ("walsh128", "cross128"), ("2875", "3875")
    # Order is reference then Walsh. Use the same paired contrasts
    # within either rate family. No cross-budget comparison is implied.
    if expanded:
        return ("sign128", "walsh128"), ("2875", "3875")
    return ("same", "walsh"), ("25", "35")


def names(expanded, crossed=False):
    (a, b), (n, m) = policies(expanded, crossed)
    sep = "_" if expanded else ""
    return dict(
        zip(NAMES, (a + sep + n, a + sep + m, b + sep + n, b + sep + m), strict=True)
    ), dict(
        zip(
            EFFECTS,
            (a + "_width", b + "_width", b + "_at_" + n, b + "_at_" + m, "interaction"),
            strict=True,
        )
    )


def load(root, git, *, expanded=False, crossed=False):
    schemes, labels = policies(expanded, crossed)
    panels = {}
    records = {}
    for bits in (2, 3):
        old = None
        for scheme in schemes:
            folder = root / (scheme + "-model")
            d = ev.read(folder / f"model{bits}.json")
            summary = model.audit(
                d,
                model.references(root, git, bits, scheme=scheme),
                git,
                bits,
                scheme=scheme,
            )
            ev.check(
                summary == ev.read(folder / f"summary{bits}.json"),
                "Stale quality summary",
            )
            fixed = (
                identity(d, crossed=crossed),
                summary["storage"],
                summary["bootstrap"],
            )
            if old is None:
                old = fixed
            ev.check(
                old == fixed, "Changed checkpoint, panels, build, fit or layout cost"
            )
            name = scheme + ("_" if expanded else "") + labels[bits - 2]
            records[name] = d["verified"]
            panels[name] = [a["result"] for a in d["passes"][0]["answers"]]
    return panels, records


def contrast(panels, *, expanded=False, crossed=False):
    family, tests = names(expanded, crossed)
    (a_label, b_label), rates = policies(expanded, crossed)
    ev.check(set(panels) == set(family.values()), "Missing table family")
    raw = effects.audit({k: panels[v] for k, v in family.items()})
    for field in ("scores", "digests"):
        raw[field] = {family[k]: v for k, v in raw[field].items()}
    raw["effects"] = {tests[k]: v for k, v in raw["effects"].items()}
    for k in rates:
        before = panels[a_label + ("_" if expanded else "") + k]
        after = panels[b_label + ("_" if expanded else "") + k]
        contrast = raw["effects"][b_label + "_at_" + k]
        same = 0
        for a, b in zip(before, after, strict=True):
            match = a["output_sha256"] == b["output_sha256"]
            ev.check(
                (not match or a["correct"] == b["correct"])
                and (a["logits_sha256"] != b["logits_sha256"] or a == b),
                "Inconsistent matched answers",
            )
            same += match
        ev.check(contrast["same_output"] == same, "Changed output count")
    return raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=model.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--expanded", action="store_true")
    p.add_argument(
        "--crossed",
        action="store_true",
        help="Walsh versus crossed initialization at seven tag bits",
    )
    a = p.parse_args()
    if a.crossed:
        a.expanded = True
    panels, records = load(a.folder, a.git, expanded=a.expanded, crossed=a.crossed)
    result = {
        "records": records,
        **contrast(panels, expanded=a.expanded, crossed=a.crossed),
    }
    path = (
        a.folder
        / (
            "cross128-model"
            if a.crossed
            else "walsh128-model"
            if a.expanded
            else "walsh-model"
        )
        / "contrasts.json"
    )
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Different table comparisons")
    print(result["scores"], result["effects"]["interaction"]["simultaneous_pp"])


if __name__ == "__main__":
    main()
