"""Do signed Walsh tables buy better answers at a fixed number of expert bits?"""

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


def identity(d):
    return {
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


def load(root, git):
    panels = {}
    records = {}
    for bits in (2, 3):
        old = None
        for scheme in ("same", "walsh"):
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
            fixed = (identity(d), summary["storage"], summary["bootstrap"])
            if old is None:
                old = fixed
            ev.check(
                old == fixed, "Changed checkpoint, panels, build, fit or layout cost"
            )
            name = scheme + str(bits) + "5"
            records[name] = d["verified"]
            panels[name] = [a["result"] for a in d["passes"][0]["answers"]]
    return panels, records


def contrast(panels):
    ev.check(set(panels) == set(NAMES.values()), "Missing table family")
    raw = effects.audit({k: panels[v] for k, v in NAMES.items()})
    for field in ("scores", "digests"):
        raw[field] = {NAMES[k]: v for k, v in raw[field].items()}
    raw["effects"] = {EFFECTS[k]: v for k, v in raw["effects"].items()}
    for k in ("25", "35"):
        before = panels["same" + k]
        after = panels["walsh" + k]
        contrast = raw["effects"]["walsh_at_" + k]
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
    a = p.parse_args()
    panels, records = load(a.folder, a.git)
    result = {"records": records, **contrast(panels)}
    path = a.folder / "walsh-model" / "contrasts.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Different table comparisons")
    print(result["scores"], result["effects"]["interaction"]["simultaneous_pp"])


if __name__ == "__main__":
    main()
