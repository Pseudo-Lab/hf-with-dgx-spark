"""Rebuild four byte-bounded, data-free plans from recorded weight statistics."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import blend_plan as budget
import evidence as ev
import spectral_plan as plan
import summarize

RAW = ev.OUT.parent / "channel4/weights.json"
SHA = "25047ff803cf0b8c0eb9aeeba2d7d44595a305931b3d3543d10541a5bfd9e0ca"
OUT = ev.OUT.parent / "spectral"
SOURCES = {
    "spectral_run.py",
    "spectral_check.py",
    "spectral_plan.py",
    "blend_plan.py",
    "budgets.py",
}


def original(path):
    data = path.read_bytes()
    ev.check(
        hashlib.sha256(data).hexdigest() == SHA, "Changed original checkpoint evidence"
    )
    return json.loads(data)


def changed(a, b):
    return sum(
        x != y
        for p, q in zip(budget.widths(a), budget.widths(b), strict=True)
        for x, y in zip(p, q, strict=True)
    )


def compare(mask, rows, base, main):
    pairs = budget.widths(mask)
    info = budget.footprint(mask)
    ev.check(info["resident_bytes"] <= plan.LIMIT, "Over budget")
    angular = budget.channel_summary(rows, mask)
    return {
        "mask": mask,
        "bytes": info["resident_bytes"],
        "bpw": info["model_bpw"],
        "w3": [sum(p[j] == 3 for p in pairs) for j in (0, 1)],
        "vs_channel": changed(mask, base),
        "vs_primary": changed(mask, main),
        "joint": sum(
            item[s] for row, s in zip(rows, mask, strict=True) for item in row["scores"]
        ),
        "tail_loss": angular["loss"],
        "mean_cosine": angular["mean_cosine"],
        "tail_cosine": angular["tail_cosine"],
    }


def audit(data, raw, git):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Changed spectrum record",
    )
    ev.check(
        data["model"] == "Qwen/Qwen4-35B-A3B"
        and data["revision"] == ev.REVISION
        and data["settings"] == plan.SETTINGS
        and data["channel_sha256"] == SHA
        and set(data["sources"]) == SOURCES
        and re.fullmatch("[a-f0-9]{40}", data["commit"])
        and len(data["layers"]) == 40
        and ev.finite(data["seconds"])
        and data["seconds"] > 0
        and type(data["workers"]) is int
        and 1 <= data["workers"] <= 32,
        "Missing matrices or changed setup",
    )
    for name, sha in data["sources"].items():
        ev.sha(sha)
        if git:
            ev.check(
                summarize.historical(data["commit"], ev.HERE / name) == sha,
                "Different spectral script " + name,
            )
    for i, row in enumerate(data["layers"]):
        ev.check(
            row["layer"] == i and row["original"] == raw["rows"][i]["original"],
            "Different directed expert weights",
        )
    chosen = plan.schedule([r["stats"] for r in data["layers"]])
    ev.check(chosen == data["plans"], "Changed spectral allocation")
    base = raw["plans"]["channel4"]["mask"]
    main = chosen[plan.PRIMARY]["mask"]
    ev.check(
        budget.footprint(base)["resident_bytes"] == plan.LIMIT, "Changed Channel4 size"
    )
    return {
        name: compare(mask, raw["rows"], base, main)
        for name, mask in {
            "channel4": base,
            **{k: v["mask"] for k, v in chosen.items()},
        }.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--channel", type=Path, default=RAW)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    d = ev.read(a.folder / "weights.json")
    out = audit(d, original(a.channel), a.git)
    dest = a.folder / "summary.json"
    raw = json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.write:
        dest.write_text(raw)
    ev.check(dest.read_text() == raw, "Stale table")
    for name, v in out.items():
        print(name, v["w3"], v["bytes"], v["vs_primary"], v["vs_channel"])


if __name__ == "__main__":
    main()
