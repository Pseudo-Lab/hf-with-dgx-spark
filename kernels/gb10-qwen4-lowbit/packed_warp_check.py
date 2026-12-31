"""Check the 5 × 5 Latin rotation and its reverse for layer-12 routed experts."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import median

import evidence as ev
import int8_panel_check as base
import search_check
import summarize

PROFILES = ("microscale", "ring-mid")
OUT = ev.OUT.parent / "packed-warps"
CONFIGS = (0, 1, 2, 4, 8)
COPIES = (4, 8, 16, 32, 128, 50, 101)
# The last two cases use seeded top-8 draws at width 50 and 128.
RANDOM = {
    50: "8399e26cc70cc9c7412806dc69d0b0f4603183b868d54be6bc98b34de48502da",
    101: "4c0fb426240f47d12f9c69fc0062f1168e5b4ee63d4cef1f23ff8d7451ab1999",
}
FIRST = tuple(n for j in range(5) for n in CONFIGS[j:] + CONFIGS[:j])
ORDER = FIRST + FIRST[::-1]


def times(rows):
    groups = {n: [] for n in CONFIGS}
    for (n, ms), expected in zip(rows, ORDER, strict=True):
        ev.check(
            type(n) is int
            and n == expected
            and type(ms) is float
            and ev.finite(ms)
            and ms > 0,
            "Bad order or timing",
        )
        groups[n].append(ms * 1000 / base.REPLAYS)
    return {
        str(n): {
            "us": median(t),
            "first_us": median(t[:5]),
            "reverse_us": median(t[5:]),
            "wins_over_8row": sum(a < b for a, b in zip(t, groups[0], strict=True)),
        }
        for n, t in groups.items()
    }


def audit(d, prior, profile, inputs, *, git=False):
    for item in (d, prior):
        ev.check(
            item["verified"]
            == ev.fingerprint({k: v for k, v in item.items() if k != "verified"}),
            "Changed measurement",
        )
    driver = ev.HERE / "packed_warp_run.py"
    ev.check(
        d["driver"] == hashlib.sha256(driver.read_bytes()).hexdigest()
        and prior["profile"] == profile
        and prior["revision"] == ev.REVISION
        and d["prior"] == prior["verified"],
        "Wrong panel or driver",
    )
    build = d["build"]
    rev = build[ev.HERE.name]["kernel"]["commit"]
    ev.check(
        re.fullmatch("[0-9a-f]{40}", rev)
        and set(build) == {p.name for p in search_check.BUILDS}
        and all(
            row["kernel"] == {"dirty": False, "commit": rev}
            and row["kernel-builder"]["dirty"] is False
            and row["kernel-builder"] == prior["build"][name]["kernel-builder"]
            for name, row in build.items()
        ),
        "Bad builds",
    )
    if git:
        for p in search_check.BUILDS:
            ev.sha(summarize.historical(rev, p / "build.toml"))
    base.fanout(prior["fanout"])
    refs = {(r["part"], r["copies"]): r for r in prior["fanout"]}
    keys = ((part, copies) for part in ("up", "down") for copies in COPIES)
    summary = {}
    for (part, copies), r in zip(keys, d["sweeps"], strict=True):
        slots = 400 if copies == 50 else 1024
        for s in ("input", "labels"):
            ev.sha(r[s])
        ev.check(
            (r["part"], r["copies"], r["profile"], r["slots"])
            == (part, copies, profile, slots),
            "Wrong shape",
        )
        ev.sha(r["outputs"][0])
        ev.check(r["outputs"] == [r["outputs"][0]] * 5, "Changed output bits")
        ev.check(
            r["input"] == inputs.setdefault((part, slots), r["input"]), "Changed input"
        )
        if copies in RANDOM:
            ev.check(r["labels"] == RANDOM[copies], "Changed random routing")
            key = f"{part}-random-{slots // 8}"
        else:
            old = refs[part, copies]
            ev.check(
                r["labels"] == old["router"]
                and r["input"] == old["input"]
                and r["outputs"][0] == old["output"]["8"],
                "Changed control",
            )
            key = f"{part}-{copies}"
        summary[key] = times(r["times"])
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="?", default=OUT)
    ap.add_argument("--panel", type=Path, default=ev.OUT.parent)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--git", action="store_true")
    args = ap.parse_args()
    out = {}
    inputs = {}
    builds = []
    for profile in PROFILES:
        src = profile + ".json"
        d = ev.read(args.folder / src)
        builds.append(d["build"])
        prior = ev.read(args.panel / "packed-tiles" / src)
        out[profile] = audit(d, prior, profile, inputs, git=args.git)
    ev.check(builds[0] == builds[1], "Mixed builds")
    dst = args.folder / "summary.json"
    if args.write:
        dst.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(dst) == out, "Stale warp summary")
    print("Checked 28 matched inputs, 140 output digests and 1,400 timing groups")


if __name__ == "__main__":
    main()
