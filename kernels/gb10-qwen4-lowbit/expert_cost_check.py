"""Reconcile kernel calls with the actual MTP trajectory for each precision map."""

import argparse
import csv
import io
import re
from pathlib import Path

import evidence as ev
import expert_cache_check as cache
import kernel_time_check as base

BUILD = "c4034433b5065ceea64e4cb54702f40a6e501933"
PROFILES = ("channel4", *cache.model.PROFILES)
OUT = ev.OUT.parent / "expert-cost"
SOURCES = set(base.SOURCES) | {
    "expert_cost.py",
    "expert_cost_check.py",
    "draft_public_check.py",
    "compact_mtp_check.py",
    "expert_cache_check.py",
    "expert_model_check.py",
}


def policy():
    return {
        "settings": cache.public.common.settings("channel4", "rust"),
        "draft": cache.public.config("B"),
        "depth": 7,
        "projection_bits": [8, 4],
        "capacity": 2048,
    }


def environment(env, ref, git):
    base.environment(env, ref, git, sources=SOURCES, kernel_rev=BUILD)


def reference(folder, profile, git):
    refs = cache.model.references(folder, git)
    if profile == "channel4":
        src = folder / "channel4" / profile
        c = ev.read(src / "classic.json")
        sha = ev.read(src / "target.json")["cache"]
    else:
        ev.check(profile in PROFILES, "Unexpected profile")
        c = cache.target(refs, folder / "expert-widths", profile, git)
        raw = ev.read(folder / "expert-cache" / profile / "reload.json")
        cache.verify(raw, refs, profile, "reload", c, cache.stock(folder), git)
        sha = raw["cache"]
    ev.sha(sha)
    return refs["ref"], c, sha


def classify(name):
    if re.fullmatch("(mixed|p4|w3)_(up|down)", name):
        return name
    if name.startswith("sq_2048_"):
        return "joint"
    if name.startswith(("sq_4096_", "project8_k2048_d")) or name == "_product":
        return "attention_linear"
    if name.startswith("project4_k2048_d") or name == "_project":
        return "head"
    if name in ("_hcproj", "delta_ab", "_single"):
        return name
    return "other"


def coverage(counts, steps, profile):
    # These counts are fixed by the three stored allocation plans. A
    # plausible total can hide an incorrect per-projection dispatch.
    pairs = {
        "channel4": ((11, 29, 0), (0, 40, 0)),
        "expert4": ((0, 0, 40), (0, 3, 37)),
        "expert35": ((9, 0, 31), (0, 0, 40)),
    }[profile]
    for side, expected in zip(("up", "down"), pairs, strict=True):
        for kind, n in zip(("w3", "p4", "mixed"), expected, strict=True):
            ev.check(
                counts[kind + "_" + side] == n * steps,
                "Incorrect " + kind + " " + side + " projection count",
            )
    ev.check(counts["delta_ab"] == 30 * steps, "Incomplete linear attention")


def validate(d, profile, source, git):
    ref, ctrl, sha = source
    environment(d["env"], ref, git)
    ev.check(
        profile in PROFILES
        and d["profile"] == profile
        and d["policy"] == policy()
        and d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"})
        and d["cache"] == sha
        and d["timing"]["trace"] == ev.fingerprint(ctrl["traces"])
        and d["timing"]["cases"].keys() == ctrl["traces"].keys() == {"short", "code"},
        "Wrong profiling controls",
    )
    rows = []
    for case in ("short", "code"):
        rec = d["timing"]["cases"][case]
        ids = ctrl["traces"][case]["output"]
        sizes = base.trajectory(rec["decisions"], True)
        for phase in ("prefill", "decode"):
            steps = sizes.total() if phase == "decode" else 1
            counts, groups = base.counters(rec[phase], rec["decisions"], ids, classify)
            if phase == "decode":
                coverage(counts, steps, profile)
            for family, ns in groups.most_common():
                rows.append(
                    {
                        "profile": profile,
                        "case": case,
                        "phase": phase,
                        "target_steps": steps,
                        "total_calls": counts.total(),
                        "total_ns": groups.total(),
                        "family": family,
                        "calls": sum(
                            n for k, n in counts.items() if classify(k) == family
                        ),
                        "ns": ns,
                        "share_pct": round(100 * ns / groups.total(), 5),
                    }
                )
    return rows


def report(a):
    rows = []
    for p in PROFILES:
        d = ev.read(a.folder / (p + ".json"))
        rows += validate(d, p, reference(a.inputs, p, a.git), a.git)
    s = io.StringIO()
    writer = csv.DictWriter(s, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = a.folder / "summary.csv"
    if a.write:
        path.write_bytes(s.getvalue().encode())
    ev.check(path.read_bytes() == s.getvalue().encode(), "Changed kernel totals")
    print("Verified", len(PROFILES), "maps and", len(rows), "aggregates")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", default=OUT, type=Path)
    p.add_argument("--inputs", default=ev.OUT.parent, type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    report(p.parse_args())
