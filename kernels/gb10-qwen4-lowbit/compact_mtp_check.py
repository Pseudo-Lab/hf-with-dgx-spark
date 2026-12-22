"""Audit exact MTP draft vocabulary experiments on 450 questions without a GPU."""

import argparse
import itertools
import json
from pathlib import Path

import evidence as ev
import expert_check
import greedy_check
import holdout
import packed_queue_check as q
import retrieval_check
import rust_check as rust
import search_check

OUT = ev.OUT.parent / "compact-mtp"
PROFILES = ("channel4", "lossless-plus", "ring-mid")
# The prefix size is fixed before evaluating the 450 questions.
PREFIX = 32768
# Selected on six prompts only. Evaluate separately with paired Rust controls.
LARGE = 65536
ROWS = {
    8192: (15296, "3095c682187eda06ab43ed516b2c4ee2b3a3c1bf5c9b39d7fe87dd4b3f0d3606"),
    16384: (23488, "53f3df977c4828fac3e8db5a958b060b2e9d87d638ee25349bed86f59e86d837"),
    32768: (39840, "e23e3d84a79c3abf09d4dab53a0682b98acc806aedde76ffa07375fbd76b97a4"),
    65536: (72480, "f7d28b4616ed104d088187d744a02031d5e4c1d298b733f1e22d34ee3eee79c9"),
}
SOURCES = q.sources("channel4") | {
    "compact_mtp_check.py",
    "compact_mtp_run.py",
    "generate.py",
    "dash_run.py",
}


def arms(profile, *, prefix=PREFIX):
    ev.check(profile in PROFILES, "Unknown profile")
    ev.check(type(prefix) is int and prefix in (PREFIX, LARGE), "Unknown comparison")
    if prefix == LARGE:
        ev.check(profile == "channel4", "Large comparison requires channel4")
        return ("rust", "subset")
    return ("base", "rust", "subset") if profile == "channel4" else ("rust", "subset")


def settings(profile, arm):
    # The uniform P4 row-storage comparison shares the channel4 verifier.
    if profile == q.micro.PROFILE:
        profile = "channel4"
    ev.check(arm in arms(profile), "Unexpected variant")
    lossless = profile == "lossless-plus"
    fast = arm != "base"
    return {
        "rust_ple": fast,
        "rust_delta": fast,
        "rust_int8": fast and not lossless,
        "rust_gate_kv": fast and profile != "channel4",
        "screen_head": lossless,
        "screen_bits": 4 if lossless else 5,
    }


def layout(prefix):
    rows, digest = (ev.V, None) if prefix is None else ROWS[prefix]
    projection = rows * 288
    remap = rows * 8 if prefix else 0
    return {
        "prefix": prefix,
        "rows": rows,
        "map_sha256": digest,
        "projection_bytes": projection,
        "map_bytes": remap,
        "draft_bytes": expert_check.draft_bytes(expert_check.PACK)
        - 288 * ev.V
        + projection
        + remap,
    }


def references(a, profile):
    if profile == "lossless-plus":
        ref, ctrl, labels, _ = rust.controls(a.records, a.panel, git=a.git)
        return ref, ctrl, labels, None
    return q.references(a, profile)


def account(item, profile, arm, ctrl, *, prefix=PREFIX):
    if profile == q.micro.PROFILE:
        profile = "channel4"
    cfg = settings(profile, arm)
    ev.check(arm in arms(profile, prefix=prefix), "Unexpected setting")
    prefix = prefix if arm == "subset" else None
    ev.check(
        item["arm"] == arm
        and item["layout"] == layout(prefix)
        and item["settings"] == cfg
        and item["traces"] == ev.fingerprint(ctrl["traces"])
        and item["packed_layers"] == 4
        and item["rust_ple"] is cfg["rust_ple"]
        and item["prefill_bytes"] == greedy_check.RESIDENT
        and type(item["peak"]) is int
        and item["peak"] >= item["prefill_bytes"] + item["layout"]["draft_bytes"]
        and type(item["setup_ns"]) is int
        and item["setup_ns"] > 0,
        "Wrong verifier, timings, draft or traces",
    )
    for feature, field in (
        ("rust_int8", "signed_bytes"),
        ("rust_gate_kv", "gate_kv_bytes"),
        ("rust_delta", "delta_bytes"),
    ):
        value = item[field]
        ev.check(
            type(value) is int and value >= 0 and (value > 0) == cfg[feature],
            "Wrong additional projection storage",
        )
    if cfg["rust_delta"]:
        ev.check(item["delta_bytes"] == 7864320, "Delta table size")


def gates(d, profile, refs, *, prefix=PREFIX):
    order = arms(profile, prefix=prefix)
    _, ctrl, answers, sha = refs
    ev.check(
        len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and d["profile"] == profile
        and d["inputs"] == holdout.INPUT_SHA
        and d["control"] == ev.fingerprint(ctrl)
        and d["cache"] == sha
        and d["answers"] == answers["verified"]
        and d["depth"] == 7
        and d["bits"] == expert_check.PACK
        and d["capacity"] == 2048
        and type(d["prefix"]) is int
        and d["prefix"] == prefix
        and d["full"].keys() == set(order)
        and [r["arm"] for r in d["runs"]] == list(order + order[::-1]),
        "Changed checkpoint, control, inputs, arms or order",
    )


def compare(ref, candidate):
    return {s: (ref[s] / candidate[s] - 1) * 100 for s in ("wall_seconds", "decode_s")}


def audit(d, refs, profile, git, *, prefix=PREFIX):
    ref, ctrl, answers, _ = refs
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    gates(d, profile, refs, prefix=prefix)
    order = arms(profile, prefix=prefix)
    labels = answers["results"]
    summary = {}
    for arm in order:
        proof = d["full"][arm]
        pair = [r for r in d["runs"] if r["arm"] == arm]
        result = []
        for m in pair:
            account(m, profile, arm, ctrl, prefix=prefix)
            detail = rust.detail(
                {"full": proof, "timed": m["timed"]},
                labels,
                wide=True,
                screened=profile == "lossless-plus",
            )
            result.append(detail["rates"]["all"])
        pooled = rust.rates(pair[0]["timed"] + pair[1]["timed"], labels * 2)
        summary[arm] = {
            "timing": result,
            "pooled": pooled,
            "proposals": detail["proposals"],
            "positions": detail["positions"],
            "logits": detail["logits"],
            "layout": pair[0]["layout"],
            "peak": max(x["peak"] for x in pair),
        }
    for a, b in itertools.pairwise(order):
        summary[b]["versus"] = a
        summary[b]["speed_percent"] = [
            compare(x, y)
            for x, y in zip(summary[a]["timing"], summary[b]["timing"], strict=True)
        ]
        summary[b]["pooled_speed_percent"] = compare(
            summary[a]["pooled"]["all"], summary[b]["pooled"]["all"]
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    q.args(p)
    p.add_argument("folder", nargs="?", type=Path)
    p.add_argument(
        "--large-prefix",
        action="store_const",
        dest="prefix",
        const=LARGE,
        default=PREFIX,
    )
    p.add_argument("--profile", choices=PROFILES, default=PROFILES[0])
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    a.folder = a.folder or (
        OUT.with_name("compact-large") if a.prefix == LARGE else OUT
    )
    d = ev.read(a.folder / (a.profile + ".json"))
    summary = audit(d, references(a, a.profile), a.profile, a.git, prefix=a.prefix)
    dst = a.folder / (a.profile + "-summary.json")
    if a.write:
        dst.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    ev.check(ev.fingerprint(summary) == ev.fingerprint(ev.read(dst)), "Changed summary")
    for arm, v in summary.items():
        print(a.profile, arm, v["pooled"]["all"])


if __name__ == "__main__":
    main()
