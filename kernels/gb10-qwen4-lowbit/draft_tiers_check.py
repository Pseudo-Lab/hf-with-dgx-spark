"""Audit two proposal vocabularies against serial greedy Qwen4 targets."""

import argparse
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import compact_mtp_check as compact
import dash_check
import evidence as ev
import expert_serial_check as serial
import retrieval_check
import search_check
import strata_check as peer

OUT = ev.OUT.parent / "draft-tiers"
PROFILES = ("channel4", "expert4", "lossless-plus")
ARMS = ("serial", "A", "B", "small")
SOURCES = serial.SOURCES | {
    "strata_check.py",
    "draft_tiers_run.py",
    "draft_tiers_check.py",
    "draft_public_run.py",
}
IDS = (
    "e6837d971061a105fbd99e21b29877d62f65800ecd451c11293a9686165ab6f6",
    "7b7805e70ebe25e237a8a34d56c15fad6af370b60f57872369801e27b175a329",
)
PROMPT_HITS = (0, 3)
POLICY = {
    "depth": 7,
    "adaptive": True,
    "projection_bits": [8, 4],
    "ko_prefix": 65536,
    "rust_shortlist": True,
    "thresholds": [0.33, 0.60],
    "tiered": True,
}
PLAN = ("code", "code", "code", "diary", "diary")


def options(profile):
    ev.check(profile in PROFILES, "Wrong target")
    if profile != "lossless-plus":
        return {}
    return {
        "dense": "extended",
        "rust_pack": True,
        "mapped_grams": True,
        "mapped_pack": True,
        "expert_pages": "populate-read",
        "pinned_experts": True,
    }


def settings(profile):
    cfg = compact.settings(
        "lossless-plus" if profile == "lossless-plus" else "channel4", "rust"
    )
    return {**cfg, "screen_head": False, "screen_bits": 5}


def references(root, profile, git):
    if profile == "lossless-plus":
        return compact.references(
            SimpleNamespace(records=root / "lowbit", panel=root / "holdout", git=git),
            profile,
        )
    return serial.references(root, profile, git)


def layout():
    small = compact.layout(32768)
    large = compact.layout(65536)
    return {
        "small": small,
        "large": large,
        "extra": large["rows"] - small["rows"],
        "total_bytes": large["draft_bytes"]
        + small["projection_bytes"]
        + small["map_bytes"],
    }


def transition(first, events):
    """A tier changes only after the entire block is committed."""
    ev.check(
        first is None or (type(first) is int and 0 <= first <= peer.STEPS),
        "Invalid first extra ID",
    )
    if first is None or first <= 1:
        return first
    length = 1
    for _, _, accepted, _ in events:
        length += accepted + 1
        if length >= first:
            return length
    # A last single-token decode has no subsequent draft.
    return None


def plans(blocks):
    ev.check(set(blocks) == set(peer.NAMES), "Missing query")
    info = {}
    for i, name in enumerate(peer.NAMES):
        r = blocks[name]
        ev.check(
            r["input"] == IDS[i]
            and r["length"] == peer.INPUT_LENGTHS[i]
            and r["extra"] == PROMPT_HITS[i],
            "Wrong prompt",
        )
        main = r["target"]
        first = main["first_extra"]
        ev.check((first == 0) == (r["extra"] > 0), "Unexpected tier at start")
        ev.check(
            main["shape"] == [peer.STEPS, ev.V] and main["tokens"] == peer.STEPS,
            "Unexpected generation length",
        )
        eos = main["first_unmasked_eos"]
        ev.check(
            eos is None or (type(eos) is int and 1 <= eos <= peer.STEPS),
            "Invalid suppressed end",
        )
        for key in ("output", "text", "logits", "scores"):
            ev.sha(main[key])
        elements = ev.cache_size(main["cache"], r["length"] + peer.STEPS - 1)
        ev.check(set(r["checks"]) == set(ARMS), "Missing proposal control")
        seen = {}
        for arm in ARMS:
            row = r["checks"][arm]
            events = row["events"]
            ev.check(
                row["verified"] == ev.fingerprint(main),
                "Changed output, FP32 scores or cache",
            )
            stats = dash_check.events(
                events,
                peer.STEPS,
                peer.STEPS,
                "reference" if arm == "serial" else "mtp",
            )
            trigger = transition(first, events) if arm == "B" else None
            ev.check(
                row["expanded_at"] == trigger,
                "Activation before confirmation or late activation",
            )
            seen[arm] = {**stats, "expanded_at": trigger}
        if first == 0:
            ev.check(
                r["checks"]["A"]["events"] == r["checks"]["B"]["events"],
                "Changed full-tier sequence",
            )
        if first is None:
            ev.check(
                r["checks"]["B"]["events"] == r["checks"]["small"]["events"],
                "Changed small-tier sequence",
            )
        info[name] = {
            "cache_elements": elements,
            "logits": peer.STEPS * ev.V,
            "first_extra": first,
            "first_unmasked_eos": eos,
            "plans": seen,
        }
    return info


def timings(times, blocks):
    groups = {name: [] for name in peer.NAMES}
    for group, tag in zip(times, peer.PATTERN, strict=True):
        ev.check(
            group["arm"] == tag and group["warmup"] == 32,
            "Wrong timing order or warmup",
        )
        for rows in groups.values():
            rows.append([])
        for row, name in zip(group["rows"], PLAN, strict=True):
            x = blocks[name]
            ev.check(
                row["name"] == name
                and row["output"] == x["target"]["output"]
                and row["cache"] == ev.fingerprint(x["target"]["cache"])
                and row["schedule"] == ev.fingerprint(x["checks"][tag]),
                "Wrong timed target, activation, output or state",
            )
            t, u, v = [row[k] for k in ("first_ns", "last_ns", "total_ns")]
            ev.check(
                all(type(n) is int for n in (t, u, v)) and 0 < t < u <= v,
                "Invalid wall time",
            )
            groups[name][-1].append((t, u, v))
    result = {}
    for name, rows in groups.items():
        pair = peer.paired(peer.PATTERN, [[r[2] / 1e6 for r in row] for row in rows])
        for k in "AB":
            found = [
                t
                for tag, row in zip(peer.PATTERN, rows, strict=True)
                if tag == k
                for t in row
            ]
            n = len(found)
            pair[k] = {
                "count": n,
                "all_tok_s": n * peer.STEPS * 1e9 / sum(z[2] for z in found),
                "decode_tok_s": n
                * (peer.STEPS - 1)
                * 1e9
                / sum(z[1] - z[0] for z in found),
                "median_first_ms": median(z[0] for z in found) / 1e6,
                "total_ns": sum(z[2] for z in found),
            }
        pair["pooled_change"] = 100 * (
            pair["B"]["all_tok_s"] / pair["A"]["all_tok_s"] - 1
        )
        result[name] = pair
    return result


def audit(d, root, profile, git):
    ref, ctrl, _, sha = references(root, profile, git)
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    study, _ = peer.verify(root / "strata")
    ev.check(
        d["profile"] == profile
        and d["source"] == ev.fingerprint(study)
        and d["control"] == ev.fingerprint(ctrl)
        and d["cache"] == d["checked_cache"] == sha
        and d["policy"] == POLICY
        and d["options"] == options(profile)
        and d["layout"] == layout()
        and d["config"] == settings(profile)
        and d["mixed"] is (profile == "expert4")
        and d["capacity"] == 2048
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1
        and d["short"] == dict.fromkeys(ARMS, ev.fingerprint(ctrl["traces"]))
        and d["capture"] == [9, 9]
        and d["orders"] == peer.PATTERN
        and type(d["peak"]) is int
        and d["peak"] > 0,
        "Changed graph, model or short control",
    )
    return {
        "controls": plans(d["blocks"]),
        "timings": timings(d["timed"], d["blocks"]),
        "peak": d["peak"],
    }


def summary(folder, root, git):
    results = {k: ev.read(folder / (k + ".json")) for k in PROFILES}
    ev.check(
        len({ev.fingerprint(d["build"]) for d in results.values()}) == 1,
        "Different package builds",
    )
    return {k: audit(d, root, k, git) for k, d in results.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = summary(a.folder, a.inputs, a.git)
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(payload)
    ev.check(path.read_bytes() == payload.encode(), "Changed tier measurements")
    for k, v in result.items():
        print(k, [p["median_gain_pct"] for p in v["timings"].values()])
