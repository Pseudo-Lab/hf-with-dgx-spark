"""Verify every Qwen4 target and draft decision independently of GPU timings."""

import argparse
import json
from pathlib import Path
from statistics import median

import draft_tiers_check as previous
import evidence as ev
import retrieval_check
import search_check

OUT = ev.OUT.parent / "dflux"
PROFILES = ("channel4", "lossless-plus")
ORDER = "ABCDDCBA"
ARMS = "ABCD"
N = previous.peer.STEPS
CASES = previous.peer.NAMES
SOURCES = previous.SOURCES | {"dflux_run.py", "dflux_check.py"}
SOURCE = {
    "model": "SJTU-DAI-Sys/Qwen4-35B-A3B-DFlux",
    "commit": "0472de7712b894087f2fa9b59d8a9f6ae3cac2c4",
    "sha256": "1aced99041664208881feeeec8c8aae25f477a6c4e4b82807da7fb6fc8fa54c6",
}
MICRO = "BCCB" * 6
REPLAYS = 32


def policy(arm):
    ev.check(arm in tuple(ARMS), "Unknown draft")
    if arm == "A":
        return {**previous.POLICY, "tiered": False}
    return {
        **SOURCE,
        "fused": arm != "B",
        "block_bits": (None if arm == "D" else 4),
        "depth": 7,
        "adaptive": True,
        "taps": [4, 12, 20, 28, 36],
        "candidates": 128,
        "residual": 16,
        "kv_heads": 4,
        "head_dim": 256,
    }


def controls(root, p, git):
    ev.check(p in PROFILES, "Unknown target")
    ref, ctrl, _, sha = previous.references(root, p, git)
    serial = ev.read(root / "draft-tiers" / (p + ".json"))
    previous.audit(serial, root, p, git)
    return ref, ctrl, sha, serial


def schedule(events, arm, n=N):
    ev.check(
        type(n) is int and n >= 3 and arm in tuple(ARMS) and events, "Empty schedule"
    )
    room = n - 1
    total = hits = 0
    widths = (1, 2, 3, 5, 7) if arm != "A" else range(1, 8)
    for k, m in events:
        ev.check(
            type(k) is int
            and type(m) is int
            and 0 <= m <= k
            and k in widths
            and k < room,
            "Invalid event",
        )
        room -= 1 + m
        total += k
        hits += m
    ev.check(room in (0, 1), "Incomplete verification")
    return {"proposed": total, "accepted": hits, "blocks": len(events), "tail": room}


def stamp(x):
    return {k: v for k, v in x.items() if k != "first_extra"}


def micro(d):
    rows = d["measurements"]
    ev.check(
        d["replays"] == REPLAYS
        and "".join(r["arm"] for r in rows) == MICRO
        and len(rows) == len(MICRO)
        and all(type(r["ns"]) is int and r["ns"] > 0 for r in rows),
        "Different correction microbenchmark",
    )
    for field in ("base", "ids", "delta", "scores", "tokens"):
        ev.sha(d[field])
    times = {
        a: median(r["ns"] for r in rows if r["arm"] == a) / REPLAYS / 1000 for a in "BC"
    }
    return {"median_us": times, "speedup": times["B"] / times["C"]}


def paired(runs):
    ev.check(
        len(runs) == len(ORDER) and "".join(x["arm"] for x in runs) == ORDER,
        "Wrong crossover",
    )
    out = {}
    for name in (*CASES, "both"):
        totals = {}
        for arm in ARMS:
            samples = []
            for r in runs:
                if r["arm"] != arm:
                    continue
                for case in CASES:
                    if name in (case, "both"):
                        samples.append(r["timed"][case])
            t = sum(y["total_ns"] for y in samples)
            first = sum(y["first_ns"] for y in samples)
            decode = sum(y["last_ns"] - y["first_ns"] for y in samples)
            totals[arm] = {
                "queries": len(samples),
                "total_ns": t,
                "first_ms": first / 1e6 / len(samples),
                "all_tok_s": len(samples) * N * 1e9 / t,
                "decode_tok_s": len(samples) * (N - 1) * 1e9 / decode,
            }
        changes = {}
        for src, dst in ("AC", "BC", "DC"):

            def change(a, b):
                return 100 * (a / b - 1)

            order = []
            for half in (runs[:4], runs[4:]):

                def duration(key, half=half, name=name):
                    return sum(
                        t["total_ns"]
                        for x in half
                        if x["arm"] == key
                        for k, t in x["timed"].items()
                        if name in ("both", k)
                    )

                order.append(change(duration(src), duration(dst)))
            changes[src + dst] = {
                "pct": change(totals[src]["total_ns"], totals[dst]["total_ns"]),
                "halves_pct": order,
            }
        out[name] = {"arms": totals, "changes": changes}
    return out


def positive(x):
    return type(x) is int and x > 0


def check_run(run, ctrl, serial):
    arm = run["arm"]
    ev.check(
        run["policy"] == policy(arm)
        and run["trace"] == ev.fingerprint(ctrl["traces"])
        and type(run["captures"]) is int
        and run["captures"] == (8 if arm in ("C", "D") else 0)
        and run["blocks"] == ([4] * 20 if arm in ("B", "C") else [])
        and positive(run["draft_bytes"])
        and set(run["proof"]) == set(run["timed"]) == set(CASES),
        "Unexpected proposal, capture or short output",
    )
    result = {}
    for case in CASES:
        item = run["proof"][case]
        target = serial["blocks"][case]
        ev.check(
            item["target"] == ev.fingerprint(stamp(target["target"])),
            "Changed IDs, logits, scores or cache",
        )
        events = item["events"]
        stats = schedule(events, arm)
        if arm == "A":
            expected = [pair[1:3] for pair in target["checks"]["A"]["events"]]
            ev.check(events == expected and item["candidate"] is None, "Changed MTP7")
        else:
            cand = item["candidate"]
            ev.check(
                cand["shape"] == [len(events), 7], "Not every proposal was verified"
            )
            ev.sha(cand["ids"])
            ev.sha(cand["confidence"])
        t = run["timed"][case]
        ev.check(
            all(positive(t[k]) for k in ("first_ns", "last_ns", "total_ns"))
            and t["first_ns"] < t["last_ns"] <= t["total_ns"]
            and t["events"] == ev.fingerprint(events)
            and t["output"] == target["target"]["output"]
            and t["cache"] == ev.fingerprint(target["target"]["cache"]),
            "Timing lost the verified schedule, IDs or state",
        )
        result[case] = stats
    return result


def verify(d, root, p, git):
    ref, ctrl, sha, serial = controls(root, p, git)
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == p
        and d["capacity"] == 2048
        and d["control"] == ev.fingerprint(ctrl)
        and d["serial"] == serial["verified"]
        and d["settings"] == previous.settings(p)
        and d["options"] == previous.options(p)
        and d["cache"] == d["after"] == sha
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1
        and positive(d["peak"])
        and d["order"] == ORDER
        and d["prompts"] == dict(zip(CASES, previous.IDS, strict=True)),
        "Wrong Qwen4 target",
    )
    saved = {}
    stats = {}
    for run in d["runs"]:
        arm = run["arm"]
        stats[arm] = check_run(run, ctrl, serial)
        sig = ev.fingerprint([run["draft_bytes"], run["proof"]])
        ev.check(saved.setdefault(arm, sig) == sig, "Changed proof between captures")
    result = paired(d["runs"])
    ev.check(saved["B"] == saved["C"], "Changed DFlux intermediate or target bits")
    return {
        "timings": result,
        "schedules": stats,
        "correction": micro(d["micro"]),
        "peak": d["peak"],
        "proof_tokens": 2 * 128 + len(CASES) * N,
        "public_cache": sum(
            ev.cache_size(
                serial["blocks"][case]["target"]["cache"],
                serial["blocks"][case]["length"] + N - 1,
            )
            for case in CASES
        ),
    }


def audit(folder, root, git):
    data = {p: ev.read(folder / (p + ".json")) for p in PROFILES}
    ev.check(
        len({ev.fingerprint(q["build"]) for q in data.values()}) == 1,
        "Mismatched kernels",
    )
    return {p: verify(row, root, p, git) for p, row in data.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=OUT)
    parser.add_argument("--inputs", type=Path, default=OUT.parent)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    summary = audit(a.folder, a.inputs, a.git)
    data = json.dumps(summary, allow_nan=False, sort_keys=True, indent=2) + "\n"
    target = a.folder / "summary.json"
    if a.write:
        target.write_bytes(data.encode())
    ev.check(target.read_bytes() == data.encode(), "Changed DFlux results")
    for label, entry in summary.items():
        print(label, entry["timings"]["both"]["changes"], entry["correction"])
