"""Verify W3 and P4 prompt projections and paired time to first token."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import packed_queue_check as queue
import retrieval_check
import search_check

OUT = ev.OUT.parent / "packed-prefill"
SOURCES = queue.SOURCES | {"packed_prefill_run.py", "packed_prefill_check.py"}
WIKI = {
    "wiki2044": (
        1000,
        2044,
        "9e2b793b14347bb61ce051a2481e493a9513d98ea3772b2ecd1a07c6f21a665a",
    ),
    "wiki2051": (
        4000,
        2051,
        "ead033ab1a3fe18c570dd8c71fe304acd7671166582259eb1b18fa52e20ed2da",
    ),
    "wiki3969": (
        8000,
        3969,
        "b6637e5e9edf30c59235bb79173422407c0af8dc76003637a18f18025251e5ac",
    ),
    "wiki8065": (
        30000,
        8065,
        "7fff6091112c729683dd798d9fc72301c1e7da03e0a147cd77e45443b68c93e8",
    ),
}
INPUTS = {**ev.CASES, **{k: v[1:] for k, v in WIKI.items()}}
ORDER = "ABBABAAB"
COUNT = 16
PROOF = 128
OPS = {
    "ring-mid": {"w3_one_up", "w3_mid_up", "w3_mid_down", "w3_long_up", "w3_long_down"},
    "microscale": {
        "p4_one_up",
        "p4_short_up",
        "p4_short_down",
        "p4_mid_up",
        "p4_mid_down",
    },
}


STAGED = ev.OUT.parent / "staged-prefill"
ANCHOR = "4e796c1c0542db53c23c6c34e95a9d625738dd4cc0e1d89ff6f411b43e5a4950"
STAGED_OPS = {
    f"w3_staged_{size}_{side}"
    for size in ("short", "mid", "long")
    for side in ("up", "down")
}
COLUMN_BYTES = 40 * 256 * (2048 + 512) * 2


def prior(folder):
    data = ev.read(folder / "ring-mid.json")
    ev.check(
        data.pop("verified") == ev.fingerprint(data) == ANCHOR,
        "Missing original packed W3 crossover",
    )
    return data["cases"]


def staged_case(a, b, anchor):
    # Original short groups used the slot GEMM. They were not recorded
    # separately. Check both projections against the same sorted list.
    before = anchor["B"]
    expected = {
        (k if k == "w3_one_up" else k.replace("w3_", "w3_staged_")): count
        for k, count in before["ops"].items()
    }
    short = b["ops"].get("w3_staged_short_up")
    ev.check(type(short) is int and 1 <= short <= 40, "Missing short projections")
    expected.update(w3_staged_short_up=short, w3_staged_short_down=short)
    ev.check(
        a == before and a["trace"] == b["trace"] and b["ops"] == expected,
        "Different from original packed projections",
    )


def target(trace):
    return {
        "ids": ev.fingerprint(trace["output"]),
        "raw": trace["raw_sha256"],
        "scores": trace["scores_sha256"],
        "cache": trace["cache"],
        "timed": ev.fingerprint(trace["output"][:COUNT]),
    }


def paired(runs, expected, count=COUNT):
    ev.check(
        "".join(row["mode"] for row in runs) == ORDER, "Not an order-balanced timing"
    )
    for row in runs:
        ev.check(
            row["digest"] == expected
            and all(
                ev.finite(row[k]) and row[k] > 0
                for k in ("ttft_ms", "total_ms", "decode_tok_s")
            )
            and row["total_ms"]
            >= row["ttft_ms"] + (count - 1) * 1000 / row["decode_tok_s"] - 1e-6,
            "Bad clock or ID mismatch",
        )
    result = {}
    for key in ("ttft_ms", "total_ms"):
        groups = []
        for i in range(0, len(runs), 2):
            pair = {row["mode"]: row[key] for row in runs[i : i + 2]}
            groups.append(pair["A"] / pair["B"])
        a, b = (
            median(row[key] for row in runs if row["mode"] == mode)
            for mode in ("A", "B")
        )
        result[key] = {
            "prior": a,
            "native": b,
            "ratio": a / b,
            "faster_pairs": sum(x > 1 for x in groups),
            "min_pair": min(groups),
            "max_pair": max(groups),
        }
    return result


def audit(data, refs, profile, git, anchor=None):
    count = PROOF if anchor is not None else COUNT
    paths = OPS[profile]
    if anchor is not None:
        paths = STAGED_OPS | {"w3_one_up"}
        ev.check(
            profile == queue.micro.PEER
            and data["prior"] == ANCHOR
            and data["column_bytes"] == COLUMN_BYTES
            and ev.finite(data["prepare_ms"])
            and data["prepare_ms"] > 0,
            "Use the original W3 model with one column plan",
        )
    ref, ctrl, _, sha = refs
    retrieval_check.provenance(data, ref, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        len({v["kernel"]["commit"] for v in data["build"].values()}) == 1
        and data["profile"] == profile
        and data["control"] == ctrl["verified"]
        and data["cache"] == sha
        and data["capacity"] == 8192
        and data["prefill_bytes"] == queue.micro.greedy_check.RESIDENT
        and data["delta_bytes"] == 7864320
        and data["int8_copy_bytes"] == 0
        and type(data["gate_kv_bytes"]) is int
        and data["gate_kv_bytes"] >= 0
        and (data["gate_kv_bytes"] > 0) == (profile == queue.micro.PEER)
        and data["proof"] == PROOF
        and data["count"] == count
        and data["cases"].keys() == INPUTS.keys(),
        "Different payload or runner",
    )
    seen = set()
    table = {}
    for name, (n, sha) in INPUTS.items():
        case = data["cases"][name]
        a, b = case["A"], case["B"]
        trace = a["trace"]
        ops = b["ops"]
        seen.update(ops)
        if anchor is not None:
            staged_case(a, b, anchor[name])
        ev.check(
            case["length"] == n
            and case["input"] == sha
            and trace == b["trace"]
            and (anchor is not None or a["ops"] == {})
            and set(ops) <= paths
            and all(type(v) is int and 0 < v <= 40 for v in ops.values())
            and case["positions"] == PROOF
            and case["vocabulary"] == ev.V
            and a["routed"] == b["routed"] == 40,
            "Changed projection path, route or state",
        )
        for key in ("ids", "raw", "scores", "timed"):
            ev.sha(trace[key])
        if name in ev.CASES:
            ev.check(
                trace == target(ctrl["traces"][name]),
                "Different from classic checkpoint trace",
            )
        table[name] = {
            "positions": PROOF,
            "logits": PROOF * ev.V,
            "cache_elements": ev.cache_size(trace["cache"], n + PROOF - 1),
            "calls": sum(ops.values()),
            **paired(
                case["runs"], trace["ids" if anchor is not None else "timed"], count
            ),
        }
    ev.check(seen == paths, "Missing prefill path")
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    queue.args(p)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--staged", action="store_true")
    p.add_argument("--prior", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        a.folder = STAGED if a.staged else OUT
    anchor = prior(a.prior) if a.staged else None
    report = {
        k: audit(
            ev.read(a.folder / (k + ".json")), queue.references(a, k), k, a.git, anchor
        )
        for k in ((queue.micro.PEER,) if a.staged else queue.PROFILES)
    }
    dst = a.folder / "summary.json"
    raw = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    if a.write:
        dst.write_bytes(raw)
    ev.check(dst.read_bytes() == raw, "Stale packed prefill summary")
    print(
        "Verified",
        len(report) * len(INPUTS),
        "prompt crossovers, including raw logits and full cache",
    )
