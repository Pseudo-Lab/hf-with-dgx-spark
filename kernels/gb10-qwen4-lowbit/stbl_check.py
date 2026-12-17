"""Audit the paired STBLarge BF16 runs, dynamic verify widths and answer grades."""

import argparse
import re
from pathlib import Path
from statistics import median

import evidence as ev
import peer_eval as peer
import retrieval_check
import sparkles_check as other
import stbl_build as build
import summarize

OUT = ev.OUT.parent / "stbl"
MODES = ("base", "mtp")
SOURCES = other.GRADERS | {
    "peer_eval.py",
    "stbl_run.py",
    "stbl_check.py",
    "stbl_build.py",
    "stbl_driver.py",
    "sparkles_check.py",
    "record.py",
    "public_suite.py",
    "benchmark_model.py",
    "community.py",
    "quality.py",
    "check_checkpoint.py",
    "velo_payload.py",
}
ORIGINAL = "6701a640a1518508ea023c78eb3f0e35d1699e7eb7e0b03202cbc48d50266595"
PACKED = "6361ce50b3656da416c0819ce71922a034369e182ad977f1ae5bd565c5b059f9"
PYTHON = "a24f2ac7d7af05b3c1621c6c4ffd93fed211931a699426edb0f42a5b3a122100"
COUNTERS = (
    "rounds",
    "plain",
    "speculative",
    "drafted",
    "accepted",
    "hits",
    "misses",
    "leaves",
    "adopted",
)
CLOCK = ("total_ns", "ttft_ns", "decode_ns")
INTEGERS = (*CLOCK, *COUNTERS, "limit", "prompt_tokens", "output_tokens")


def ready(mode):
    ev.check(mode in MODES, "Unsupported engine mode")
    enabled = int(mode == "mtp")
    return {
        "ready": True,
        "mode": mode,
        "ctx": 4096,
        "vocab": 248320,
        "lazy": enabled,
        "screen": enabled,
    }


def settings(meta, mode):
    ev.check(
        set(meta) == {"build", "files", "original"}
        and set(meta["files"]) == build.ARTIFACTS
        and ev.fingerprint(meta["original"]) == ORIGINAL
        and ev.fingerprint(meta["files"]) == PACKED,
        "Different Qwen4 checkpoint or lossless conversion",
    )
    return {
        **meta,
        "runtime": ready(mode),
        "draft": "auto" if mode == "mtp" else "none",
        "reset": True,
        "headroom_gib": 12,
        "gpu": 0,
        "weights": "f11+f11res",
        "request": "ids",
        "eos": list(ev.EOS),
    }


def provenance(d, mode, git):
    source, rev = d["sources"], d["commit"]
    ev.check(
        re.fullmatch("[0-9a-f]{40}", rev) and set(source) == SOURCES,
        "Missing run provenance",
    )
    for key, digest in source.items():
        ev.sha(digest)
        if git:
            ev.check(
                summarize.historical(rev, retrieval_check.source(key)) == digest,
                "Changed " + key,
            )
    actual = d["setup"]
    meta = actual["build"]
    ev.check(
        actual == settings({k: actual[k] for k in ("build", "files", "original")}, mode)
        and meta["machine"] == d["arch"] == "aarch64"
        and meta["revision"] == build.UPSTREAM
        and meta["tree"] == build.TREE
        and meta["compiler"].startswith("Build cuda_13.")
        and meta["target"] == "sm_121"
        and meta["engine_python"] == PYTHON
        and meta["builder"] == source["stbl_build.py"]
        and meta["driver"] == source["stbl_driver.py"]
        and set(meta["programs"]) == set(build.TARGETS),
        "Changed version, driver, source or engine settings",
    )
    for v in meta["programs"].values():
        ev.sha(v)


def meter(m, mode, row, limit):
    ev.sha(m["output_sha256"])
    ev.check(all(type(m[k]) is int and m[k] >= 0 for k in INTEGERS), "Bad measurement")
    n, p = m["output_tokens"], m["prompt_tokens"]
    ev.check(
        mode in MODES
        and m["mode"] == mode
        and m["ids_sha256"] == row["ids_sha256"]
        and 0 < p <= 4096 - limit - 8
        and m["limit"] == limit
        and 0 < n <= limit
        and type(m["eos"]) is bool
        and (m["eos"] or n == limit),
        "Wrong request or stop",
    )
    ev.check(
        m["ttft_ns"] > 0
        and (n == 1 or m["decode_ns"] > 0)
        and m["total_ns"] == m["ttft_ns"] + m["decode_ns"],
        "Clock totals",
    )
    hist = m["width"]
    ev.check(
        type(hist) is list
        and len(hist) == 9
        and all(type(v) is int and v >= 0 for v in hist)
        and hist[0] == 0
        and hist[1] == m["plain"]
        and sum(hist[2:]) == m["speculative"]
        and sum(hist) == m["rounds"]
        and sum((i - 1) * v for i, v in enumerate(hist)) == m["drafted"]
        and m["leaves"] == m["adopted"] == 0
        and m["accepted"] <= m["drafted"]
        and 1 + m["rounds"] + m["accepted"] == n
        and (mode != "base" or m["drafted"] == 0),
        "Bad verification widths or acceptances",
    )


def audit(d, mode, panel, *, git):
    return peer.audit(
        d, mode, panel, git=git, engine="stbl", meter=meter, provenance=provenance
    )


def stats(items):
    n = sum(m["output_tokens"] for m in items)
    decode = sum(m["decode_ns"] for m in items)
    total = sum(m["total_ns"] for m in items)
    return {
        "requests": len(items),
        "output": n,
        "wall_tok_s": n * 1e9 / total,
        "engine_decode_tok_s": (n - len(items)) * 1e9 / decode if decode else None,
        "engine_ttft_ms_p50": median(m["ttft_ns"] for m in items) / 1e6,
        **{k: sum(m[k] for m in items) for k in COUNTERS},
        **{f"width_{i}": sum(m["width"][i] for m in items) for i in range(1, 9)},
    }


def report(a):
    return peer.report(a, engine="stbl", modes=MODES, audit=audit, stats=stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, default=OUT, nargs="?")
    p.add_argument("--panel", type=Path, default=ev.OUT.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    p.add_argument("--regrade", nargs=3, type=Path)
    report(p.parse_args())
