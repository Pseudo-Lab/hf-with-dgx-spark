"""Verify qwengine inputs, per-request times, output hashes and paired grades on CPU."""

import argparse
import re
from pathlib import Path
from statistics import median

import engines
import evidence as ev
import peer_eval as peer
import qwengine_build as build
import retrieval_check
import sparkles_check as other
import summarize

OUT = ev.OUT.parent / "qwengine"
MODES = ("base", "mtp", "df")
CLOCK = [
    "total_ns",
    "prefill_ns",
    "decode_ns",
    "ttft_ns",
    "reused",
    "rounds",
    "plain",
    "speculative",
    "lookups",
    "drafted",
    "accepted",
]
# The local cache basename can refer to an Xet object rather than a file
# digest. Use the same pinned SHA-256 manifest as the NVFP4 payload audit.
MANIFEST = ev.HERE / "fixtures" / "nv.json"
MANIFEST_SHA = "52a4453c45ef8f4bab1d4b1ebda4d3ad293303a8e470c609468ef89fff23d970"


def checkpoint_files():
    ev.check(build.digest(MANIFEST) == MANIFEST_SHA, "Changed NVFP4 manifest")
    manifest = ev.read(MANIFEST)
    files = {
        "draft": {
            "config.json": [
                2072,
                "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
            ]
        },
        "target": {
            "config.json": [
                26083,
                "a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7",
            ],
            "model.safetensors.index.json": [
                13708825,
                "d9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c",
            ],
            "tokenizer-compat/chat_template.jinja": [
                11897,
                "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
            ],
            "tokenizer-compat/tokenizer.json": [
                13305274,
                "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
            ],
            "tokenizer-compat/tokenizer_config.json": [
                8645,
                "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
            ],
        },
    }
    for key, revision in (("target", engines.VTARGET), ("draft", engines.VDRAFT)):
        for path, meta in manifest[revision]["files"].items():
            files[key][path] = [meta["bytes"], meta["sha256"]]
    return files


FILES = checkpoint_files()
SOURCES = other.GRADERS | {
    "peer_eval.py",
    "qwengine_run.py",
    "qwengine_check.py",
    "qwengine_build.py",
    "qwengine_driver.cpp",
    "sparkles_check.py",
    "record.py",
    "public_suite.py",
    "benchmark_model.py",
    "community.py",
    "quality.py",
}


def settings(meta, mode):
    ev.check(mode in MODES, "Unknown engine mode")
    return {
        "build": meta,
        "mode": mode,
        "target": engines.VTARGET,
        "draft": engines.VDRAFT if mode == "df" else None,
        "manifest_sha256": MANIFEST_SHA,
        "files": FILES if mode == "df" else {"target": FILES["target"]},
        "context": 4096,
        "prefill_chunk": 2048,
        "kv": "k8v8",
        "temperature": 0,
        "reuse": False,
        "lookup": False,
        "seed": 741,
    }


def provenance(d, mode, git):
    rev = d["commit"]
    source = d["sources"]
    expected = (
        SOURCES - {"peer_eval.py"}
        if rev == "48a191d6ca559ad58396d4d90330fee5aa4ff32d"
        else SOURCES
    )
    ev.check(
        re.fullmatch("[a-f0-9]{40}", rev) and source.keys() == expected,
        "Missing run provenance",
    )
    for k, v in source.items():
        ev.sha(v)
        if git:
            ev.check(
                summarize.historical(rev, retrieval_check.source(k)) == v,
                "Different " + k,
            )
    meta = d["setup"]["build"]
    ev.check(
        d["setup"] == settings(meta, mode)
        and meta["machine"] == d["arch"] == "aarch64"
        and meta["revision"] == build.UPSTREAM
        and meta["tree"] == "464dd561cd0e7d9421c73bf31b12ef0b23dc1b2a"
        and meta["compiler"].startswith("Build cuda_13.5.")
        and meta["target"] == "121a"
        and meta["builder"] == source["qwengine_build.py"]
        and meta["driver"] == source["qwengine_driver.cpp"],
        "Changed weights, build or engine settings",
    )
    ev.sha(meta["binary"])


def meter(m, mode, row, limit):
    ev.sha(m["output_sha256"])
    n, p = m["output_tokens"], m["prompt_tokens"]
    ev.check(
        mode in MODES
        and m["ids_sha256"] == row["ids_sha256"]
        and type(n) is type(p) is int
        and 0 < p <= 4096 - limit
        and 0 < n <= limit
        and type(m["eos"]) is bool
        and (m["eos"] or n == limit),
        "Unpaired request or premature stop",
    )
    ev.check(
        all(type(m[k]) is int and m[k] >= 0 for k in CLOCK)
        and m["ttft_ns"] > 0
        and m["ttft_ns"] <= m["total_ns"]
        and 0 < m["prefill_ns"] <= m["ttft_ns"]
        and (n == 1 or m["decode_ns"] > 0)
        and m["prefill_ns"] + m["decode_ns"] <= m["total_ns"],
        "Inconsistent times",
    )
    ev.check(
        m["reused"] == m["lookups"] == 0
        and m["rounds"] == m["plain"] + m["speculative"]
        and m["accepted"] <= m["drafted"]
        and m["speculative"] <= m["drafted"]
        and (m["speculative"] > 0 or m["drafted"] == 0)
        and (mode != "base" or m["drafted"] == 0)
        and (n == 1 or m["rounds"] > 0),
        "Unexpected reuse or speculation",
    )


def audit(d, mode, panel, *, git):
    return peer.audit(
        d, mode, panel, git=git, engine="qwengine", meter=meter, provenance=provenance
    )


def regrade(d, mode, root, private, source):
    return peer.regrade(d, mode, root, private, source)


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
        **{
            k: sum(m[k] for m in items)
            for k in ("rounds", "plain", "speculative", "drafted", "accepted")
        },
    }


def report(a):
    return peer.report(a, engine="qwengine", modes=MODES, audit=audit, stats=stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, default=OUT, nargs="?")
    p.add_argument("--panel", type=Path, default=ev.OUT.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    p.add_argument("--regrade", nargs=3, type=Path)
    report(p.parse_args())
