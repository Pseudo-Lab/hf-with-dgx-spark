"""Audit native CUDA Rust serving at batch one against the pinned GB10 controls."""

import argparse
import re
from pathlib import Path
from statistics import median

import bloomery_draft as draft
import engines
import evidence as ev
import peer_eval as peer
import qwengine_check as qw
import retrieval_check
import summarize

OUT = ev.OUT.parent / "bloomery"
MODES = ("base", "df")
DRAFTS = {"base": "off", "df": "dspark"}
RELEASE = {
    "tag": "v0.4.8",
    "revision": "b435038d372a8cc40728c66ae940be84e6b859f6",
    "asset": "bloomery-0.4.8-linux-aarch64-cuda-sm121a.tar.gz",
    "archive_sha256": "1eb6e802363c5ffd8bc5908bd6cd762362923810bbeaceba997a65ce5d1fe808",
    "serve_sha256": "14c0e56d608df5c752ccb5c4ebf103303d56991d682663cd671358d8700330ee",
}
Q8 = [420178880, "1b1e5cab084ccf202d37fbb6fbf53b0e7d368cbf1526702139b894babcc187f5"]
TARGET = {
    **qw.FILES["target"],
    "generation_config.json": [
        201,
        "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    ],
    "hf_quant_config.json": [
        19278,
        "dacf3dea8f63a9bc102a4b87368266b19af6a5d1a15284921ce8e1f2902fe228",
    ],
    "tokenizer_config.json": [
        7334,
        "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    ],
}
SOURCES = qw.SOURCES - {"qwengine_run.py", "qwengine_driver.cpp"} | {
    "bloomery_run.py",
    "bloomery_draft.py",
    "bloomery_check.py",
    "peer_eval.py",
}


def settings(mode):
    ev.check(mode in MODES, "Unrecognized engine mode")
    return {
        "mode": mode,
        "build": RELEASE,
        "target": engines.VTARGET,
        "files": TARGET,
        "draft": engines.VDRAFT if mode == "df" else None,
        "draft_config": draft.CONFIG if mode == "df" else None,
        "draft_source": draft.DRAFT if mode == "df" else None,
        "draft_gguf": Q8 if mode == "df" else None,
        "draft_mode": DRAFTS[mode],
        "context": 32768,
        "parallel": 1,
        "cache_ram": 0,
        "residency": "off",
        "endpoint": "/completion",
        "sampling": {
            "temperature": 0,
            "seed": 741,
            "repeat_penalty": 1.0,
            "cache_prompt": False,
            "return_tokens": True,
            "stream": True,
        },
    }


def provenance(d, mode, git):
    rev = d["commit"]
    ev.check(
        d["setup"] == settings(mode) and d["arch"] == "aarch64", "Changed run settings"
    )
    ev.check(
        re.fullmatch("[0-9a-f]{40}", rev) and d["sources"].keys() == SOURCES,
        "Missing sources",
    )
    for name, value in d["sources"].items():
        ev.sha(value)
        if git:
            ev.check(
                summarize.historical(rev, retrieval_check.source(name)) == value,
                "Source mismatch " + name,
            )


def meter(m, mode, row, limit):
    ev.sha(m["output_sha256"])
    n, p = m["output_tokens"], m["prompt_tokens"]
    ev.check(
        mode in MODES
        and m["ids_sha256"] == row["ids_sha256"]
        and type(n) is type(p) is int
        and 0 < p <= 32768 - limit
        and 0 < n <= limit
        and type(m["eos"]) is bool
        and (m["eos"] or n == limit)
        and m["stopped"] in ("eos", "limit")
        and (
            m["stopped"] == "eos" and m["eos"] or m["stopped"] == "limit" and n == limit
        ),
        "Missing or unpaired generated tokens",
    )
    ev.check(
        all(
            type(m[k]) is int and m[k] >= 0
            for k in (
                "total_ns",
                "first_event_ns",
                "prefill_ns",
                "decode_ns",
                "cache_n",
                "drafted",
                "accepted",
            )
        )
        and 0 < m["first_event_ns"] <= m["total_ns"]
        and 0 < m["prefill_ns"] <= m["total_ns"]
        and (n == 1 or m["decode_ns"] > 0)
        and m["decode_ns"] <= m["total_ns"],
        "Invalid server or client times",
    )
    ev.check(
        m["cache_n"] == 0
        and m["accepted"] <= min(n, m["drafted"])
        and (mode != "base" or m["drafted"] == 0)
        and m["draft_off"] is None,
        "Serving changed draft policy or reused a prefix",
    )


def audit(d, mode, panel, *, git):
    return peer.audit(
        d, mode, panel, git=git, engine="bloomery", meter=meter, provenance=provenance
    )


def stats(items):
    n = sum(m["output_tokens"] for m in items)
    total = sum(m["total_ns"] for m in items)
    decoder = sum(m["decode_ns"] for m in items)
    return {
        "requests": len(items),
        "output": n,
        "wall_tok_s": n * 1e9 / total,
        "server_tok_s": n * 1e9 / decoder if decoder else None,
        "client_first_event_ms_p50": median(m["first_event_ns"] for m in items) / 1e6,
        "server_prompt_ms_p50": median(m["prefill_ns"] for m in items) / 1e6,
        "drafted": sum(m["drafted"] for m in items),
        "accepted": sum(m["accepted"] for m in items),
    }


def report(a):
    return peer.report(a, engine="bloomery", modes=MODES, audit=audit, stats=stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, default=OUT, nargs="?")
    p.add_argument("--panel", type=Path, default=ev.OUT.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    p.add_argument("--regrade", nargs=3, type=Path)
    report(p.parse_args())
