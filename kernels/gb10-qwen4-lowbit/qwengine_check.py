"""Verify qwengine inputs, per-request times, output hashes and paired grades on CPU."""

import argparse
import json
import re
from pathlib import Path
from statistics import median

import answer_time
import engines
import evidence as ev
import external_eval
import external_summary
import holdout
import qwengine_build as build
import retrieval_check
import sparkles_check as other
import summarize
import trace_check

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
FILES = {
    "draft": {
        "config.json": [
            2072,
            "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
        ],
        "model.safetensors": [
            790326352,
            "1dc446af1e92714af8649fbd5e8b256142aa32c189a2a040439a8a51637b5157",
        ],
    },
    "target": {
        "config.json": [
            26083,
            "a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7",
        ],
        "model-00001-of-00011.safetensors": [
            4320101152,
            "97f0dd0f5bd57b27345075ab56c42be1213d11007624b1a67becfbf2f1ca6785",
        ],
        "model-00002-of-00011.safetensors": [
            4320101160,
            "1bbb28bf613fc50dd1eb4947322dbbb8f7cfd7782f8a60724f4bf27dc002c51f",
        ],
        "model-00003-of-00011.safetensors": [
            4320101160,
            "f0e4fa534deca96f9015a48a87cb7f1fe57a65e1a8d966656a9278a4fd21ee95",
        ],
        "model-00004-of-00011.safetensors": [
            4320101168,
            "8e2681565ad4130a3efe4caefc5035480646151cbb0207b3249bd36ef45842a5",
        ],
        "model-00005-of-00011.safetensors": [
            3200074952,
            "276579cc13816314a43dd19b2e930fcb5491f8960f2b33b8baf1e068739c64f7",
        ],
        "model-00006-of-00011.safetensors": [
            5001858732,
            "bcb45ebcd119c37f75f3282512caf57fede6b30ddedac0638364cedb96817138",
        ],
        "model-00007-of-00011.safetensors": [
            5003655704,
            "719425c21ff67eec4d1c1190cb02b274653e2dbf3f7de7c122cb017b4152c7a4",
        ],
        "model-00008-of-00011.safetensors": [
            4985053736,
            "6a12e0bb14fd36c2133638439243f2a267e4c7643e8f48c9a88c57beac795212",
        ],
        "model-00009-of-00011.safetensors": [
            5003360472,
            "61d195c8d1fbe4a82f63a414e9fce8292915af41fcaff975d91468a18c305981",
        ],
        "model-00010-of-00011.safetensors": [
            4783456968,
            "a95b32c91593c03da10a66958219d76e9f160228ec5cb15e14ecc87ff2a636d8",
        ],
        "model-00011-of-00011.safetensors": [
            1620050576,
            "cb2872399943d92b975438b7f86489683bcd9f1a90a744fe869ca0e6ff0452e4",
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
SOURCES = other.GRADERS | {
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
    ev.check(
        re.fullmatch("[a-f0-9]{40}", rev) and source.keys() == SOURCES,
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
    other.seal(d)
    reference, stock = other.controls(panel)
    trace_check.environment(d, reference)
    provenance(d, mode, git)
    ev.check(type(d["load_ns"]) is int and d["load_ns"] > 0, "Invalid model load")
    for key in ("start", "end"):
        meter(d[key], mode, stock[0], 64)
        ev.check(d[key]["prompt_tokens"] == stock[0]["prompt_tokens"], "Wrong warmup")
    for m, r in zip(d["public"], stock, strict=True):
        meter(m, mode, r, 512)
        ev.check(
            all(m[k] == r[k] for k in ("input_sha256", "tag", "kind", "prompt_tokens")),
            "Different public prompt",
        )
        if m["output_sha256"] == r["output_sha256"]:
            ev.check(m["output_tokens"] == r["output_tokens"], "Wrong public count")
    labels = d["answers"]
    other.seal(labels)
    ev.check(
        labels["drivers"] == {k: d["sources"][k] for k in other.GRADERS}
        and labels["setup"] == d["setup"]
        and labels["engine"] == "qwengine-" + mode
        and labels["input_ids"] == holdout.INPUT_SHA,
        "Changed evaluation",
    )
    ev.sha(labels["workload"])
    result = external_summary.compare(labels["results"], reference["results"])
    for m, r in zip(d["clocks"], labels["results"], strict=True):
        meter(m, mode, r, holdout.LIMITS[r["task"]])
        other.compare_timing(m, r)
    if mode != "base":
        for cohort in (d["public"], d["clocks"]):
            ev.check(sum(m["accepted"] for m in cohort) > 0, "Draft never used")
    return result


def regrade(d, mode, root, private, source):
    ev.check(
        external_summary.grade(root, private / (mode + ".json")) == d["answers"],
        "Regrade differs",
    )
    for r, m in zip(external_eval.prepare(root), d["clocks"], strict=True):
        ev.check(len(r["ids"]) == m["prompt_tokens"], "Changed request length")
    public = engines.workload(root, source)["public"]["samples"]
    anchor = dict(public[0], n=64)
    for row, sample, stats in zip(
        [anchor, *public, anchor],
        ev.read(private / (mode + "-public.json")),
        [d["start"], *d["public"], d["end"]],
        strict=True,
    ):
        external_eval.check(row, sample)
        ids = sample["output"]
        ev.check(
            stats["output_sha256"] == engines.digest(ids)
            and stats["prompt_tokens"] == len(row["ids"])
            and stats["output_tokens"] == len(ids)
            and stats["total_ns"] / 1e6 == sample["total_ms"]
            and stats["eos"] == (ids[-1] in engines.STOPS),
            "Different public sequence",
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
        **{
            k: sum(m[k] for m in items)
            for k in ("rounds", "plain", "speculative", "drafted", "accepted")
        },
    }


def report(a):
    base, stock = other.controls(a.panel)
    controls = other.controls_with_time(base, a.panel, a.git)
    detail = {}
    summary = []
    public = []
    signatures = []
    series = {}
    for name in ("reference", "ring-mid"):
        labels, timers = controls[name]
        series[name] = (labels, [m["total_ns"] / 1e6 for m in timers])
    peer = ev.read(a.panel / "sparkles" / "df.json")
    other.audit(peer, "df", a.panel, git=a.git)
    series["sparkles-df"] = (
        peer["answers"]["results"],
        [m["total_ns"] / 1e6 for m in peer["clocks"]],
    )
    for mode in MODES:
        d = ev.read(a.folder / (mode + ".json"))
        detail[mode] = audit(d, mode, a.panel, git=a.git)
        if a.regrade:
            regrade(d, mode, *a.regrade)
        signatures.append(
            (
                d["setup"]["build"],
                d["sources"],
                d["commit"],
                d["answers"]["workload"],
                [m["prompt_tokens"] for m in d["clocks"]],
            )
        )
        detail[mode]["anchor_same"] = (
            d["start"]["output_sha256"] == d["end"]["output_sha256"]
        )
        for kind in ("all", *sorted({r["kind"] for r in stock})):
            pairs = [
                (x, y)
                for x, y in zip(d["public"], stock, strict=True)
                if kind == "all" or x["kind"] == kind
            ]
            public.append(
                {
                    "mode": mode,
                    "kind": kind,
                    **stats([x for x, _ in pairs]),
                    "matching_bf16": sum(
                        x["output_sha256"] == y["output_sha256"] for x, y in pairs
                    ),
                }
            )
        labels = d["answers"]["results"]
        ms = [m["total_ns"] / 1e6 for m in d["clocks"]]
        series["qwengine-" + mode] = (labels, ms)
        for task in answer_time.TASKS:
            rows = [
                m
                for m, r in zip(d["clocks"], labels, strict=True)
                if task == "all" or r["task"] == task
            ]
            summary.append(
                {
                    "mode": mode,
                    "task": task,
                    **answer_time.measure(base["results"], labels, ms, task),
                    **stats(rows),
                }
            )
    ev.check(
        all(sig == signatures[0] for sig in signatures),
        "Cross-mode provenance mismatch",
    )
    core = series["qwengine-base"][0]
    for mode in ("mtp", "df"):
        values = series["qwengine-" + mode][0]
        detail[mode]["versus_base"] = {
            "same_ids": sum(
                x["output_sha256"] == y["output_sha256"]
                for x, y in zip(core, values, strict=True)
            ),
            **ev.transitions(core, values),
        }
    detail["versus_w3"] = answer_time.gains(
        {
            "reference": series["ring-mid"],
            **{k: v for k, v in series.items() if k != "reference"},
        }
    )
    for name, s in (
        ("summary.csv", other.table(summary)),
        ("public.csv", other.table(public)),
        (
            "comparisons.json",
            json.dumps(detail, indent=2, allow_nan=False, sort_keys=True) + "\n",
        ),
    ):
        dst = a.folder / name
        if a.write:
            dst.write_bytes(s.encode())
        ev.check(dst.read_bytes() == s.encode(), "Stale " + name)
    print("Verified qwengine", len(MODES), "modes x 24 + 450 outputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, default=OUT, nargs="?")
    p.add_argument("--panel", type=Path, default=ev.OUT.parent)
    p.add_argument("--write", action="store_true")
    p.add_argument("--git", action="store_true")
    p.add_argument("--regrade", nargs=3, type=Path)
    report(p.parse_args())
