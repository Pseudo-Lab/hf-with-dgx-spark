"""Compare two Qwen4 policies through the offline HF loader with full logit proofs.

Run one trial per fresh process. Only numeric records and digests leave the
driver. No checkpoint writes, old Hub cache, network or repository uploads.
"""

import argparse
import contextlib
import io
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "kernels/gb10-qwen4-lowbit")]
import basalt_fixtures as fixtures
import basalt_speed_check as speed
import check_hf_spark as snapshot
import evidence as ev
import retrieval_check
import search_check
import spark_profile_check as spark

OUT = ev.OUT.parent / "hf-wide"
ORDER = ("base", "wide", "wide", "base")
CASES = ("conv", "struct", "prose")
SAMPLES = CASES + CASES[::-1]
W3 = "2b7442297918b5ac7df27943d234339dc1194cb8fc778921ce0b5c37dbb176ae"
SOURCES = spark.SOURCES | {
    "basalt_fixtures.py",
    "basalt_speed_run.py",
    "cycle_width_run.py",
    "src/linked_commit.rs",
    "src/routes.rs",
    *{
        "torch-ext/gb10_qwen4_lowbit/" + x + ".py"
        for x in (
            "target",
            "stream",
            "draft",
            "early_grams",
            "linked_commit",
            "narrow_int8",
            "ple_panel",
            "preflight_bits",
            "wide_suffix",
        )
    },
}
STATS = ("verification_blocks", "verified_proposals", "matches", "periodic_blocks")


def anchor(inputs, mode):
    ref = spark.gold(inputs, mode)
    if mode == "bf16":
        return ref
    d = ev.read(inputs / "basalt-speed/mtp.json")
    ev.check(
        d["verified"]
        == W3
        == ev.fingerprint({k: x for k, x in d.items() if k != "verified"})
        and d["source"] == ref["source"]
        and d["proof"]["struct"] == ref["proof"]["struct"],
        "Changed W3 fixtures",
    )
    return d


SHORT = ("norm", "mixer", "both")


START_WIDTHS = (32, 32, 64, 64, 128, 256, 512, 1024)


def expectations(arm):
    ev.check(arm in ("wide", "start"), "Unknown preflight policy")
    widths = START_WIDTHS
    fast = arm == "start"
    return {
        "warmups": [1 if fast else 2 for _ in widths],
        "forwards": 3 * len(widths),
        "steps": max(widths),
        "comparisons": sum(widths),
        "status_reads": max(widths) if fast else sum(widths),
        "bf16_logit_bytes": ev.V * sum(w * (w + 1) for w in widths),
    }


def check_start(data, arm, elapsed):
    previous = expectations(arm)
    ev.check(
        type(data) is dict
        and set(data) == {*previous, "ns"}
        and all(type(data[k]) is type(v) and data[k] == v for k, v in previous.items())
        and all(type(n) is int for n in data["warmups"])
        and type(data["ns"]) is int
        and 0 < data["ns"] < elapsed,
        "Changed preflight work, comparisons or timing",
    )


def expected_reads(command, sizes):
    """The fast startup option also composes with job and layout changes."""
    return sizes if "--fast-preflight" in command else [1] * sum(sizes)


def observe_start(api, stack, d):
    """Count completed comparisons, reads and actual pre-capture forwards."""
    from importlib import import_module
    from time import perf_counter_ns
    from unittest.mock import patch

    import torch

    target = import_module(api.__name__ + ".target")
    test = import_module(api.__name__ + ".preflight")
    prefix = import_module(api.__name__ + ".preflight_bits")._Prefix
    capture, forward = target.Block._capture, target.forward
    shared, compare, finish = test.shared, prefix.check, prefix.finish
    warmups = []
    checked = []
    reads = []

    def observe(block, taps):
        if not block._direct:
            return capture(block, taps)
        count = 0

        def counted(*a, **kw):
            nonlocal count
            count += 1
            return forward(*a, **kw)

        with patch.object(target, "forward", counted):
            capture(block, taps)
        warmups.append((block.width, count - 1))

    def bits(obj, runner, cache, actual, expected):
        compare(obj, runner, cache, actual, expected)
        ev.check(
            actual.dtype == torch.bfloat16
            and actual.shape == (actual.size(0), 1, ev.V),
            "Unexpected preflight output",
        )
        checked.append(actual.size(0))

    def read(obj):
        n = obj.pending
        finish(obj)
        reads.append(n)

    def group(runner, blocks, trace):
        widths = [b.width for b in blocks]
        ev.check(
            "startup" not in d
            and widths == list(START_WIDTHS)
            and sorted(w for w, _ in warmups) == widths,
            "Changed preflight graph set",
        )
        index = len(trace)
        clock = perf_counter_ns()
        shared(runner, blocks, trace)
        elapsed = perf_counter_ns() - clock
        records = trace[index:]
        sizes = [sum(w >= i for w in widths) for i in range(1, max(widths) + 1)]
        ev.check(
            [r["commits"] for r in records] == widths
            and [r["reference_steps"] for r in records]
            == [1024] + [0] * (len(widths) - 1)
            and all(r["forwards"] == 3 for r in records)
            and checked == [i for i, n in enumerate(sizes, 1) for _ in range(n)]
            and reads == expected_reads(d["command"], sizes),
            "Missing live prefix, comparison or status read",
        )
        d["startup"] = {
            "ns": elapsed,
            "warmups": [n for _, n in sorted(warmups)],
            "forwards": sum(r["forwards"] for r in records),
            "steps": sum(r["reference_steps"] for r in records),
            "comparisons": len(checked),
            "status_reads": len(reads),
            "bf16_logit_bytes": sum(checked) * 2 * ev.V,
        }

    for owner, name, fn in (
        (target.Block, "_capture", observe),
        (prefix, "check", bits),
        (prefix, "finish", read),
        (test, "shared", group),
    ):
        stack.enter_context(patch.object(owner, name, fn))


def schedule(arm):
    """Forty layers, one verifier for each eligible width."""
    ev.check(
        arm in ("jobs", "vectors", "wide", "expert", "broad"), "Unexpected job strategy"
    )
    return {
        "compact_wide": 120 if arm == "wide" else 0,
        **{
            f"rank_jobs_{n}": 40 if arm in ("jobs", "vectors") else 0
            for n in (256, 512, 1024)
        },
        **{f"expert_jobs_{n}": 40 if arm == "expert" else 0 for n in (256, 512, 1024)},
        **{f"broad_jobs_{n}": 40 if arm == "broad" else 0 for n in (256, 512, 1024)},
    }


def broad_kernels(mode, arm):
    """Audit both projections, independent of the observed planner name."""
    ev.check(mode in snapshot.PINS, "Unknown expert format")
    return {
        prefix + part: 120 if arm == "broad" and match == mode else 0
        for prefix, match in (
            ("capture_broad_", "bf16"),
            ("w3_broad_tiles_", "w3-shared"),
        )
        for part in ("up", "down")
    }


PANELS = ("compact", "prepared")


def panel_kernels(mode, arm):
    """Count 1+2+4+8 waves of 128 at the four fixed verifier widths."""
    ev.check(mode in snapshot.PINS, "Unexpected mode")
    ev.check(mode == "bf16" or arm not in PANELS, "Expected lossless attention")
    chosen = arm if arm in PANELS else "standard"
    return {
        "bf16_" + ("" if layout == "standard" else layout + "_") + side + "128": (
            15 * layers if mode == "bf16" and chosen == layout else 0
        )
        for layout in ("standard", *PANELS)
        for side, layers in (("joint", 30), ("query", 10), ("out", 40))
    }


def job_kernels(mode, arm):
    ev.check(arm != "vectors" or mode == "bf16", "Expected BF16 vector jobs")
    return (
        panel_kernels(mode, arm)
        | schedule("wide" if arm == "start" or arm in PANELS else arm)
        | broad_kernels(mode, arm)
        | {
            "capture_vector_tiled_" + side: 120 if arm == "vectors" else 0
            for side in ("up", "down")
        }
    )


# Both controls retain the exact original projection for widths below 128.
RESIDENT = ("keep-attention", "keep-both", "keep-vocab")


def prepared(mode, arm):
    ev.check(
        mode in snapshot.PINS and arm in ("wide", *RESIDENT), "Bad preparation arm"
    )
    return arm in ("keep-attention", "keep-both"), arm in ("keep-vocab", "keep-both")


def resident_kernels(mode, arm):
    """Cross-check both used and bypassed kernels in 15 captured waves."""
    attention, vocab = prepared(mode, arm)
    signed = mode == "w3-shared"
    counts = job_kernels(mode, "prepared" if not signed and attention else "wide")
    for side, base, layers in (
        ("joint", "z_panel_i8_quad_2048_128", 30),
        ("query", "panel_i8_query_2048_128", 10),
        ("out", "panel_i8_quad_4096_128", 40),
    ):
        counts[base] = 15 * layers if signed and not attention else 0
        counts[f"i8_prepared_{side}128"] = 15 * layers if signed and attention else 0
    counts["vocab4_d128"] = 15 if signed and not vocab else 0
    counts["vocab12_d128"] = 15 if not signed and not vocab else 0
    counts["vocab_prepared_d128"] = 15 if vocab else 0
    return counts


class Choice(NamedTuple):
    """One start check, one expert schedule and one weight layout."""

    start: str
    jobs: str
    layout: str

    def check(self, mode):
        ev.check(
            mode in snapshot.PINS and self.start in ("wide", "start"),
            "Invalid precision or startup policy",
        )
        ev.check(
            self.jobs in ("wide", "jobs", "expert", "broad", "vectors")
            and self.layout in ("wide", "compact", *RESIDENT),
            "Invalid job or layout",
        )
        ev.check(
            mode == "bf16" or self.jobs != "vectors" and self.layout != "compact",
            "BF16-only choice in W3",
        )
        return self


class Combination(NamedTuple):
    """A fixed pair of policies, selected before collecting new timings."""

    bf16: Choice
    w3: Choice

    def parts(self, mode):
        return (self.bf16 if mode == "bf16" else self.w3).check(mode)

    def kernels(self, mode, arm):
        if arm == "wide":
            return resident_kernels(mode, arm)
        ev.check(arm == "combined", "Unknown combined arm")
        _, jobs, layout = self.parts(mode)
        # Each child also carries default counts for the other children.
        # Overlay the job map before choosing the final attention layout.
        counts = resident_kernels(mode, "wide" if layout == "compact" else layout)
        counts.update(job_kernels(mode, jobs))
        if mode == "bf16":
            policy = "prepared" if layout in ("keep-both", "keep-attention") else layout
            counts.update(panel_kernels(mode, policy))
        return counts


def observe_jobs(short):
    return isinstance(short, Combination) or short in ("jobs", "resident")


def track_start(short):
    return short == "start" or observe_jobs(short)


def expected_kernels(short, mode, arm):
    if isinstance(short, Combination):
        return short.kernels(mode, arm)
    return (
        resident_kernels(mode, arm) if short == "resident" else job_kernels(mode, arm)
    )


def order(short=None, mode=None):
    if isinstance(short, Combination):
        short.parts(mode)
        return ("wide", "combined", "combined", "wide")
    ev.check(
        short is None or short in SHORT or short in ("start", "jobs", "resident"),
        "Unknown wide comparison",
    )
    if short == "resident":
        one = ("wide", *RESIDENT)
        return one + one[::-1]
    if short == "jobs":
        one = ("wide", "start", "jobs", "expert", "broad")
        if mode == "bf16":
            one += ("vectors", *PANELS)
        return one + one[::-1]
    return ("wide", short, short, "wide") if short else ORDER


def sources(short):
    if isinstance(short, Combination):
        return sources("resident")
    if short == "resident":
        return sources("jobs") | {
            "src/int8_panel.rs",
            "spark_profile.py",
            "torch-ext/gb10_qwen4_lowbit/vocab_panel.py",
            "torch-ext/gb10_qwen4_lowbit/pairs.py",
            "torch-ext/gb10_qwen4_lowbit/lanes.py",
            "torch-ext/gb10_qwen4_lowbit/int8_panel.py",
            "torch-ext/gb10_qwen4_lowbit/symmetric.py",
            "torch-ext/gb10_qwen4_lowbit/packing.py",
            "torch-ext/gb10_qwen4_lowbit/lossless.py",
        }
    if short == "jobs":
        return sources("start") | {
            "src/ranked_routes.rs",
            "src/tile_vectors.rs",
            "src/bf16_panel.rs",
            "src/exponent.rs",
            "src/paired_panel.rs",
            "src/qkv.rs",
            "src/rows.rs",
            "torch-ext/gb10_qwen4_lowbit/bf16_panel.py",
            "torch-ext/gb10_qwen4_lowbit/qkv.py",
            "src/tiled.rs",
            "torch-ext/gb10_qwen4_lowbit/w3.py",
            "torch-ext/gb10_qwen4_lowbit/exponent.py",
            "torch-ext/gb10_qwen4_lowbit/moe.py",
            "torch-ext/gb10_qwen4_lowbit/front.py",
            "torch-ext/gb10_qwen4_lowbit/ranked_routes.py",
        }
    if short == "start":
        return SOURCES | {
            "src/preflight.rs",
            "torch-ext/gb10_qwen4_lowbit/preflight.py",
            "torch-ext/gb10_qwen4_lowbit/front.py",
        }
    if not short:
        return SOURCES
    return SOURCES | {
        "hc_tail_run.py",
        "src/hc_tail.rs",
        "torch-ext/gb10_qwen4_lowbit/hc_tail.py",
        "torch-ext/gb10_qwen4_lowbit/hyper.py",
    }


def command(mode, arm, short=None):
    if arm == "combined":
        ev.check(isinstance(short, Combination), "Missing policy")
        cmd = command(mode, "wide")
        for part in short.parts(mode):
            if part != "wide":
                cmd.extend(command(mode, part)[2:])
        return cmd
    if arm in RESIDENT:
        attention, vocab = prepared(mode, arm)
        cmd = command(mode, "wide")
        if attention:
            cmd += (
                ["--prepare-int8"]
                if mode == "w3-shared"
                else ["--bf16-panel", "prepared"]
            )
        if vocab:
            cmd.append("--prepare-vocab")
        return cmd
    if arm in PANELS:
        ev.check(mode == "bf16", "Expected BF16 projection panels")
        return command(mode, "wide") + ["--bf16-panel", arm]
    if arm == "vectors":
        ev.check(mode == "bf16", "Expected BF16 vector jobs")
        return command(mode, "wide") + ["--bf16-tile-vectors"]
    if arm == "broad":
        return command(mode, "wide") + ["--expert-64"]
    if arm == "expert":
        return command(mode, "wide") + ["--expert-major"]
    if arm == "jobs":
        return command(mode, "wide") + ["--ranked-jobs"]
    if arm == "start":
        return command(mode, "wide") + ["--fast-preflight"]
    if arm in SHORT:
        return command(mode, "wide") + ["--short-residual", arm]
    ev.check(arm in ORDER, "Unexpected arm")
    profile = "bf16" if mode == "bf16" else "w3"
    return (
        ["--spark-1024", profile]
        if arm == "wide"
        else ["--spark", profile, "--reuse-preflight"]
        + ([] if profile == "bf16" else ["--linked-shared"])
    )


def expected(ref, mode, arm, short=None):
    if arm == "combined":
        ev.check(isinstance(short, Combination), "Missing policy")
        cfg = expected(ref, mode, "wide")
        for part in short.parts(mode):
            if part != "wide":
                extra = expected(ref, mode, part)
                ev.check(
                    all(cfg[k] == extra[k] for k in cfg.keys() & extra.keys()),
                    "Incompatible command settings",
                )
                cfg.update(extra)
        return cfg
    args = spark.expected(ref, mode)
    if arm in RESIDENT:
        attention, vocab = prepared(mode, arm)
        if attention:
            if mode == "w3-shared":
                args.update(prepared_int8_bytes=2516582400)
            else:
                args.update(bf16_panel="prepared", bf16_panel_bytes=2516582400)
        if vocab:
            args.update(prepared_vocab_bytes=248320 * 2048 * 2)
    for k in (*STATS, "paired_steps"):
        del args[k]
    args.update(reuse_preflight=True)
    if arm in SHORT:
        args.update(short_residual=arm)
    if arm == "start":
        args.update(fast_preflight=True)
    if arm in PANELS:
        args.update(
            bf16_panel=arm, bf16_panel_bytes=0 if arm == "compact" else 2516582400
        )
    if arm == "vectors":
        args.update(bf16_tile_vectors=True)
    if arm in ("jobs", "vectors"):
        args.update(ranked_jobs=True)
    if arm == "broad":
        args.update(expert_64=True)
    if arm in ("expert", "broad"):
        args.update(expert_major=True)
    if (
        arm
        in ("wide", "start", "jobs", "vectors", "expert", "broad", *PANELS, *RESIDENT)
        or arm in SHORT
    ):
        args.update(
            cycle_width=1024,
            linked_shared=True,
            linked_rows="fused",
            linked_ple=True,
            qsa_fixed=8,
            device_preflight=True,
            share_preflight=True,
            draft_graphs=23,
            linked_commit_plans=8,
        )
        if mode == "bf16":
            args.update(graph_grams="recent", ahead_grams=True)
        else:
            args.update(narrow_int8=True, w3_narrow=list(range(2, 9)))
    return args


def route(trace):
    history = trace["history"]
    return {
        "verification_blocks": len(history),
        "verified_proposals": sum(t[1] for t in history),
        "matches": sum(t[2] for t in history),
        "periodic_blocks": len(trace["cycles"]),
        "largest": max(t[1] + 1 for t in history),
        "paired_steps": len(trace["paired"]),
        "cycles1024": sum(t[1] == 1023 for t in history),
        "sha256": ev.fingerprint(trace),
    }


def check_path(path, n, arm):
    ev.sha(path["sha256"])
    ev.check(
        set(path) == {*STATS, "largest", "paired_steps", "cycles1024", "sha256"}
        and all(type(v) is int and v >= 0 for k, v in path.items() if k != "sha256"),
        "Bad dispatch record",
    )
    steps, proposed, accepted, count = (path[k] for k in STATS)
    maximum = path["largest"]
    ev.check(
        2
        <= maximum
        <= (
            1024
            if arm
            in (
                "wide",
                "start",
                "jobs",
                "vectors",
                "expert",
                "broad",
                *PANELS,
                *RESIDENT,
                "combined",
            )
            or arm in SHORT
            else 128
        )
        and 0 < steps <= proposed <= (maximum - 1) * steps
        and accepted <= proposed
        and n - 2 <= accepted + steps <= n - 1
        and path["cycles1024"] <= count <= steps
        and (maximum == 1024) == bool(path["cycles1024"])
        and path["paired_steps"] <= steps,
        "Wrong verified prefix lengths",
    )
    return path


def rate(row, key, p, path):
    ev.check(
        row["key"] == key
        and row["cache"] == ev.fingerprint(p["cache"])
        and row["output"] == p["output"]
        and row["route"] == ev.fingerprint(path),
        "Different timed generation",
    )
    return speed.rates(row, p["tokens"], key)


def filename(mode, i):
    return f"{mode}-{i}.json"


def audit(d, inputs, mode, i, git, short=None):
    ref = spark.gold(inputs, mode)
    source = anchor(inputs, mode)
    arm = order(short, mode)[i]
    if observe_jobs(short):
        ev.check(
            d["jobs"] == (expected_kernels(short, mode, arm))
            and all(type(v) is int for v in d["jobs"].values()),
            "Wrong wide graph capture",
        )
    if short in SHORT:
        import hc_tail_run as blocks

        blocks.check_graphs(mode, arm if arm in SHORT else None, d["captures"])
        if arm in SHORT:
            blocks.audit(d["micro"], mode)
        else:
            ev.check("micro" not in d, "Unexpected microbenchmark")
    ev.check(
        mode in snapshot.PINS
        and d["mode"] == mode
        and d["index"] == i
        and d["arm"] == arm
        and d["command"] == command(mode, arm, short)
        and d["anchor"] == source["verified"]
        and d["fixtures"] == source["fixtures"]
        and d["source"] == ref.get("source"),
        "Wrong arm or reference",
    )
    retrieval_check.provenance(d, ref, sources(short), git, builds=search_check.BUILDS)
    snapshot.settings(d, mode, git)
    sha = d["hub"]["revision"]
    ev.sha(d["driver_sha256"])
    ev.check(
        all(m["kernel"]["commit"] == sha for m in d["build"].values())
        and (
            not git
            or d["driver_sha256"]
            == snapshot.summarize.historical(sha, Path(__file__).resolve())
        ),
        "Mixed or different builds",
    )
    ev.check(
        d["proof"] == {k: source["proof"][k] for k in CASES}
        and set(d["paths"]) == set(CASES),
        "Different output, stop, complete logits, or final cache",
    )
    paths = d["paths"]
    for k, p in d["proof"].items():
        check_path(paths[k], p["tokens"], arm)
    cli = d["cli"]
    p = d["proof"]["struct"]
    ev.check(
        cli["output"] == p["output"]
        and cli["tokens"] == p["tokens"]
        and cli["path"] == paths["struct"]
        and cli["settings"] == expected(ref, mode, arm, short),
        "Changed first request or configuration",
    )
    prompt = cli["total_seconds"]
    ev.check(
        all(
            type(cli[k]) is float and math.isfinite(cli[k]) and cli[k] > 0
            for k in ("ttft_seconds", "decode_tok_s", "total_seconds")
        )
        and cli["ttft_seconds"] + (p["tokens"] - 1) / cli["decode_tok_s"]
        <= prompt + 1e-5
        and type(d["until_output_ns"]) is int
        and d["until_output_ns"] > prompt * 1e9,
        "Bad end-to-end clocks",
    )
    ev.check(
        type(d["peak"]) is type(d["reserved"]) is int
        and 0 < d["peak"] <= d["reserved"] < 93 << 30,
        "Inconsistent CUDA allocation",
    )
    ev.check(len(d["timings"]) == len(SAMPLES), "Missing repeated cases")
    for k, rec in zip(SAMPLES, d["timings"], strict=True):
        rate(rec, k, d["proof"][k], paths[k])
    result = {}
    if track_start(short):
        policy = "start" if arm == "start" else "wide"
        if arm == "combined":
            policy = short.parts(mode).start
        check_start(d["startup"], policy, d["until_output_ns"] - prompt * 1e9)
        result["preflight_s"] = d["startup"]["ns"] / 1e9
    for k in (*CASES, "all"):
        keys = [k] if k != "all" else CASES
        t = sum(row["total_ns"] for row in d["timings"] if row["key"] in keys)
        result[k + "_tps"] = sum(d["proof"][x]["tokens"] for x in keys) * 2e9 / t
    return {
        "arm": arm,
        "index": i,
        "first_s": prompt,
        "to_output_s": d["until_output_ns"] / 1e9,
        "first_tok_ms": cli["ttft_seconds"] * 1e3,
        "first_tps": p["tokens"] / prompt,
        "setup_and_cli_s": d["until_output_ns"] / 1e9 - prompt,
        **result,
        "peak": d["peak"],
        "reserved": d["reserved"],
    }


def report(folder, inputs, git, short=None):
    common = None
    table = {}
    for mode in snapshot.PINS:
        schedule = order(short, mode)
        rows = []
        runs = []
        for i in range(len(schedule)):
            d = ev.read(folder / filename(mode, i))
            rows.append(audit(d, inputs, mode, i, git, short))
            same = (
                d["build"],
                d["sources"],
                d["hub"]["counts"],
                d["hub"]["sources"],
                d["driver_sha256"],
            )
            if common is None:
                common = same
            ev.check(common == same, "Inconsistent kernel set")
            runs.append(d)
        for a in range(len(schedule) // 2):
            b = len(schedule) - 1 - a
            ev.check(
                runs[a]["paths"] == runs[b]["paths"],
                "Verification changed between processes",
            )
        n = sum(p["tokens"] for p in runs[0]["proof"].values())
        table[mode] = {"tokens": n, "logits": n * ev.V, "rows": rows}
        if track_start(short):
            ev.check(
                all(runs[0]["paths"] == r["paths"] for r in runs[1:]),
                "Changed target workload",
            )
        if short in SHORT:
            import hc_tail_run as blocks

            ev.check(
                runs[0]["paths"] == runs[1]["paths"]
                and runs[1]["captures"] == runs[2]["captures"],
                "Different target workload",
            )
            table[mode]["blocks"] = blocks.compare(
                [d["micro"] for d in runs if d["arm"] == short], mode
            )
            table[mode]["captures"] = runs[1]["captures"]
        for arm in dict.fromkeys(schedule):
            records = [r for r in rows if r["arm"] == arm]
            table[mode][arm] = {
                k: (
                    len(records) / sum(1 / r[k] for r in records)
                    if k.endswith("_tps")
                    else sum(r[k] for r in records) / len(records)
                )
                for k in records[0]
                if k not in ("index", "arm", "peak", "reserved")
            }
    return {
        "counts": common[2],
        "revision": common[0][snapshot.ORDER[0]]["kernel"]["commit"],
        "profiles": table,
    }


def measure(a, *, extend=None, validate=None):
    if "kernels" in sys.modules or "huggingface_hub" in sys.modules:
        raise RuntimeError("Use a fresh Python process")
    mode, i = a.measure, a.index
    ev.check(
        a.root
        and a.fixtures
        and ((a.cached is None) == (mode == "bf16"))
        and i is not None,
        "Choose a trial, checkpoint, fixtures and matching cache",
    )
    short = a.short
    ev.check(0 <= i < len(order(short, mode)), "Invalid index for requested policy")
    arm = order(short, mode)[i]
    a.folder.mkdir(parents=True, exist_ok=True)
    out = a.folder / filename(mode, i)
    pending = out.with_suffix(".pending")
    ev.check(not out.exists() and not pending.exists(), "Use a fresh output")
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp).resolve() / "hub"
        snapshot.hub.offline(tmp, cache)
        staged = snapshot.hub.stage(snapshot.hub.PACKAGES, cache)
        revision = staged[snapshot.ORDER[0]][1].name
        counts = snapshot.metadata(staged, revision)

        import accuracy
        import basalt_speed_run as base
        import cycle_width_run as cycle
        import generate
        import record as r
        import study
        import torch

        import kernels

        r.setup()
        source = anchor(a.inputs, mode)
        ref = spark.gold(a.inputs, mode)
        raw = fixtures.tokens(a.fixtures)
        load = snapshot.Loader(staged, snapshot.PINS[mode], kernels.get_kernel)
        cfg = command(mode, arm, short)
        d = r.named_environment(
            {k: retrieval_check.source(k) for k in sorted(sources(short))}
        )
        d.update(
            index=i,
            mode=mode,
            arm=arm,
            anchor=source["verified"],
            command=cfg,
            fixtures=fixtures.manifest(raw),
            source=study.file_hash(a.cached) if a.cached else None,
            build={
                p.name: study.experiment.check_build(p) for p in search_check.BUILDS
            },
            driver_sha256=study.file_hash(Path(__file__)),
            timings=[],
            proof={},
            paths={},
        )
        ev.check(
            d["fixtures"] == source["fixtures"] and d["source"] == ref.get("source"),
            "Different benchmark inputs",
        )
        buf = io.StringIO()

        def after(runner, tok, inputs):
            d["until_output_ns"] = r.clock() - start
            ev.check(
                runner.head is None
                and len(inputs) == 1
                and inputs[0].flatten().tolist() == raw["struct"],
                "Wrong first request",
            )
            if observe_jobs(short):
                expected_jobs = expected_kernels(short, mode, arm)
                d["jobs"] = {key: captured.count(key) for key in expected_jobs}
                ev.check(
                    d["jobs"] == expected_jobs, f"Unexpected route graph {d['jobs']}"
                )
            if short in SHORT:
                import hc_tail_run as blocks

                d["captures"] = blocks.counts(captured)
                blocks.check_graphs(mode, arm if arm in SHORT else None, d["captures"])
            first = route(cycle.trace(runner))
            (row,) = [
                json.loads(line)
                for line in buf.getvalue().splitlines()
                if line.startswith("{")
            ]
            wanted = expected(ref, mode, arm, short)
            ev.check(
                all(row[k] == first[k] for k in STATS)
                and len(row["paired_steps"]) == first["paired_steps"]
                and row.get("cycles1024", 0) == first["cycles1024"],
                "First dispatch diverged",
            )
            d["cli"] = {
                "settings": {k: row[k] for k in wanted},
                "path": first,
                "output": accuracy.digest(row["generated_ids"]),
                "tokens": len(row["generated_ids"]),
                **{
                    k: row[k] for k in ("total_seconds", "ttft_seconds", "decode_tok_s")
                },
            }
            study.equal(d["cli"]["settings"], wanted, "Profile changed")
            print(
                "first",
                mode,
                i,
                round(d["until_output_ns"] / 1e9, 3),
                round(row["total_seconds"], 4),
                file=sys.stderr,
                flush=True,
            )
            prompts = {
                k: torch.tensor([raw[k]], device="cuda", dtype=torch.long)
                for k in CASES
            }
            for k in SAMPLES:
                rec = base.timed(runner, prompts[k], source["proof"][k], k)
                path = route(cycle.trace(runner))
                study.equal(d["paths"].setdefault(k, path), path, "Changed dispatch")
                d["timings"].append(rec | {"key": k, "route": ev.fingerprint(path)})
                print(
                    "timed",
                    mode,
                    i,
                    k,
                    round(rec["total_ns"] / 1e9, 4),
                    file=sys.stderr,
                    flush=True,
                )
            # No reference generation, PyTorch target calls or score hashing
            # inside any of the preceding generation timers.
            for k, x in prompts.items():
                p = base.proof(runner, x, k, tok)
                study.equal(
                    p, source["proof"][k], "Changed complete scores, tokens or cache"
                )
                study.equal(
                    route(cycle.trace(runner)), d["paths"][k], "Different proof path"
                )
                d["proof"][k] = p
                print("exact", mode, i, k, p["tokens"], file=sys.stderr, flush=True)

            if arm in SHORT:
                d["micro"] = blocks.measure(runner, mode)
            if extend is not None:
                extend(runner, tok, d)

        captured = []

        def checked_load(name):
            api = load(name)
            if track_start(short) and name == "gb10-qwen4-lowbit":
                observe_start(api, stack, d)
            if (observe_jobs(short) or short in SHORT) and name == "gb10-qwen4-lowbit":
                nonlocal captured
                captured = stack.enter_context(api.front.observe(graph_only=True))
            return api

        sys.argv = [
            "generate.py",
            str(a.root),
            *cfg,
            *(["--cached", str(a.cached)] if a.cached else []),
            "--jsonl",
            "--prompt-ids",
            "--max-new-tokens",
            "8192",
            ",".join(map(str, raw["struct"])),
        ]
        torch.cuda.reset_peak_memory_stats()
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(buf):
            start = r.clock()
            generate.main(loader=checked_load, after_requests=after)
        d["hub"] = {
            "pin": snapshot.PINS[mode],
            "loaded": load.calls,
            "namespace": snapshot.hub.ORG,
            "offline": os.environ.get("HF_HUB_OFFLINE") == "1",
            "preflight": d["cli"]["settings"]["reuse_preflight"],
            "revision": revision,
            "counts": counts,
            "sources": snapshot.files(),
        }
        d.update(
            peak=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
        )
        d["verified"] = ev.fingerprint(d)
        r.save(pending, d)
        if validate is not None:
            validate(ev.read(pending))
        else:
            print(audit(ev.read(pending), a.inputs, mode, i, True, short))
        pending.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path)
    variant = p.add_mutually_exclusive_group()
    variant.add_argument(
        "--resident",
        dest="short",
        action="store_const",
        const="resident",
        help="Run the four combinations of retained attention and vocabulary panels in both orders.",
    )
    variant.add_argument(
        "--jobs",
        dest="short",
        action="store_const",
        const="jobs",
        help="Compare fast preflight, Rust job ordering, 32 or 64 slots, vector BF16 activations and eight-channel projections against one wide control.",
    )
    variant.add_argument(
        "--start",
        dest="short",
        action="store_const",
        const="start",
        help="Compare device preflight with one read per synthetic prefix.",
    )
    variant.add_argument(
        "--short",
        choices=SHORT,
        help="Hold the 1,024-token policy fixed and compare short residual kernels",
    )
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--measure", choices=snapshot.PINS)
    p.add_argument("--index", type=int, choices=range(16))
    for key in ("root", "fixtures", "cached"):
        p.add_argument("--" + key, type=Path)
    args = p.parse_args()
    if args.folder is None:
        args.folder = (
            OUT.with_name("hf-" + args.short)
            if args.short in ("start", "jobs", "resident")
            else OUT.with_name("hf-short-" + args.short)
            if args.short
            else OUT
        )
    if args.measure:
        measure(args)
    else:
        result = report(args.folder, args.inputs, args.git, args.short)
        dest = args.folder / "summary.json"
        if args.write:
            dest.write_text(
                json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            )
        ev.check(result == ev.read(dest), "Wrong summary")
        print(result["counts"], result["revision"])
