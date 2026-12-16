"""Measure single-request, greedy DecodeBench tasks without an HTTP server."""

import argparse
import importlib
from contextlib import ExitStack, nullcontext
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accuracy
import dash_check as check
import dash_inputs as spec
import evidence as ev
import public_original
import record as r
import retrieval_check
import search_check
import study


def proof(model, runner, inputs, limit, native):
    count = inputs.input_ids.shape[1]
    if native:
        ids, raw, scores, cache = r.native(model, inputs, limit, inspect=True)
        ev.check(
            torch.equal(raw.view(torch.int32), scores.view(torch.int32)),
            "Unexpected greedy postprocessing",
        )
        state = r.cached(cache)
    else:
        ids, logits = runner.generate(inputs.input_ids, limit, output_logits=True)
        raw = torch.cat(logits).view(len(ids), ev.V).float()
        state = r.from_runner(runner, count + len(ids) - 1)
    ev.check(
        raw.shape == (len(ids), ev.V)
        and torch.isfinite(raw).all()
        and raw.argmax(-1).tolist() == ids,
        "Different target argmax",
    )
    return {
        "tokens": len(ids),
        "output": accuracy.digest(ids),
        "eos": ids[-1] in accuracy.EOS,
        "logits": accuracy.checksum(raw),
        "cache": r.cache_stamp(state, count + len(ids) - 1),
    }


def probe64(model, runner, inputs, expected):
    """Replay the four-tile graph separately when both timed arms prefer eight."""
    runner.enable_suffix(True, wide=True, series=True, double=True, quad=True)
    ref = proof(model, runner, inputs, spec.LIMITS["code"], False)
    study.equal(ref, expected, "64-position code control")
    block = runner.blocks[64]
    return {
        "proof": ref,
        "expert_tile": block.expert_tile,
        "attn_tile": block.attn_tile,
        "rust_mixer": getattr(block, "rust_mixer", False),
        "events": [
            list(v)
            for v in zip(
                runner.drafted,
                runner.checked,
                runner.accepted,
                runner.copied,
                strict=True,
            )
        ],
    }


def timed(runner, source, limit, method, expected):
    wide_before = (
        runner.head.wide_projected
        if method in ("tiles", "panels", "octet", "attention")
        else 0
    )
    timer = r.b.TokenTimer()
    ids = source.input_ids
    start = r.clock()
    tokens, _ = runner.generate(ids, limit, streamer=timer)
    end = r.clock()
    n = len(tokens)
    ev.check(
        n == expected["tokens"]
        and len(timer.times) == n + 1
        and accuracy.digest(tokens) == expected["output"],
        "Changed timed output",
    )
    events = []
    if method != "reference":
        copies = (
            runner.copied
            if method
            in (
                "reuse",
                "wide",
                "series",
                "double",
                "quad",
                "tiles",
                "panels",
                "octet",
                "attention",
            )
            else [0] * len(runner.accepted)
        )
        events = [
            list(v)
            for v in zip(
                runner.drafted, runner.checked, runner.accepted, copies, strict=True
            )
        ]
        length = ids.shape[1] + n - 1
        stamp = r.cache_stamp(r.from_runner(runner, length), length)
        study.equal(stamp, expected["cache"], "timed target cache")
    return {
        "output": accuracy.digest(tokens),
        "tokens": n,
        "first_ns": timer.times[1] - start,
        "last_ns": timer.times[-1] - start,
        "total_ns": end - start,
        "events": events,
        **(
            {"wide_projected": runner.head.wide_projected - wide_before}
            if method in ("tiles", "panels", "octet", "attention")
            else {}
        ),
        **(
            {"series_blocks": runner.series_blocks}
            if method
            in ("series", "double", "quad", "tiles", "panels", "octet", "attention")
            else {}
        ),
        "cache": None if method == "reference" else ev.fingerprint(stamp),
    }


def prepare(root, data, native):
    if native:
        model = r.b.load_model(root)
        return model, nullcontext(public_original.Original(model)), None
    api, draft, att, rms = [
        kernels.get_local_kernel(p / "build") for p in search_check.BUILDS
    ]
    model = api.load_lossless(root, dense="extended")
    api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    policy = api.load_mtp(
        root,
        depth=7,
        adaptive=True,
        binary=draft,
        projection_bits=(8, 4),
        wide_suffix=data["mode"]
        in (
            "wide",
            "series",
            "double",
            "quad",
            "tiles",
            "panels",
            "octet",
            "attention",
        ),
        double_suffix=data["mode"]
        in ("double", "quad", "tiles", "panels", "octet", "attention"),
        quad_suffix=data["mode"] in ("quad", "tiles", "panels", "octet", "attention"),
        expert_tile=32
        if data["mode"] in ("tiles", "panels", "octet", "attention")
        else 8,
        rust_screen=data["mode"] in ("panels", "octet", "attention"),
        octet_suffix=data["mode"] in ("octet", "attention"),
        attn_tile=32 if data["mode"] == "attention" else 16,
    )
    data["draft_bytes"] = policy.nbytes
    active = api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        accelerated=True,
        draft=policy,
        screen_head=True,
        screen_bits=4,
        rust_gate_kv=True,
        retain_prefill=True,
        capacity=2048,
    )

    return model, active, importlib.import_module(api.__name__ + ".front")


def projections(captured):
    return [
        name.removeprefix("capture_")
        for name in captured
        if name.startswith("capture_")
    ]


def compare_graphs(runner, front, tiled, data):
    """Benchmark-only. Qualify the two controls once before any measured input."""
    wide = (32, 64)
    saved = {n: runner.blocks[n] for n in wide}
    controls = {}
    with front.observe() as captured:
        for n in wide:
            block = type(saved[n])(runner, n, (), expert_tile=8)
            runner._preflight(block)
            controls[n] = block
    data["projections"] = {"quad": projections(captured), "tiles": projections(tiled)}
    check.captures(data["projections"])
    return {"quad": controls, "tiles": saved}


def paired_attention(runner, front, first, data):
    """Compare projection tile size with identical 128-row coverage."""
    widths = (32, 64, 128)
    current = {n: runner.blocks[n] for n in widths}
    control = {}
    with front.observe() as baseline:
        for n in widths:
            block = type(current[n])(runner, n, (), expert_tile=32, attn_tile=16)
            runner._preflight(block)
            control[n] = block
    data["projections"] = {
        name: {
            "experts": projections(trace),
            "attention": [k for k in trace if k.startswith("panel_")],
        }
        for name, trace in (("octet", baseline), ("attention", first))
    }
    check.linked_panels(data["projections"])
    return {"octet": control, "attention": current}


def select(runner, mode, groups):
    octet = mode in ("octet", "attention")
    if groups is None and mode in ("tiles", "panels", "octet", "attention"):
        # The same loaded weights, attention and expert graphs serve both
        # passes. Only greedy selection chooses different preflighted graphs.
        runner._rust_screen = mode in ("panels", "octet", "attention")
        ev.check({8, 16, 32} <= runner.head.graphs.keys(), "Missing panel graph")
        mode = "quad"
    if groups is not None and octet:
        runner.blocks.update(groups[mode])
        runner.block = runner.blocks[128]
        ev.check(
            runner._rust_screen
            and runner.block.attn_tile == (32 if mode == "attention" else 16),
            "Wrong attention graph",
        )
        mode = "quad"
    elif groups is not None:
        runner.blocks.update(groups[mode])
        runner.block = runner.blocks[64]
        tile = 32 if mode == "tiles" else 8
        ev.check(
            all(
                block.expert_tile == (tile if n >= 32 else 8)
                for n, block in runner.blocks.items()
            ),
            "Unexpected verification graph",
        )
        mode = "quad"
    runner.enable_suffix(
        mode != "mtp",
        wide=mode in ("wide", "series", "double", "quad"),
        series=mode in ("series", "double", "quad"),
        double=mode in ("double", "quad"),
        quad=mode == "quad",
        octet=octet,
    )


def run(a):
    native = a.mode == "reference"
    dest = a.out / (a.mode + ".json")
    ev.check(not dest.exists(), "Use a new path")
    r.setup()
    base = ev.read(a.records / "reference.json")
    old = None if native else ev.read(a.out / "reference.json")
    if old:
        check.audit(old, base, None, git=True)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    series = a.mode in (
        "series",
        "double",
        "quad",
        "tiles",
        "panels",
        "octet",
        "attention",
    )
    if series:
        ev.check(
            tok.encode("0123456789", add_special_tokens=False) == list(range(15, 25)),
            "Expected Qwen4 decimal digit IDs",
        )
    modes = check.order(
        native,
        wide=a.mode
        in (
            "wide",
            "series",
            "double",
            "quad",
            "tiles",
            "panels",
            "octet",
            "attention",
        ),
        series=series,
        double=a.mode in ("double", "quad", "tiles", "panels", "octet", "attention"),
        quad=a.mode in ("quad", "tiles", "panels", "octet", "attention"),
        tiles=a.mode == "tiles",
        panels=a.mode == "panels",
        octet=a.mode in ("octet", "attention"),
        attention=a.mode == "attention",
    )
    cases = {}
    data = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    data.update(
        mode=a.mode,
        source=spec.SOURCE,
        reference=old["verified"] if old else None,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        prompts={},
        traces=ev.fingerprint(base["traces"]),
        proof={},
        runs=[],
    )
    for task, text in spec.prompts(a.prompts).items():
        inputs = r.q.encode(tok, text)
        cases[task] = inputs
        data["prompts"][task] = {
            "sha256": spec.digest(text),
            "ids": accuracy.digest(inputs.input_ids[0].tolist()),
            "length": inputs.input_ids.size(1),
        }
    model, active, front = prepare(a.root, data, native)
    with torch.inference_mode(), ExitStack() as context:
        groups = None
        if a.mode == "attention":
            with front.observe() as captured:
                runner = context.enter_context(active)
            groups = paired_attention(runner, front, captured, data)
        elif a.mode in ("panels", "octet"):
            with front.observe() as captured:
                runner = context.enter_context(active)
            data["projections"] = projections(captured)
            check.panel_capture(data["projections"], octet=a.mode == "octet")
        elif a.mode == "tiles":
            with front.observe() as captured:
                runner = context.enter_context(active)
            groups = compare_graphs(runner, front, captured, data)
        else:
            runner = context.enter_context(active)
        observed = r.native_stamp(model, tok) if native else r.runner_stamp(runner, tok)
        study.equal(observed, base["traces"], "control traces")
        for mode in dict.fromkeys(modes):
            if not native:
                select(runner, mode, groups)
            result = {}
            for task, inputs in cases.items():
                result[task] = proof(model, runner, inputs, spec.LIMITS[task], native)
                if old:
                    study.equal(
                        result[task],
                        old["proof"]["reference"][task],
                        task + " output, logits and cache",
                    )
                print("proof", mode, task, result[task]["tokens"], flush=True)
            data["proof"][mode] = result
            if a.mode == "attention":
                data.setdefault("probe64", {})[mode] = probe64(
                    model, runner, cases["code"], result["code"]
                )
        for index, mode in enumerate(modes):
            if not native:
                select(runner, mode, groups)
            samples = {}
            for task, inputs in cases.items():
                runner.generate(inputs.input_ids, 32, streamer=None)
                row = timed(
                    runner, inputs, spec.LIMITS[task], mode, data["proof"][mode][task]
                )
                samples[task] = row
                print("timed", index, mode, task, round(check.rate(row), 2), flush=True)
            row = {"method": mode, "samples": samples}
            if groups is not None or a.mode in ("panels", "octet", "attention"):
                row["expert_tiles"] = [
                    runner.blocks[n].expert_tile
                    for n in (
                        (16, 32, 64, 128)
                        if a.mode in ("octet", "attention")
                        else (16, 32, 64)
                    )
                ]
            if a.mode == "attention":
                row["attn_tiles"] = [
                    runner.blocks[n].attn_tile for n in (16, 32, 64, 128)
                ]
            data["runs"].append(row)
    data["verified"] = ev.fingerprint(data)
    check.audit(data, base, old, git=True)
    r.save(dest, data)
    print("verified", a.mode, data["verified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=[
            "reference",
            "suffix",
            "wide",
            "series",
            "double",
            "quad",
            "tiles",
            "panels",
            "octet",
            "attention",
        ],
    )
    for name in ("root", "records", "prompts", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
