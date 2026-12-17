"""Time fused residual injection and group RMSNorm on disjoint Qwen 4 prompts."""

import argparse
import importlib
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import evidence as ev
import expert_rows_run as core
import fused_residual_check as check
import record as r
import retrieval_check
import search_check
import study


def operator(api, att, binding, x, y, f, layer):
    ops = api.front.residual_norm
    small = importlib.import_module(api.__name__ + ".small")
    ev.check(ops._eligible(layer, x, y, f), "Expected supported residual operands")
    n = x.shape[1]
    weight = layer.weight
    data = {
        "operands": {
            name: r.checksum(t)
            for name, t in zip(
                ("x", "y", "f", "weight"), (x, y, f, weight), strict=True
            )
        },
        "order": check.MICRO,
        "ms": [],
    }

    def separate():
        from_join = small.join(x, y, f)
        return from_join, att.integration.norm._norm(
            from_join, weight, 2048, 1, 2048, 2048
        )

    def combined():
        return ops._run(binding, x, y, f, weight)

    joined = x + (y.unsqueeze(-2) * f.unsqueeze(-1)).flatten(-2)
    scaled = joined.float().unflatten(-1, (4, 2048))
    scaled = (
        scaled * torch.rsqrt(scaled.square().mean(-1, keepdim=True) + 1e-6)
    ).flatten(-2)
    norm = (scaled * (weight.float() + 1.0)).bfloat16()
    del scaled
    ref, answer = separate(), combined()
    data["elements"] = [t.numel() for t in answer]
    data["exact"] = [
        torch.equal(a.view(torch.int16), b.view(torch.int16))
        and torch.equal(b.view(torch.int16), c.view(torch.int16))
        for a, b, c in zip((joined, norm), ref, answer, strict=True)
    ]
    del joined, norm, ref, answer
    count = 0
    for arm in check.MICRO:
        task = combined if arm == "B" else separate
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        outputs = task()
        end.record()
        end.synchronize()
        count += int(arm == "B")
        data["ms"].append(start.elapsed_time(end))
        del outputs
    data["runs"] = {"residual_norm": count}
    check.operator(n, data)
    return data


def execute(api, att, arm, n, fn):
    with (
        att.rust_scan(arm != "T") as scans,
        att.pipelined_qsa(arm != "T") as qsa,
        att.fused_delta_prepare(arm != "T") as fusion,
        api.fused_residual(arm == "B") as join,
    ):
        row = fn()
    calls = {
        "scan": dict(scans),
        "qsa": dict(qsa),
        "fusion": dict(fusion),
        "join": dict(join),
    }
    ev.check(
        calls == check.calls(arm, n), f"Unexpected execution in {arm} at {n}: {calls}"
    )
    return row, calls


def measure(api, runner, att, key, stream, expected, save):
    n = int(key)
    start, digest = expected["input"]
    ids = stream[start : start + n]
    ev.check(ev.fingerprint(ids) == digest, "Wrong prompt")
    x = torch.tensor([ids], device="cuda", dtype=torch.int64)
    ops = {}
    if key in check.MEASURE:
        invoke = api.front._inject
        seen = []

        def observe(x, y, f, following=None):
            slot = len(seen)
            seen.append(following is not None)
            if slot in check.LAYERS:
                ops[str(slot)] = operator(api, att, runner.front, x, y, f, following)
            return invoke(x, y, f, following)

        with patch.object(api.front, "_inject", observe):
            runner._front(x)
        ev.check(seen == [True, False] + [True] * 78, "Unexpected residual handoff")
    for arm in "TAB":
        execute(api, att, arm, n, lambda: runner._front(x))
    result = {"input": expected["input"], "operators": ops, "runs": []}
    for arm in check.ORDER:
        row, calls = execute(
            api, att, arm, n, lambda: core.generate(runner, x, None, key)
        )
        row.update(arm=arm, calls=calls)
        ev.check(row["proof"] == expected["proof"], "Changed model output")
        result["runs"].append(row)
        print(
            key,
            arm,
            round(row["first_ns"] / 1e6, 3),
            round(row["total_ns"] / 1e6, 3),
            flush=True,
        )
        save(result)
    check.trial(key, result, expected)


@torch.inference_mode()
def run(a):
    r.setup()
    dest = a.folder / (a.profile + ".json")
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Choose a fresh output")
    refs, ctrl = check.references(a, a.profile)
    d = r.environment([retrieval_check.source(name) for name in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        control=ev.fingerprint(ctrl),
        model_cache=refs[3],
        steps=check.prior.STEPS,
        settings=check.prior.settings(a.profile),
        corpus=accuracy.WIKI_SHA,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        cases={},
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    stream = accuracy.corpus(tok)
    api, _, att, rms = dash.modules()
    if a.profile == "lossless-plus":
        model = api.load_lossless(a.root, dense="extended")
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        path = a.private / (a.profile + ".safetensors")
        study.equal(study.file_hash(path), refs[3], "Packed checkpoint")
        model = api.load_cache(a.root, path)
        api.prepare_(model)
    with (
        api.fused_residual(),
        api.decoder(model, att, rms=rms, **d["settings"]) as runner,
    ):
        for key in check.PROMPTS:

            def save(data, case=key):
                d["cases"][case] = data
                r.save(pending, d)

            measure(api, runner, att, key, stream, ctrl[key], save)
            torch.cuda.empty_cache()
    d["verified"] = ev.fingerprint(d)
    check.audit(d, refs, ctrl, a.profile, True)
    r.save(pending, d)
    pending.rename(dest)
    print("verified", a.profile, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.args(p)
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.prior.PROFILES)
    p.set_defaults(git=True)
    run(p.parse_args())
