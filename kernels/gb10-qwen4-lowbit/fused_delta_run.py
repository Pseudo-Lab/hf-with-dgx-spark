"""Time fused DeltaNet preparation on disjoint Qwen 4 prompts."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import evidence as ev
import expert_rows_run as core
import fused_delta_check as check
import record as r
import retrieval_check
import search_check
import study


def operator(att, fn, args, kwargs):
    p = att.integration.prefill
    n = args[0].size(1)
    ev.check(att.fused._raw(*args[:5]), "Expected packed activations")
    data = {
        "operands": {
            name: r.checksum(t)
            for name, t in zip(("q", "k", "v", "g", "beta"), args[:5], strict=True)
        },
        "order": check.MICRO,
        "ms": [],
    }
    with p.prompt.observe(equations=False):
        reference = fn(*args, **kwargs)
    with p.prompt.observe() as baseline:
        separate = fn(*args, **kwargs)
    ev.check(baseline == ["equations", "solve"], "Missing base implementation")
    with att.fused_delta_prepare() as hits:
        fused = fn(*args, **kwargs)
    ev.check(hits == {"fused_delta_prepare": 1}, "Missing fused implementation")
    data["elements"] = [x.numel() for x in fused[:5]]
    data["exact"] = [
        all(
            t.dtype == x.dtype == torch.float32
            and torch.equal(t.view(torch.int32), x.view(torch.int32))
            for t in (y, z)
        )
        for x, y, z in zip(reference[:5], separate[:5], fused[:5], strict=True)
    ]
    ev.check(all(data["exact"]), "Changed intermediate float32 bits")
    del fused, separate, reference
    torch.cuda.synchronize()
    count = 0
    for arm in check.MICRO:
        with att.fused_delta_prepare(arm == "B") as seen:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            y = fn(*args, **kwargs)
            end.record()
            end.synchronize()
            del y
        ev.check(
            seen == ({"fused_delta_prepare": 1} if arm == "B" else {}),
            "Missing dispatch",
        )
        count += seen["fused_delta_prepare"]
        data["ms"].append(start.elapsed_time(end))
    data["runs"] = {"fused_delta_prepare": count}
    check.operator(n, data)
    return data


def execute(att, arm, n, fn):
    with (
        att.rust_scan(arm != "T") as scans,
        att.pipelined_qsa(arm != "T") as qsa,
        att.fused_delta_prepare(arm == "B") as fusion,
    ):
        row = fn()
    calls = {"scan": dict(scans), "qsa": dict(qsa), "fusion": dict(fusion)}
    ev.check(
        calls == check.calls(arm, n), f"Unexpected execution in {arm} at {n}: {calls}"
    )
    return row, calls


def measure(runner, att, key, stream, expected, save):
    n = int(key)
    start, digest = expected["input"]
    ids = stream[start : start + n]
    ev.check(ev.fingerprint(ids) == digest, "Wrong prompt")
    x = torch.tensor([ids], device="cuda", dtype=torch.int64)
    ops = {}
    if key in check.MEASURE:
        layers = [
            i
            for i, layer in enumerate(runner.text.layers)
            if layer.layer_type == "linear_attention"
        ]
        ev.check(
            len(layers) == 30 and (layers[0], layers[-1]) == check.LAYERS,
            "Changed GDN layers",
        )
        p = att.integration.prefill
        # The one-time qualification also calls _prepare on a 257-token
        # synthetic sample. Complete it before counting model layers.
        ev.check(
            att.fused.qualified(att.fused._NAME, x.device),
            "Fused preparation failed its device check",
        )
        invoke = p._prepare
        seen = []

        def observe(*args, **kwargs):
            ev.check(
                len(seen) < len(layers) and args[0].size(1) == n,
                "Unexpected DeltaNet preparation during layer observation",
            )
            layer = layers[len(seen)]
            seen.append(layer)
            if layer in check.LAYERS:
                ops[str(layer)] = operator(att, invoke, args, kwargs)
            return invoke(*args, **kwargs)

        with patch.object(p, "_prepare", observe):
            runner._front(x)
        ev.check(seen == layers, "Incomplete GDN observation")
    for arm in "TAB":
        execute(att, arm, n, lambda: runner._front(x))
    result = {"input": expected["input"], "operators": ops, "runs": []}
    for arm in check.ORDER:
        row, calls = execute(att, arm, n, lambda: core.generate(runner, x, None, key))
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
    with api.decoder(model, att, rms=rms, **d["settings"]) as runner:
        for key in check.PROMPTS:

            def save(data, case=key):
                d["cases"][case] = data
                r.save(pending, d)

            measure(runner, att, key, stream, ctrl[key], save)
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
