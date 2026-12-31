"""Time the two exact Rust QSA schedules on full, disjoint, held-out Qwen4 prompts."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import evidence as ev
import expert_rows_run as core
import pipelined_qsa_check as check
import record as r
import retrieval_check
import search_check
import study


def operator(att, q, k, v, bits):
    p = att.integration.prompt
    n = q.size(-2)
    mask = p.membership.Membership(bits)
    funcs = {"A": p._get("attend", q)}
    ev.check(funcs["A"] is not None, "Base schedule unavailable")
    with att.pipelined_qsa() as count:
        funcs["B"] = p._full(funcs["A"], q)
    ev.check(count == {"attend_prefetch": 1}, "Pipeline unavailable")
    data = {
        "operands": {
            name: r.checksum(value)
            for name, value in zip(
                ("query", "key", "value", "mask"), (q, k, v, bits), strict=True
            )
        },
        "order": check.MICRO,
        "bits": {},
        "ms": [],
    }
    ref = att.passage.prefill(q, k, v, mask)
    data["bits"]["sdpa"] = r.checksum(ref)
    data["elements"] = ref.numel()
    for tag, fn in funcs.items():
        for _ in range(2):
            y = p._attend(fn, q, k, v, bits)
        ev.check(
            ref.dtype == y.dtype == torch.bfloat16
            and torch.equal(ref.view(torch.int16), y.view(torch.int16)),
            "Operator changed SDPA bits",
        )
        data["bits"][tag] = r.checksum(y)
    del ref, y
    for tag in check.MICRO:
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        value = p._attend(funcs[tag], q, k, v, bits)
        end.record()
        end.synchronize()
        data["ms"].append(start.elapsed_time(end))
        del value
    check.operator(n, data)
    return data


def measure(runner, att, key, stream, expected, save):
    n = int(key)
    start, digest = expected["input"]
    ids = stream[start : start + n]
    ev.check(ev.fingerprint(ids) == digest, "Changed held-out input")
    x = torch.tensor([ids], device="cuda", dtype=torch.int64)
    p = att.integration.prompt
    ops = {}
    seen = []
    qsa = [
        i
        for i, layer in enumerate(runner.text.layers)
        if layer.layer_type != "linear_attention"
    ]
    ev.check(qsa == list(range(3, 40, 4)), "Different sparse layer order")
    invoke = p.attend

    def observe(q, k, v, selection, *, layer=None):
        actual = invoke(q, k, v, selection, layer=layer)
        ev.check(actual is not None and q.size(-2) == n, "Unexpected QSA shape or path")
        # The fast path omits the keyword when prefix reuse is disabled.
        if layer is None:
            layer = qsa[len(seen)]
        seen.append(layer)
        if layer in check.LAYERS:
            ops[str(layer)] = operator(att, q, k, v, selection.bits)
        return actual

    with att.rust_scan(), patch.object(p, "attend", observe):
        runner._front(x)
    ev.check(seen == list(range(3, 40, 4)), "Missing layer")
    for flag in (False, True):
        with att.rust_scan() as scans, att.pipelined_qsa(flag) as calls:
            runner._front(x)
        ev.check(
            scans == check.SCAN_CALLS
            and calls == ({"attend_prefetch": 10} if flag else {}),
            "Incorrect warmup path",
        )
    result = {"input": expected["input"], "operators": ops, "runs": []}
    for arm in check.ORDER:
        with att.rust_scan() as scans, att.pipelined_qsa(arm == "B") as calls:
            row = core.generate(runner, x, None, key)
        row.update(arm=arm, scan=dict(scans), qsa=dict(calls))
        ev.check(row["proof"] == expected["proof"], "Changed full-model result")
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
