"""Teacher-force all public assistant rows on a single, private GB10 model."""

import argparse
from collections import Counter
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path

import torch

import basalt_quality_check as check
import basalt_score as scorer
import context_run
import dash_run
import evidence as ev
import lane_model_run as builder
import record as r
import retrieval_check
import search_check
import study
import wiki_trace


def load(a, d, stack, anchor):
    api, _, att, rms = dash_run.modules()
    profile = a.profile
    if profile == "reference":
        return r.b.load_model(a.root), api
    if profile == "lossless-plus":
        model = context_run.staged_model(api, a.root)
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        path = a.private / (
            (profile if anchor is None else "channel4") + ".safetensors"
        )
        ev.check(study.file_hash(path) == d["source"], "Wrong model cache")
        model = api.load_cache(a.root, path)
        api.prepare_(model, rust_w3=profile == "ring-mid")
        if anchor is not None:
            nested = import_module(api.__name__ + ".nested")
            fit = check.tables(a.inputs, True)[4]
            bank = builder.prepare(
                a.root, nested.lane_tables, fit, int(profile[-1]), d, compact_only=True
            )
            check.payload(d, anchor, profile)
            stack.enter_context(nested.activate(model, bank[profile], grouped=True))
    # No speculative draft or shortlist. Use the same full-forward
    # interface as WikiText, with pre-expanded dense prompt projections.
    runner = stack.enter_context(
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            capacity=2048,
            accelerated=True,
            retain_prefill=True,
            rust_gate_kv=True,
            rust_delta=True,
        )
    )
    ev.check(runner.predictor is None and runner.head is None, "Expected all logits")
    return model, api


def exercise(model, api, ref, entry, slab):
    meta, lo, _, _ = entry
    values = ref["tokens"][lo : lo + meta["tokens"]]
    ids = torch.tensor(values, dtype=torch.long, device="cuda").unsqueeze(0)
    with api.front.observe() as calls:
        logits = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=True,
            return_dict=True,
            logits_to_keep=0,
        ).logits
    ev.check(
        logits.shape == (*ids.shape, ev.V)
        and logits.dtype == torch.bfloat16
        and logits.is_contiguous(),
        "Expected every Qwen4 vocabulary row",
    )
    # Digest all positions including the prompt. Only assistant positions
    # contribute to public quality metrics.
    lanes = dict(Counter(k for k in calls if k.startswith("lane")))
    return (
        meta
        | {"bf16": wiki_trace.digest(logits, slab), "lanes": lanes}
        | scorer.score(logits[0], ref, entry)
    )


@torch.inference_mode()
def run(a):
    r.setup()
    target, source, anchor = check.target(a.inputs, a.profile, True)
    ref, entries = check.suite.load(a.public)
    check.reference([row[0] for row in entries])
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / (a.profile + ".json")
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Pick a fresh output")
    torch.cuda.reset_peak_memory_stats()
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        source=source,
        suite=check.suite.META,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        scores=[],
    )
    ev.check(d["revision"] == target["revision"], "Different model revision")
    with ExitStack() as stack:
        model, api = load(a, d, stack, anchor)
        slab = torch.empty(32 * 2**20, dtype=torch.uint8)
        for j, entry in enumerate(entries, 1):
            row = exercise(model, api, ref, entry, slab)
            check.validate_row(row, a.profile)
            d["scores"].append(row)
            if j == 1 or not j % 25:
                print(
                    a.profile,
                    j,
                    sum(q["answers"] for q in d["scores"]),
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    check.audit(ev.read(pending), a.inputs, a.profile, True)
    print(check.aggregate(d["scores"]), flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "public", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    run(p.parse_args())
