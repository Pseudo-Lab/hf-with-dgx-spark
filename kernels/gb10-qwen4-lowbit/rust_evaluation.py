"""Collect full vocabulary hashes once, then time an independent ID-only decode."""

import argparse
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import evidence as ev
import final_eval
import holdout
import record as r
import response_check
import response_time
import retrieval_check
import rust_check as check
import search_check
import study
import verify_weights


def collect(runner, tok, cases, gold, depth):
    buffer = torch.empty(64 * 2**20, dtype=torch.uint8, device="cpu")
    records = []
    start = r.clock()
    for i, (case, expected) in enumerate(zip(cases, gold, strict=True)):
        before = runner.head.projected if runner.head is not None else 0
        item, _, ids = final_eval.answer(None, runner, tok, case, buffer)
        study.equal(item, expected, "whole vocabulary and grading row " + str(i))
        records.append(
            {
                "row_digest": ev.fingerprint(item),
                "ids_sha256": item["ids_sha256"],
                "output_sha256": item["output_sha256"],
                "eos": item["eos"],
                "logits_sha256": item["logits_sha256"],
                "output_tokens": len(ids),
                "projected": runner.head.projected - before
                if runner.head is not None
                else 0,
                **accelerated.coverage(runner, depth, len(ids)),
            }
        )
        if (i + 1) % 25 == 0:
            print("scores", i + 1, round((r.clock() - start) / 1e9, 3), flush=True)
    return records


def time_ids(runner, tok, cases, gold, depth):
    for inputs in r.inputs(tok).values():
        response_time.one(runner, inputs.input_ids, 32, depth, runner.head)
    records = []
    start = r.clock()
    for i, (case, expected) in enumerate(zip(cases, gold, strict=True)):
        task, _, _, prompt, _ = case
        ids = r.q.encode(tok, prompt).input_ids
        row = response_time.one(runner, ids, holdout.LIMITS[task], depth, runner.head)
        row["ids_sha256"] = accuracy.digest(ids[0].tolist())
        response_check.match([row], [expected])
        records.append(row)
        if (i + 1) % 25 == 0:
            print("timed", i + 1, round((r.clock() - start) / 1e9, 3), flush=True)
    return records


def run(a):
    a.gate_kv = a.gate_kv or a.attn_proj
    a.head_qkv = a.head_qkv or a.gate_kv
    a.wide = a.wide or a.head_qkv
    depth = 7 if a.wide else 5
    a.experts = a.experts or a.wide
    file = a.out / "rust.json"
    ev.check(not file.exists(), "Choose a fresh output")
    r.setup()
    previous = check.controls(a.records, a.holdout, git=True)
    _, target, baseline, prior = previous
    sources = check.PACKED if a.experts else check.SOURCES
    data = r.environment([retrieval_check.source(n) for n in sorted(sources)])
    data.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        profile="lossless-plus",
        draft="rust-mtauto",
        depth=depth,
        inputs=holdout.INPUT_SHA,
        control=baseline["verified"],
        prior=prior["verified"],
    )
    api, rust, att, rms = [
        kernels.get_local_kernel(p / "build") for p in search_check.BUILDS
    ]
    cases = list(holdout.questions(r.q))
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    a.profile = data["profile"]
    model = accelerated.new_model(api, a, target, data)
    bits = None
    if a.experts:
        import expert_check
        import expert_run

        t = r.clock()
        expert_run.switch(api, model, True)
        data["switch_s"] = (r.clock() - t) / 1e9
        if a.head_qkv:
            data["qkv_native"] = expert_run.qkv_size(model)
            expert_run.switch_qkv(api, model, True)
            data["qkv"] = expert_run.qkv_size(model)
            data["screen_bits"] = 4
        if a.attn_proj:
            data["extra_native"] = expert_run.attention_size(api, model)
            t = r.clock()
            expert_run.switch_attention(api, model, True)
            data["extra_s"] = (r.clock() - t) / 1e9
            data["extra"] = expert_run.attention_size(api, model)
        data["storage"] = expert_run.sizes(model)
        data["draft"] = "mtp-w8a8-w4a8"
        bits = expert_check.METHODS["C"][1]
        data["projection_bits"] = bits
        accelerated.release()
    draft = api.load_mtp(
        a.root, depth=depth, adaptive=True, binary=rust, projection_bits=bits
    )
    if a.experts:
        data["packed_layers"] = sum(
            isinstance(m, rust.DraftVector) for m in draft.network.modules()
        )
    data["draft_bytes"] = draft.nbytes
    with (
        torch.inference_mode(),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            draft=draft,
            screen_head=True,
            screen_bits=4 if a.head_qkv else 5,
            rust_gate_kv=a.gate_kv,
            retain_prefill=True,
            capacity=2048,
        ) as runner,
    ):
        if a.gate_kv:
            data["gate_kv"] = expert_run.gate_layout(runner)
        data["index_bytes"] = runner.head.index.nbytes
        data["prefill_bytes"] = runner.prefill_bytes
        traces = r.runner_stamp(runner, tok)
        study.equal(traces, target["traces"], "original traces")
        data["traces"] = ev.fingerprint(traces)
        data["full"] = collect(runner, tok, cases, baseline["results"], depth)
        data["timed"] = time_ids(runner, tok, cases, baseline["results"], depth)
    del runner, draft
    accelerated.release()
    weights = verify_weights.verify(api, model, a.root, a.private, lossless=True)
    study.equal(weights, target["weights"], "lossless payload")
    data["weights"] = ev.fingerprint(weights)
    data["verified"] = ev.fingerprint(data)
    result = check.validate(
        data,
        *previous,
        git=True,
        experts=a.experts,
        wide=a.wide,
        head_qkv=a.head_qkv,
        gate_kv=a.gate_kv,
        attn_proj=a.attn_proj,
    )
    r.save(file, data)
    print("verified", result["positions"], result["logits"], result["rates"]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "records", "private", "holdout", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--experts",
        action="store_true",
        help="Use the compact experts and packed proposal from the C crossover cell",
    )
    p.add_argument(
        "--wide",
        action="store_true",
        help="Use the wide MTP policy with Rust experts and W8A8/W4A8 proposal weights",
    )
    p.add_argument(
        "--head-qkv",
        action="store_true",
        help="Verify the joint W4 screening and Rust QKV condition",
    )
    p.add_argument(
        "--gate-kv",
        action="store_true",
        help="Also use lossless shared gate, router and K/V tiles",
    )
    p.add_argument(
        "--attn-proj",
        action="store_true",
        help="Use gate/KV and the 80 additional lossless attention projections with joint QKV and Z",
    )
    run(p.parse_args())
