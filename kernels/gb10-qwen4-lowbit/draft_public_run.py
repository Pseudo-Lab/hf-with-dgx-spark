"""Cross over two proposal optimizations with verified public Qwen4-35B-A3B generation."""

import argparse
import hashlib
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import compact_mtp_run as base
import dash_run as bench
import draft_public_check as check
import evidence as ev
import public_local
import public_suite as suite
import record as r
import retrieval_check
import search_check
import study


def render(tok, source, stock):
    table = []
    for item, expected in zip(
        suite.standard_inputs(source, 2), stock["samples"], strict=True
    ):
        tag, kind, text = item
        inputs = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        ids = inputs.input_ids
        study.equal(
            (
                tag,
                kind,
                hashlib.sha256(text.encode()).hexdigest(),
                accuracy.digest(ids[0].tolist()),
                ids.size(1),
            ),
            tuple(
                expected[k]
                for k in ("tag", "kind", "input_sha256", "ids_sha256", "prompt_tokens")
            ),
            "GPUwerk request",
        )
        table.append((tag, inputs))
    return table


def events(runner, method):
    copied = runner.copied if method == "series" else [0] * len(runner.accepted)
    return [
        list(v)
        for v in zip(
            runner.drafted, runner.checked, runner.accepted, copied, strict=True
        )
    ]


def measured(runner, model, inputs, stock, data, tok, method, trace):
    if trace:
        proofs = []
        steps = []
        for tag, x in inputs:
            proof = bench.proof(model, runner, x, check.N, False)
            proof.update(input=accuracy.digest(x.input_ids[0].tolist()), tag=tag)
            proofs.append(proof)
            steps.append(events(runner, method))
        check.validate_proof(proofs, stock, data["profile"] == "lossless-plus")
        study.equal(
            proofs,
            data.setdefault("proof", proofs),
            "Changed IDs, FP32 logits or final cache",
        )
        print("verified", method, len(proofs), flush=True)
    else:
        steps = None
    for i in (1, 2):
        public_local.measure(
            runner, tok, f"[request krew-w{i}]\nCount from one to fifty.", 128
        )
    timed = []
    for (tag, x), expected in zip(inputs, data["proof"], strict=True):
        row = bench.timed(runner, x, check.N, method, expected)
        # bench.timed checks output and cache before returning, outside the timer.
        row.update(tag=tag, cache=ev.fingerprint(expected["cache"]))
        timed.append(row)
        print("timed", tag, row["tokens"], round(row["total_ns"] / 1e6, 2), flush=True)
    logs = [v["events"] for v in timed]
    if trace:
        study.equal(logs, steps, "Changed proposal count or acceptance")
    return {
        "proof": ev.fingerprint(data["proof"]),
        "schedule": ev.fingerprint(logs),
        "timed": timed,
        "trace": trace,
    }


def trial(a, key, trace, packages, model, ctrl, inputs, stock, data, tok):
    api, rust, att, rms = packages
    cfg = check.common.settings(a.profile, "rust")
    choice = check.config(key)
    method = check.mode(key)
    print("preparing", a.profile, key, method, flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = r.clock()
    draft = api.load_mtp(
        a.root, depth=7, adaptive=True, binary=rust, projection_bits=(8, 4), **choice
    )
    layout = base.projection(draft, choice["ko_prefix"])
    study.equal(layout, check.common.layout(choice["ko_prefix"]), "Proposal layout")
    observed = {
        "wide_suffix": draft.wide_suffix,
        "thresholds": list(draft.thresholds) if draft.thresholds is not None else None,
        "rust_shortlist": draft.rust_shortlist,
        "ko_prefix": layout["prefix"],
    }
    study.equal(observed, choice, "Policy configuration")
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        capacity=2048,
        accelerated=True,
        draft=draft,
        retain_prefill=True,
        **cfg,
    ) as runner:
        if method == "series":
            runner.enable_suffix(wide=True, series=True)
        core = {
            "settings": cfg,
            "arm": "rust",
            "setup_ns": r.clock() - start,
            "layout": layout,
            "prefill_bytes": runner.prefill_bytes,
            "packed_layers": sum(
                isinstance(m, rust.DraftVector) for m in draft.network.modules()
            ),
        }
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, ctrl["traces"], "Unmodified target")
        core["traces"] = ev.fingerprint(stamp)
        results = measured(runner, model, inputs, stock, data, tok, method, trace)
        core["peak"] = torch.cuda.max_memory_allocated()
        row = {
            **results,
            "model": core,
            "method": method,
            "key": key,
            "policy": observed,
        }
        check.condition(row, key, a.profile, ctrl)
        panel, counts = check.rates(row, stock, data["proof"])
        check.panel.scores(stock, [panel])
        print(
            "result", key, search_check.aggregate(panel["samples"]), counts, flush=True
        )
        return row


@torch.inference_mode()
def run(a):
    r.setup()
    path = a.folder / (a.profile + ".json")
    pending = path.with_suffix(".pending")
    ev.check(not path.exists() and not pending.exists(), "Use fresh results")
    stock = check.stock(a)
    refs = check.common.references(a, a.profile)
    _, ctrl, _, sha = refs
    packages = bench.modules()
    api = packages[0]
    data = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    data.update(
        profile=a.profile,
        baseline=check.STOCK,
        cache=sha,
        control=ev.fingerprint(ctrl),
        capacity=2048,
        depth=7,
        bits=check.common.expert_check.PACK,
        runs=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    inputs = render(tok, a.source, stock)
    if a.profile == "lossless-plus":
        model = api.load_lossless(a.root, dense="extended")
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        cache = a.private / (a.profile + ".safetensors")
        study.equal(study.file_hash(cache), sha, "Private cache")
        model = api.load_cache(a.root, cache)
        api.prepare_(model, rust_w3=a.profile == "ring-mid")
    for i, key in enumerate(check.ORDER):
        rec = trial(a, key, i < 3, packages, model, ctrl, inputs, stock, data, tok)
        data["runs"].append(rec)
        r.save(pending, data)
        accelerated.release()
    data["verified"] = ev.fingerprint(data)
    r.save(pending, data)
    stats = check.audit(data, refs, stock, True)
    print(stats["comparisons"]["C_vs_A"]["decode"], flush=True)
    pending.rename(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.common.q.args(p)
    for key in ("root", "private", "source", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.set_defaults(git=True)
    run(p.parse_args())
