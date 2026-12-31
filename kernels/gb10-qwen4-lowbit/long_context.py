"""Compare original and bounded sparse Qwen 4 decoding beyond 512 complete groups."""

import argparse
import gc
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import kernels
import torch
from transformers import AutoTokenizer, BatchEncoding

import accelerated
import accuracy
import boundary
import evidence as ev
import long_check
import record as r
import study
import summarize
import verify_weights


def data_for(seed, offset, n):
    x = seed[offset : offset + n].view(1, n)
    if x.numel() != n:
        raise RuntimeError("Incorrect token slice")
    return BatchEncoding({"input_ids": x, "attention_mask": torch.ones_like(x)})


def reject_invalid(decoder, cap):
    x = boundary.inputs(3, 0).input_ids
    boundary.reject(lambda: decoder.generate(x, cap - 1, fixed=True), ValueError)
    boundary.reject(lambda: decoder.generate(x[:, ::2], 2), ValueError)
    return 2


def stamp(model, runner, prompt, n):
    if runner is None:
        return boundary.native(model, prompt, n)
    return boundary.candidate(runner, prompt, n)


def paths(att, mode, prior=False):
    # Change just one part of the prefill for each paired experiment.
    # Plain keeps segmented SDPA on both sides of the selector comparison.
    control = long_check.control(mode) if prior else None
    return att.prompt.observe(
        attention=mode != "plain" and control != "cutlass",
        equations=control != "separate",
    )


def timing(model, runner, prompt, n, depth, trace, mode, att, api, previous):
    series, comparison, decode = [], [], []
    groups = {"main": series, "prefix": comparison, "decode": decode}

    def verifier(condition):
        # Only change the three-position MTP verification graph.
        # Tail singletons, draft, prefill, model weights and KV stay fixed.
        if condition == "decode":
            return patch.dict(runner.blocks, {3: previous})
        return nullcontext()

    key = long_check.control(mode)
    paired = key is not None

    def select(prior):
        return att.integration._prefix_calls(ordered=prior and key == "ordered")

    def expert(prior):
        return api.front.observe(prior=prior and key == "prior_front")

    if paired:
        with (
            select(True) as used,
            expert(True) as hits,
            paths(att, mode, True) as prior_calls,
        ):
            old = stamp(model, runner, prompt, n)
        study.equal(old, trace, "paired prefill logits and cache")
        long_check.kernel_counts(
            dict(Counter(prior_calls)), mode, prompt.input_ids.size(1), True
        )
        long_check.front_counts(
            dict(Counter(hits)), mode, prompt.input_ids.size(1), key == "prior_front"
        )
        study.equal(
            used,
            long_check.calls(mode, prompt.input_ids.size(1), key == "ordered"),
            "paired warmup",
        )
    if previous is not None:
        with verifier("decode"), paths(att, mode):
            prior_decode = stamp(model, runner, prompt, n)
        study.equal(prior_decode, trace, "paired verification logits and cache")
    for i in range(3):
        for branch in long_check.order(i, prompt.input_ids.size(1), mode):
            prior = branch == "prefix"
            with (
                verifier(branch),
                select(prior) as used,
                expert(prior) as hits,
                paths(att, mode, prior) as calls,
            ):
                if runner is None:
                    ids, obs = r.b.generate(model, prompt, n)
                    stats = {"matched": [0], "single_steps": n - 1}
                else:
                    ids, obs = r.stream_runner(runner, prompt, n)
                    stats = accelerated.coverage(runner, depth, n)
            observed = accuracy.digest(ids)
            study.equal(observed, trace["output_sha256"], "streaming")
            obs.update(
                run=i,
                order=sum(map(len, groups.values())),
                selectors=used,
                kernels=dict(Counter(calls)),
                front=dict(Counter(hits)),
                output_tokens=len(ids),
                output_sha256=observed,
                **stats,
            )
            groups[branch].append(obs)
            print(
                "timing",
                (key if prior else mode) if branch != "decode" else "prior decode",
                i,
                prompt.input_ids.size(1),
                round(obs["ttft_ms"], 2),
                round(obs["decode_tok_s"], 3),
                flush=True,
            )
    return {
        "timed": series,
        **(
            {
                "decode_trace": ev.fingerprint(prior_decode),
                "decode_queries": previous.width,
                "previous_decode": decode,
            }
            if previous is not None
            else {}
        ),
        **(
            {
                key: comparison,
                "control_trace": ev.fingerprint(old),
                "control_kernels": dict(Counter(prior_calls)),
            }
            if paired
            else {}
        ),
    }


def evaluate(a):
    r.setup()
    mode = a.mode
    file = a.out / (mode + ".json")
    if file.exists():
        raise ValueError("Use a fresh output directory")
    native = mode == "reference"
    profile = "reference" if native else "lossless-plus"
    original = ev.read(a.records / "reference.json")
    previous = ev.read(a.records / (profile + ".json"))
    ev.validate(previous, original)
    reference = None if native else ev.read(a.out / "reference.json")
    if reference is not None:
        long_check.audit(reference, reference, original, git=True)
    sources = [
        summarize.SOURCES.get(f, ev.HERE) / f for f in sorted(long_check.SOURCES)
    ]
    result = r.environment(sources)
    result.update(
        mode=mode,
        profile=profile,
        build={
            p.name: study.experiment.check_build(p)
            for p in (ev.HERE, summarize.ATTN, summarize.RMS)
        },
        study_traces=ev.fingerprint(previous["traces"]),
        depths={},
        rows=[],
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    stream = accuracy.corpus(tok)
    ev.check(len(stream) == 297193, "Wrong WikiText-2 stream")
    ids = torch.tensor(stream, device="cuda", dtype=torch.long)
    api = kernels.get_local_kernel(ev.HERE / "build")
    rms = kernels.get_local_kernel(summarize.RMS / "build")
    att = study.experiment.kernel()
    depth = long_check.METHODS[mode]
    draft = None
    if native:
        model = r.b.load_model(a.root)
        study.equal(r.native_stamp(model, tok), previous["traces"], "original traces")
    else:
        model = api.load_lossless(a.root, dense="extended")
        api.prepare_(model)
        result["matches"] = reference["verified"]
        if mode == "dfauto":
            draft = api.load_dflash(a.root, a.dflash_root, depth=depth, adaptive=True)
            result["draft"] = api.parallel.DIGEST
        elif mode == "rust-mtauto":
            binary = kernels.get_local_kernel(long_check.BINARY / "build")
            result["binary_build"] = study.experiment.check_build(long_check.BINARY)
            draft = api.load_mtp(a.root, depth=depth, adaptive=True, binary=binary)
            result["draft_bytes"] = draft.nbytes
        elif mode == "mtp2":
            draft = api.load_mtp(a.root, depth=depth)
    print("loaded", mode, flush=True)
    with torch.inference_mode():
        for cap in long_check.LIMITS:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            ctx = (
                nullcontext()
                if native
                else api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    accelerated=True,
                    draft=draft,
                    capacity=cap,
                    screen_head=mode == "rust-mtauto",
                )
            )
            rejects = 0
            previous_verifier = None
            with att.suffix.observe() as dispatch, ctx as runner:
                if mode == "mtp2":
                    ev.check(
                        (cap, 3) in dispatch, "Missing Rust verification during capture"
                    )
                    with att.suffix.observe(prior=True) as skipped:
                        previous_verifier = api.target.Block(
                            runner, 3, runner.predictor.taps
                        )
                        runner._preflight(previous_verifier)
                    ev.check(not skipped, "Fallback graph used Rust decode")
                if runner:
                    rejects = reject_invalid(runner, cap)
                    study.equal(
                        r.runner_stamp(runner, tok),
                        previous["traces"],
                        "original 128-token outputs",
                    )
                for i, (capacity, offset, prompt, count) in enumerate(long_check.CASES):
                    if capacity != cap:
                        continue
                    x = data_for(ids, offset, prompt)
                    with (
                        att.integration._prefix_calls() as used,
                        api.front.observe() as hits,
                        paths(att, mode) as calls,
                    ):
                        record = stamp(model, runner, x, count)
                    if reference:
                        study.equal(
                            record,
                            reference["rows"][i]["trace"],
                            "long logits, scores, tokens and caches",
                        )
                    row = {
                        "capacity": cap,
                        "offset": offset,
                        "trace": record,
                        "selectors": used,
                        "front": dict(Counter(hits)),
                        "kernels": dict(Counter(calls)),
                    }
                    if mode == "rust-mtauto":
                        result["index_bytes"] = runner.head.index.nbytes
                    print("trace", mode, cap, prompt, count, flush=True)
                    if prompt + count - 1 == cap:
                        row.update(
                            timing(
                                model,
                                runner,
                                x,
                                count,
                                depth,
                                record,
                                mode,
                                att,
                                api,
                                previous_verifier,
                            )
                        )
                    result["rows"].append(row)
            if runner:
                boundary.reject(
                    lambda worker=runner, ids=x.input_ids: worker.generate(ids, 1),
                    RuntimeError,
                )
                rejects += 1
            result["depths"][str(cap)] = {
                "rejected": rejects,
                "peak_bytes": torch.cuda.max_memory_allocated(),
            }
            del ctx, runner, previous_verifier
            gc.collect()
    if not native:
        del draft
        gc.collect()
        torch.cuda.empty_cache()
        result["weights"] = verify_weights.verify(
            api, model, a.root, a.private, lossless=True
        )
        study.equal(result["weights"], previous["weights"], "packed payload")
    result["verified"] = ev.fingerprint(result)
    summary = long_check.audit(result, reference or result, previous, git=True)
    r.save(file, result)
    print("verified", mode, summary["logits"], summary["cache_elements"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=long_check.METHODS)
    for key in ("records", "private", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--dflash-root", type=Path)
    args = parser.parse_args()
    if args.mode == "dfauto" and args.dflash_root is None:
        parser.error("Provide the pinned draft folder")
    evaluate(args)
