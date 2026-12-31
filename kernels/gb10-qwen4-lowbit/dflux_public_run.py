"""Paired generation on 24 GPUwerk requests with separate, untimed bit proofs."""

import argparse
from contextlib import ExitStack, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import dash_run as bench
import dflux_public_check as check
import dflux_run as small
import draft_public_run as public
import evidence as ev
import public_local
import record as r
import retrieval_check
import search_check
import study


def inspect(model, runner, source, key, expected):
    choices = []
    predict = runner.predictor.predict

    def remember(n):
        tokens, confidence = predict(n)
        choices.append(tokens.clone())
        return tokens, confidence

    confirmed = []
    with (
        nullcontext()
        if key == "A"
        else patch.object(runner.predictor, "predict", remember)
    ):
        proof = bench.proof(model, runner, source, check.N, False, confirmed=confirmed)
    proof.update(
        input=accuracy.digest(source.input_ids[0].tolist()), tag=expected["tag"]
    )
    study.equal(
        proof, expected, "Changed greedy IDs, FP32 logits or seven cache sections"
    )
    events = small.schedule(runner)
    encoded = check.encode(events)
    if key == "A":
        check.counts(key, encoded)
        return encoded, None, None
    # Re-evaluate the proposed continuation at each actual decision.
    # None of these extra IDs are ever injected into a target or a timed run.
    all_ids = torch.stack(choices).view(len(events), 7)
    offset = 1
    more = []
    for (_, m), guess in zip(events, all_ids.tolist(), strict=True):
        length = 0
        for j, token in enumerate(guess):
            if offset + j >= check.N - 1 or token != confirmed[offset + j]:
                break
            length += 1
        more.append(length)
        offset += 1 + m
    free = bytes(more).hex()
    check.counts(key, encoded, free)
    return encoded, free, accuracy.checksum(all_ids)


def timed(runner, source, tag, expected):
    q = source.input_ids
    timer = r.b.TokenTimer()
    start = r.clock()
    ids, _ = runner.generate(q, check.N, streamer=timer)
    end = r.clock()
    n = len(ids)
    ev.check(n == check.N and len(timer.times) == n + 1, "Incomplete answer")
    state = r.cache_stamp(r.from_runner(runner, q.size(1) + n - 1), q.size(1) + n - 1)
    study.equal(state, expected["cache"], "Changed timed cache")
    output = accuracy.digest(ids)
    study.equal(output, expected["output"], "Changed timed answer")
    return {
        "first_ns": timer.times[1] - start,
        "last_ns": timer.times[-1] - start,
        "total_ns": end - start,
        "output": output,
        "tag": tag,
        "tokens": n,
        "cache": ev.fingerprint(state),
        "code": check.encode(small.schedule(runner)),
    }


def trial(a, d, key, j, modules, model, tok, prompts, ctrl, prior, stock):
    api, rust, att, rms = modules
    policy = check.policy(key)
    torch.cuda.reset_peak_memory_stats()
    start = r.clock()
    if key == "A":
        draft = api.load_mtp(
            a.root,
            binary=rust,
            **{**policy, "projection_bits": tuple(policy["projection_bits"])},
        )
    else:
        draft = api.load_dflux(
            a.root,
            a.draft,
            rust=rust,
            block_bits=policy["block_bits"],
            fused=policy["fused"],
        )
    packed = getattr(draft.network, "blocks", ())
    proof = prior["proof"]
    row = {
        "arm": key,
        "policy": policy,
        "recheck": j < 2,
        "proof": ev.fingerprint(proof),
        "draft_bytes": draft.nbytes,
        "blocks": [x.bits for layer in packed for x in layer.values()],
    }
    with ExitStack() as stack:
        with api.front.observe(graph_only=True) as hits:
            runner = stack.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    capacity=d["capacity"],
                    accelerated=True,
                    retain_prefill=True,
                    draft=draft,
                    **d["settings"],
                )
            )
        row.update(
            captures=hits.count("residual_path7"),
            prefill_bytes=runner.prefill_bytes,
            setup_ns=r.clock() - start,
        )
        trace = r.runner_stamp(runner, tok)
        study.equal(trace, ctrl["traces"], "Wrong target")
        row["short"] = ev.fingerprint(trace)
        if j < 2:
            rows = []
            for (tag, x), t in zip(prompts, proof, strict=True):
                rows.append(inspect(model, runner, x, key, t))
                print("verified", key, tag, flush=True)
            codes, beyond, digest = zip(*rows, strict=True)
            if key == "B":
                d["free"] = list(beyond)
                d["guesses"] = ev.fingerprint(digest)
        for i in (1, 2):
            public_local.measure(
                runner, tok, f"[request krew-w{i}]\nCount from one to fifty.", 128
            )
        row["timed"] = []
        for (tag, x), t in zip(prompts, proof, strict=True):
            value = timed(runner, x, tag, t)
            row["timed"].append(value)
            print("timed", key, tag, round(value["total_ns"] / 1e6, 2), flush=True)
        row["schedule"] = ev.fingerprint([t["code"] for t in row["timed"]])
        if j < 2:
            study.equal(
                row["schedule"], ev.fingerprint(codes), "Verification schedule changed"
            )
        row["peak"] = torch.cuda.max_memory_allocated()
    panel = check.verify_run(row, key, j, ctrl, prior, stock)
    print("pass", key, search_check.aggregate(panel["samples"]), flush=True)
    return row


@torch.inference_mode()
def run(a):
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / "result.json"
    temp = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not temp.exists(), "Use a fresh destination")
    r.setup()
    stock, refs, prior = check.controls(a.inputs, True)
    _, ctrl, _, sha = refs
    modules = bench.modules()
    api = modules[0]
    path = a.private / (check.PROFILE + ".safetensors")
    before = study.file_hash(path)
    study.equal(before, sha, "Lost control checkpoint")
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCE)])
    d.update(
        profile=check.PROFILE,
        order=check.ORDER,
        capacity=2048,
        prior=prior["verified"],
        before=before,
        settings=check.trial.common.settings(check.PROFILE, "rust"),
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        runs=[],
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts = public.render(tok, a.source, stock)
    model = api.load_cache(a.root, path)
    api.prepare_(model)
    for j, key in enumerate(check.ORDER):
        d["runs"].append(
            trial(a, d, key, j, modules, model, tok, prompts, ctrl, prior, stock)
        )
        r.save(temp, d)
        accelerated.release()
    d["after"] = study.file_hash(path)
    d["verified"] = ev.fingerprint(d)
    r.save(temp, d)
    result = check.verify(d, a.inputs, True)
    temp.rename(dst)
    print("finished", result["comparison"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "private", "inputs", "source", "draft", "folder"):
        p.add_argument(field, type=Path)
    run(p.parse_args())
