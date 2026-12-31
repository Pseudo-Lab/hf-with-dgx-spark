"""Cold-prefix, greedy BigCodeBench runs. Never execute or store generated programs."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, BatchEncoding

import accelerated
import accuracy
import code4k as inputs
import code4k_check as check
import compact_mtp_run
import context_run
import dash_run as bench
import evidence as ev
import public_original
import record as r
import retrieval_check
import search_check
import study


def timed(runner, source, expected, method, lane, native):
    timer = r.b.TokenTimer()
    x = source.input_ids
    start = r.clock()
    ids, _ = runner.generate(x, inputs.LIMIT, streamer=timer)
    end = r.clock()
    n = len(ids)
    ev.check(
        n == expected["tokens"]
        and len(timer.times) == n + 1
        and accuracy.digest(ids) == expected["output"],
        "Changed timed IDs",
    )
    state = None
    events = []
    if not native:
        length = x.size(1) + n - 1
        stamp = r.cache_stamp(r.from_runner(runner, length), length)
        study.equal(stamp, expected["cache"], "Changed timed target cache")
        state = ev.fingerprint(stamp)
    if method != check.DIRECT:
        used = runner.checked
        # DFlash2 proposes in parallel. Record only the prefix that the target sees.
        series = method == check.SERIES
        events = [
            list(parts)
            for parts in zip(
                runner.drafted if series else used,
                used,
                runner.accepted,
                runner.copied if series else [0] * len(used),
                strict=True,
            )
        ]
    check.counts(method, events, n)
    return {
        "lane": lane,
        "tokens": n,
        "output": accuracy.digest(ids),
        "cache": state,
        "first_ns": timer.times[1] - start,
        "last_ns": timer.times[-1] - start,
        "total_ns": end - start,
        "events": events,
    }


def trial(model, runner, profile, method, tok, prompts, anchor):
    native = profile == check.NATIVE
    proof = []
    for i, source in enumerate(prompts):
        confirmed = []
        p = bench.proof(
            model, runner, source, inputs.LIMIT, native, confirmed=confirmed
        )
        p["shape"] = check.shape(tok.decode(confirmed, skip_special_tokens=True))
        if anchor is not None:
            study.equal(p, anchor[i], "Output, logits or target cache changed")
        proof.append(p)
        print(
            "checked", profile, method, i, p["tokens"], p["eos"], p["shape"], flush=True
        )
    runs = [
        [timed(runner, prompts[i], proof[i], method, i, native) for i in order]
        for order in check.order(native)
    ]
    rates = check.rates(runs, proof, method, native)
    print("timed", profile, method, rates["decode_tps"], rates["wall_tps"], flush=True)
    return {"proof": proof, "runs": runs}


def proposal(a, packages, method):
    api, rust, _, _ = packages
    if method == check.DIRECT:
        return None, None
    if method == check.SERIES:
        cfg = check.policy(a.profile, method)["configuration"]
        draft = api.load_mtp(
            a.root, depth=7, adaptive=True, binary=rust, projection_bits=(8, 4), **cfg
        )
        layout = compact_mtp_run.projection(draft, cfg["ko_prefix"])
        return draft, {
            "configuration": {
                "wide_suffix": draft.wide_suffix,
                "rust_shortlist": draft.rust_shortlist,
                "thresholds": None
                if draft.thresholds is None
                else list(draft.thresholds),
                "ko_prefix": layout["prefix"],
            },
            "layout": layout,
            "layers": sum(
                isinstance(m, rust.DraftVector) for m in draft.network.modules()
            ),
        }
    bits, binary = check.DFLASH[method]
    draft = api.load_dflash(
        a.root,
        a.dflash,
        depth=7,
        adaptive=True,
        rust=rust if binary else None,
        block_bits=bits,
        binary=binary,
    )
    return draft, {
        "bits": bits,
        "binary": binary,
        "revision": api.parallel.REVISION,
        "sha": api.parallel.DIGEST,
        "bytes": draft.nbytes,
        "layers": sum(isinstance(m, rust.BlockLinear) for m in draft.network.modules()),
    }


def custom(a, method, model, packages, tok, prompts, target, anchor):
    api, _, att, rms = packages
    draft, desc = proposal(a, packages, method)
    settings = (
        None
        if method == check.DIRECT
        else check.prior.common.settings(a.profile, "rust")
    )
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        capacity=check.CAPACITY,
        accelerated=True,
        retain_prefill=True,
        draft=draft,
        **(settings or {}),
    ) as runner:
        if method == check.SERIES:
            runner.enable_suffix(wide=True, series=True)
        if method in check.DFLASH:
            desc["window"] = runner.predictor.capacity
        study.equal(
            desc, check.policy(a.profile, method), "Wrong proposal configuration"
        )
        study.equal(
            ev.fingerprint(r.runner_stamp(runner, tok)), target, "Target weights"
        )
        row = trial(model, runner, a.profile, method, tok, prompts, anchor)
        return {
            **row,
            "settings": settings,
            "draft": desc,
            "prefill_bytes": runner.prefill_bytes,
        }


@torch.inference_mode()
def measure(a):
    r.setup()
    a.git = True
    output = a.folder / (a.profile + ".json")
    pending = output.with_suffix(".pending")
    ev.check(not output.exists() and not pending.exists(), "Use a fresh output path")
    native = a.profile == check.NATIVE
    _, ctrl, sha = check.controls(a, a.profile)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    items, meta = inputs.examples(tok, a.source)
    inputs.validate(meta)
    study.equal(meta, ev.read(a.folder / "inputs.json"), "Input receipts")
    prompts = []
    for ids in items:
        x = torch.tensor([ids], device="cuda", dtype=torch.long)
        prompts.append(
            BatchEncoding({"input_ids": x, "attention_mask": torch.ones_like(x)})
        )
    ref = None if native else ev.read(a.folder / (check.NATIVE + ".json"))
    if not native:
        check.audit(ref, a, check.NATIVE, None)
    data = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    data.update(
        profile=a.profile,
        cache=sha,
        inputs=meta,
        baseline=None if native else ref["verified"],
        target=ev.fingerprint(ctrl["traces"]),
        capacity=check.CAPACITY,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        arms={},
    )
    torch.cuda.reset_peak_memory_stats()
    if native:
        model = r.b.load_model(a.root)
        study.equal(r.native_stamp(model, tok), ctrl["traces"], "Native target")
        row = trial(
            model,
            public_original.Original(model),
            a.profile,
            check.DIRECT,
            tok,
            prompts,
            None,
        )
        data["arms"][check.DIRECT] = {
            **row,
            "settings": None,
            "draft": None,
            "prefill_bytes": 0,
        }
    else:
        packages = bench.modules()
        api = packages[0]
        anchor = None
        if a.profile == check.LOSSLESS:
            model = context_run.staged_model(api, a.root)
            api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
            anchor = ref["arms"][check.DIRECT]["proof"]
        else:
            path = a.private / (a.profile + ".safetensors")
            study.equal(study.file_hash(path), sha, "Quantized cache")
            model = api.load_cache(a.root, path)
            api.prepare_(model)
        for method in check.plan(a.profile):
            row = custom(
                a, method, model, packages, tok, prompts, data["target"], anchor
            )
            if method == check.DIRECT:
                anchor = row["proof"]
            data["arms"][method] = row
            accelerated.release()
    data["peak"] = torch.cuda.max_memory_allocated()
    data["verified"] = ev.fingerprint(data)
    r.save(pending, data)
    check.audit(ev.read(pending), a, a.profile, ref)
    pending.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "private", "dflash", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    check.prior.common.q.args(p)
    measure(p.parse_args())
