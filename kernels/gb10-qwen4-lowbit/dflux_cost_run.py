"""Hold DFlux and the Qwen4 weights fixed and change how far the verifier looks."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import dash_run as bench
import dflux_cost_check as check
import dflux_public_run as original
import draft_public_run as public
import evidence as ev
import public_local
import record as r
import retrieval_check
import search_check
import study


def inspect_confidence(model, runner, x, t):
    values = []
    original_predict = runner.predictor.predict

    def observe(n):
        ids, q = original_predict(n)
        values.append(q.clone())
        return ids, q

    with patch.object(runner.predictor, "predict", observe):
        code, free, digest = original.inspect(model, runner, x, "B", t)
    scores = torch.stack(values).reshape(-1, 7)
    ev.check(
        scores.dtype == torch.float32 and torch.isfinite(scores).all().item(),
        "Expected a finite confidence for every proposal",
    )
    return (code, free, digest), [len(scores), accuracy.checksum(scores)]


def trial(a, d, key, j, modules, model, tok, prompts, ctrl, prior, spec=check):
    api, rust, att, rms = modules
    policy = spec.policy(key)
    torch.cuda.reset_peak_memory_stats()
    start = r.clock()
    draft = api.load_dflux(
        a.root,
        a.draft,
        rust=rust,
        block_bits=4,
        fused=True,
        cost=policy["cost"],
        ko_prefix=policy["ko_prefix"],
        **{k: policy[k] for k in ("shared_graph", "compact_kv") if k in policy},
    )
    packed = getattr(draft.network, "blocks", ())
    proof = prior["proof"]
    row = {
        "arm": key,
        "policy": policy,
        "recheck": j < 3,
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
        if a.kv:
            row["windows"] = hits.count("dflux_window8")
            row["graphs"] = list(runner.predictor.graphs)
        trace = r.runner_stamp(runner, tok)
        study.equal(trace, ctrl["traces"], "Wrong target")
        row["short"] = ev.fingerprint(trace)
        if j < 3:
            rows = []
            for (tag, x), t in zip(prompts, proof, strict=True):
                if a.kv:
                    observed, confidence = inspect_confidence(model, runner, x, t)
                    row.setdefault("confidence", []).append(confidence)
                    rows.append(observed)
                else:
                    rows.append(original.inspect(model, runner, x, "B", t))
                print("verified", key, tag, flush=True)
            codes, beyond, digest = zip(*rows, strict=True)
            row["free"] = list(beyond)
            row["guesses"] = ev.fingerprint(digest)
        for i in (1, 2):
            public_local.measure(
                runner, tok, f"[request krew-w{i}]\nCount from one to fifty.", 128
            )
        row["timed"] = []
        for (tag, x), t in zip(prompts, proof, strict=True):
            value = original.timed(runner, x, tag, t)
            row["timed"].append(value)
            print("timed", key, tag, round(value["total_ns"] / 1e6, 2), flush=True)
        row["schedule"] = ev.fingerprint([t["code"] for t in row["timed"]])
        if j < 3:
            study.equal(
                row["schedule"], ev.fingerprint(codes), "Verification schedule changed"
            )
        row["peak"] = torch.cuda.max_memory_allocated()
    print("pass", key, sum(r["total_ns"] for r in row["timed"]), flush=True)
    return row


@torch.inference_mode()
def run(a):
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / "result.json"
    temp = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not temp.exists(), "Use a fresh destination")
    r.setup()
    spec = check
    if a.kv:
        import dflux_kv_public_check as spec
    small, base, stock, refs, prior = spec.references(a.inputs, True)
    _, ctrl, _, sha = refs
    modules = bench.modules()
    api = modules[0]
    path = a.private / (check.panel.PROFILE + ".safetensors")
    before = study.file_hash(path)
    study.equal(before, sha, "Lost control checkpoint")
    d = r.environment([retrieval_check.source(k) for k in sorted(spec.SOURCES)])
    d.update(
        profile=check.panel.PROFILE,
        order=spec.ORDER,
        capacity=2048,
        development=small["verified"],
        public=base["verified"],
        before=before,
        settings=check.panel.trial.common.settings(check.panel.PROFILE, "rust"),
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        runs=[],
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts = public.render(tok, a.source, stock)
    model = api.load_cache(a.root, path)
    api.prepare_(model)
    for j, key in enumerate(spec.ORDER):
        d["runs"].append(
            trial(a, d, key, j, modules, model, tok, prompts, ctrl, prior, spec)
        )
        r.save(temp, d)
        accelerated.release()
    d["after"] = study.file_hash(path)
    d["verified"] = ev.fingerprint(d)
    r.save(temp, d)
    result = spec.audit(d, a.inputs, True)
    temp.rename(dst)
    print("finished", result["BA"]["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "private", "inputs", "source", "draft", "folder"):
        p.add_argument(field, type=Path)
    p.add_argument(
        "--kv",
        action="store_true",
        help="Compare variable, fixed and prefix-bounded context graph shapes",
    )
    run(p.parse_args())
