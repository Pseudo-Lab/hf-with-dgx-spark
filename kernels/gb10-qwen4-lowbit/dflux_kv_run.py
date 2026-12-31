"""Compare full and bounded DFlux KV reads on exactly the same Qwen4 activations."""

import argparse
import gc
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run
import dflux_check as duo
import dflux_decision as decision
import dflux_kv_check as check
import dflux_run as small
import dflux_window_run as window
import draft_tiers_run as previous
import evidence as ev
import record as r
import retrieval_check
import search_check
import study


def boundaries(p):
    """Use real draft weights and synthetic target rows. Reset before each trace."""
    g = torch.Generator(device=p.device).manual_seed(71535)
    rows = torch.randn(1, 2048, 10240, device=p.device, dtype=p.h.dtype, generator=g)
    ids = torch.randint(0, ev.V, (1, 2048), device=p.device, generator=g)
    keys, values, tokens, scores, records = [], [], [], [], []
    for trace in check.TRACES:
        p.prime(rows[:, : trace[0]], ids[:, : trace[0]])
        # Poison all stale, masked slots with different finite values.
        for t, sign in ((p.keys, 1), (p.values, -1)):
            t[..., trace[0] - 1 :, :].fill_(sign * (11 if p.compact_kv else -7))
        prev = trace[0] - 1
        for end in trace:
            n = end - prev
            p.position.fill_(end)
            p.h[:, :n].copy_(rows[:, prev:end])
            p.tokens[:, :n].copy_(ids[:, prev:end])
            guess, prob = p.predict(n)
            keys.append(p.keys[..., prev:end, :].clone().movedim(3, 0))
            values.append(p.values[..., prev:end, :].clone().movedim(3, 0))
            tokens.append(guess.clone())
            scores.append(prob.clone())
            records.append(
                [end, int(p.cursor.item()), 0 if not p.compact_kv else p._prefix]
            )
            prev = end
    ts = [torch.cat(x) for x in (keys, values, tokens, scores)]
    ev.check(all(torch.isfinite(t).all().item() for t in ts), "Non-finite output")
    return {"records": records, "sha": [accuracy.checksum(t) for t in ts]}


def trial(a, d, modules, model, tok, prompts, ctrl, serial, arm, first):
    api, rust, att, rms = modules
    stream = import_module(api.__name__ + ".stream")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    draft = api.load_dflux(
        a.root,
        a.draft,
        rust=rust,
        block_bits=4,
        shared_graph=True,
        compact_kv=arm == "B",
    )
    u = {"arm": arm, "draft_bytes": draft.nbytes, "cases": {}}
    with ExitStack() as stack:
        with api.front.observe(graph_only=True) as hits:
            runner = stack.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    capacity=2048,
                    accelerated=True,
                    draft=draft,
                    retain_prefill=True,
                    **d["settings"],
                )
            )
        torch.cuda.synchronize()
        u.update(
            setup_ns=perf_counter_ns() - start,
            allocated=torch.cuda.memory_allocated(),
            graphs=len(runner.predictor.graphs),
            paths=hits.count("residual_path7"),
            windows=hits.count("dflux_window8"),
        )
        trace = r.runner_stamp(runner, tok)
        study.equal(trace, ctrl["traces"], "Changed short target")
        u["control"] = ev.fingerprint(trace)
        if first:
            u["boundary"] = boundaries(runner.predictor)
            for name, q in prompts.items():
                item, tensors = window.capture(
                    stream, tok, runner, q, serial["blocks"][name]["target"], 8
                )
                del tensors
                u["cases"][name] = item
                print("proof", arm, name, len(item["events"]), flush=True)
        runner.generate(prompts["code"], 32, fixed=True)
        u["timed"] = {name: small.timed(runner, q) for name, q in prompts.items()}
        u["peak"] = torch.cuda.max_memory_allocated()
    print("verified", arm, u["graphs"], u["setup_ns"], u["allocated"], flush=True)
    return u


@torch.inference_mode()
def run(a):
    a.folder.mkdir(exist_ok=True, parents=True)
    p = a.profile
    dst = a.folder / (p + ".json")
    tmp = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not tmp.exists(), "Use a fresh destination")
    r.setup()
    _, ctrl, sha, serial = duo.controls(a.inputs, p, True)
    prior = ev.read(a.inputs / "dflux-window" / (p + ".json"))
    check.window.audit(prior, a.inputs, p, True)
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCE)])
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts = previous.inputs(tok, a.prompts)
    d.update(
        profile=p,
        capacity=2048,
        control=ev.fingerprint(ctrl["traces"]),
        serial=serial["verified"],
        baseline=prior["verified"],
        policy=duo.policy("C"),
        cache=sha,
        settings=duo.previous.settings(p),
        options=duo.previous.options(p),
        build={b.name: study.experiment.check_build(b) for b in search_check.BUILDS},
        prompts={key: accuracy.digest(x[0].tolist()) for key, x in prompts.items()},
        runs=[],
    )
    modules = dash_run.modules()
    api = modules[0]
    torch.cuda.reset_peak_memory_stats()
    path = None
    if p == "lossless-plus":
        model = api.load_lossless(a.root, **d["options"])
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        path = a.private / (p + ".safetensors")
        study.equal(study.file_hash(path), sha, "Changed private model")
        model = api.load_cache(a.root, path)
        api.prepare_(model)
    for i, k in enumerate(decision.ORDER):
        gc.collect()
        torch.cuda.empty_cache()
        d["runs"].append(
            trial(a, d, modules, model, tok, prompts, ctrl, serial, k, i < 2)
        )
    d.update(
        after=study.file_hash(path) if path else None,
    )
    d["verified"] = ev.fingerprint(d)
    r.save(tmp, d)
    result = check.audit(d, a.inputs, p, True)
    tmp.rename(dst)
    print("completed", p, result["pct"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "prompts", "draft", "folder"):
        parser.add_argument(k, type=Path)
    parser.add_argument("profile", choices=duo.PROFILES)
    run(parser.parse_args())
