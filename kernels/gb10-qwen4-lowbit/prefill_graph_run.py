"""Fresh prompt IDs at each width, with independent Qwen4 BF16 and packed controls."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

import dash_run as dash
import evidence as ev
import prefill_graph_check as check
import record as r
import retrieval_check
import search_check
import study


def stamp(pair, n):
    out, hidden = pair
    return {
        "logits": r.checksum(out.logits.float()),
        "features": r.checksum(hidden),
        "cache": r.cache_stamp(r.cached(out.cache), n),
    }


def sources(prompts, n):
    code = prompts["code"].input_ids
    if n == 49:
        x = prompts["short"].input_ids
    else:
        x = code.repeat(1, (n + 846) // 847)[:, :n].contiguous()
    generator = torch.Generator(device=x.device).manual_seed(7400 + n)
    random = torch.randint(0, 241000, x.shape, device=x.device, generator=generator)
    stress = x.clone()
    stress[:, 1::3] = 248044
    stress[:, -1] = 248319
    return (x, random, stress)


def one(runner, api, prompts, n):
    cases = sources(prompts, n)
    eager = runner._raw_inputs
    with runner.attention.prompt.observe() as trace:
        gold = [stamp(eager(x), n) for x in cases]
    before = torch.cuda.memory_allocated()
    start = r.clock()
    with (
        api.front.observe(graph_only=True) as calls,
        runner.attention.prompt.observe() as history,
    ):
        runner.prepare_prefill(n)
    duration = r.clock() - start
    memory = torch.cuda.memory_allocated() - before
    plan = runner._prefill_graphs[n]
    runner.prepare_prefill(n)
    ev.check(runner._prefill_graphs[n] is plan, "Graph was replaced")
    measured = {
        "ids": [r.digest(t[0].tolist()) for t in cases],
        "prepare_ns": duration,
        "allocated_delta": memory,
        "device_jobs": calls.count("device_jobs"),
        "ordinary": dict(Counter(trace)),
        "preflight": dict(Counter(history)),
        "eager": gold,
        "replays": [],
    }
    print(
        "graph",
        n,
        round(duration / 1e9, 3),
        memory,
        measured["device_jobs"],
        measured["ordinary"],
        measured["preflight"],
        flush=True,
    )
    with api.front.observe() as launches:
        for j in (2, 0, 1, 2, 1, 0):
            result = stamp(runner._inputs(cases[j]), n)
            study.equal(result, gold[j], "changed prompt")
            measured["replays"].append(result)
    ev.check(launches.count("prefill_replay") == 6, "No prefill replay")
    samples = []
    for index, method in check.SCHEDULE:
        op = eager if method == "eager" else runner._inputs
        start = r.clock()
        result = op(cases[index])
        elapsed = r.clock() - start
        digest = stamp(result, n)
        del result
        study.equal(digest, gold[index], "timed prompt")
        samples.append([index, method, elapsed, ev.fingerprint(digest)])
    measured["samples"] = samples
    info = check.validate_width(n, measured)
    print(
        "latency", n, round(info["eager_ms"], 2), round(info["graph_ms"], 2), flush=True
    )
    runner.clear_prefill_graphs()
    return measured


def generation(runner, api, tok, prompts, control):
    # Switch the entire plan set at each crossover. Reuse one model and the
    # exact same draft weights, decode graphs and addresses in both arms.
    for n in (49, 847):
        runner.prepare_prefill(n)
    plans = runner._prefill_graphs
    results = []
    proofs = {}
    try:
        for i, method in enumerate(check.ORDER):
            runner._prefill_graphs = plans if method == "graph" else {}
            if i < 2:
                with api.front.observe() as calls:
                    proof = r.runner_stamp(runner, tok)
                study.equal(proof, control["traces"], "128-token traces")
                proofs[method] = proof
                ev.check(
                    calls.count("prefill_replay") == 2 * int(method == "graph"),
                    "Missing prefill graph",
                )
            item = {
                "method": method,
                "trace": ev.fingerprint(proofs[method]),
                "samples": {},
            }
            for k in prompts:
                ids, clock = r.stream_runner(runner, prompts[k], 32)
                study.equal(ids, control["traces"][k]["output"][:32], "timed response")
                item["samples"][k] = {"output": ids, **clock}
                print("reply", method, k, round(clock["ttft_ms"], 3), flush=True)
            results.append(item)
    finally:
        runner._prefill_graphs = plans
        runner.clear_prefill_graphs()
    return {"traces": proofs, "runs": results}


@torch.inference_mode()
def measure(a):
    r.setup()
    baseline, control, cache = check.prior(a.records, a.pair, a.profile, True)
    outfile = a.out / (a.profile + ".json")
    ev.check(not outfile.exists(), "Expected a new record")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts = r.inputs(tok)
    api, binary, att, rms = dash.modules()
    data = r.environment(
        [retrieval_check.source(k) for k in sorted(check.sources(a.profile))]
    )
    data.update(
        profile=a.profile,
        control=ev.fingerprint(control),
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        widths={},
        cache=None,
    )
    packed = a.profile in check.PACKED
    lossless = a.profile == "reference"
    if lossless:
        model = api.load_lossless(a.root, dense="extended")
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        path = a.private / (a.profile + ".safetensors")
        data["cache"] = study.file_hash(path)
        ev.check(data["cache"] == cache, "Changed packed weights")
        model = api.load_cache(a.root, path)
        api.prepare_(model, rust_w3=not packed)
    draft = api.load_mtp(
        a.root, depth=7, adaptive=True, binary=binary, projection_bits=(8, 4)
    )
    data["draft_bytes"] = draft.nbytes
    print("loaded", a.profile, flush=True)
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        accelerated=True,
        draft=draft,
        capacity=2048,
        screen_head=lossless,
        screen_bits=4 if lossless else 5,
        rust_gate_kv=not packed,
        rust_ple=not packed,
        retain_prefill=True,
    ) as runner:
        for n in check.WIDTHS:
            data["widths"][str(n)] = one(runner, api, prompts, n)
        data["generation"] = generation(runner, api, tok, prompts, control)
    data["verified"] = ev.fingerprint(data)
    r.save(outfile.with_suffix(".pending"), data)
    check.verify(data, baseline, control, cache, git=True)
    outfile.with_suffix(".pending").rename(outfile)
    print("verified", a.profile, data["verified"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "records", "pair", "private", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("profile", choices=(*check.PROFILES, *check.PACKED))
    measure(parser.parse_args())
