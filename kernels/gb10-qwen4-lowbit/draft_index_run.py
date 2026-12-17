"""Audit the W1A8 proposal score, index selection and MTP7 on one GB10."""

import argparse
import hashlib
import importlib.util
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accelerated
import compact_mtp_run
import dash_run as dash
import draft_index_check as check
import evidence as ev
import record as r
import retrieval_check
import search_check
import short_mixer_run as short
import study


def fingerprint(x):
    return hashlib.sha256(
        x.contiguous().cpu().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def samples(device):
    g = torch.Generator(device=device).manual_seed(check.SEED)
    z = torch.randn(
        check.SAMPLES, 2048, device=device, dtype=torch.bfloat16, generator=g
    )
    z[0].zero_()
    z[1].fill_(-3.0)
    z[2].fill_(4.5)
    z[2, ::256] = 9.0
    z[2, 1::2].neg_()
    z[3].mul_(1e-17)
    z[4].mul_(8192)
    z[5, ::8] = 0
    return z


def check_cases(module, oracle, m):
    scores = torch.empty(m + 1, device="cuda", dtype=torch.bfloat16)[1:].view(1, m)
    scores.zero_()
    module.select128(scores)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dst = module.select128(scores)
    cases = []
    for i, raw in enumerate(oracle.cut_cases(m)):
        scores.copy_(raw)
        dst.fill_(-1)
        graph.replay()
        results = (
            oracle.cut_reference(raw),
            scores.topk(128, dim=-1, sorted=False).indices,
            module.select128(scores),
            dst,
        )
        values = [fingerprint(t) for t in results]
        check.same(values, 4)
        cases.append({"case": i, "data": fingerprint(raw), "indices": values})
    return cases


def measure(trials, x, ref, activation, scores, flush, replays):
    graphs = {}
    for name, work in trials.items():
        expected = work()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(replays):
                out = work()
        graph.replay()
        study.equal(fingerprint(out), fingerprint(expected), "Graph output")
        graphs[name] = graph, out
    torch.cuda.synchronize()
    stamps = []
    for key, i in check.schedule(replays):
        activation.copy_(x[i : i + 1])
        scores.copy_(ref[i : i + 1])
        if replays == 1:
            # Change the working set between calls, outside the event pair.
            flush.add_(1.0)
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        graphs[key][0].replay()
        stop.record()
        stamps.append((key, i, start, stop))
    torch.cuda.synchronize()
    return [
        [key, i, start.elapsed_time(stop) * 1000 / replays]
        for key, i, start, stop in stamps
    ]


def component(api, rust, root, raw, prefix, oracle):
    ids = api.draft._draft_rows(root, prefix) if prefix else torch.arange(ev.V)
    w = raw.index_select(0, ids).cuda()
    m = len(ids)
    normal = rust.BinaryDraft(w)
    tiled = rust.BinaryDraft(w, single_row=True)
    ev.check(normal.nbytes == tiled.nbytes, "Changed weight size")
    x = samples(w.device)
    ref = torch.cat([oracle.expected(x, t, 256) for t in w.split(4096)], dim=1)
    old, new = [torch.cat([module(z) for z in x]) for module in (normal, tiled)]
    eos = torch.searchsorted(ids, torch.tensor(ev.EOS)).cuda()
    data = {
        "prefix": prefix,
        "rows": m,
        "bytes": tiled.nbytes,
        "map": fingerprint(ids) if prefix else None,
        "cases": check_cases(tiled, oracle, m),
        "scores": [fingerprint(t) for t in (ref, old, new)],
        "weights": fingerprint(w),
        "activations": fingerprint(x),
    }
    masked = ref.clone().index_fill_(1, eos, -torch.inf)
    cpu, torch_ids, tile_ids = [
        torch.cat([op(v) for v in masked.split(1)])
        for op in (
            oracle.cut_reference,
            lambda v: v.topk(128, dim=1, sorted=False).indices,
            tiled.select128,
        )
    ]
    data["winners"] = [fingerprint(t) for t in (cpu, torch_ids, tile_ids)]
    check.same(data["scores"], 3)
    check.same(data["winners"], 3)
    z = x[-1:].clone()
    scores = masked[-1:].clone()
    trials = {
        "score": lambda: normal(z),
        "tile": lambda: tiled(z),
        "torch": lambda: scores.topk(128, -1, sorted=False).indices,
        "select": lambda: tiled.select128(scores),
        "base": lambda: (
            normal(z)
            .index_fill_(1, eos, -torch.inf)
            .topk(128, -1, sorted=False)
            .indices
        ),
        "indices": lambda: normal.select128(normal(z).index_fill_(1, eos, -torch.inf)),
        "both": lambda: tiled.select128(tiled(z).index_fill_(1, eos, -torch.inf)),
    }
    flush = torch.empty(check.COLD, dtype=torch.float32, device="cuda").zero_()
    data["flush_bytes"] = flush.nbytes
    for name, replays in (("repeated", 12), ("independent", 1)):
        data[name] = measure(trials, x, masked, z, scores, flush, replays)
    print(m, check.component(data, prefix)["independent"], flush=True)
    return data


def components(a, api, rust):
    spec = importlib.util.spec_from_file_location(
        "index_oracle", retrieval_check.ORACLE
    )
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    rows = []
    weight = api.loader._Shards(a.root).tensor(
        "lm_head.weight", (ev.V, 2048), torch.bfloat16
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for prefix in check.PREFIXES:
            rows.append(component(api, rust, a.root, weight, prefix, oracle))
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    return rows


def trial(a, arm, packages, model, inputs, data, ctrl):
    """Use one index implementation at capture time. No instrumentation at replay."""
    api, rust, att, rms = packages
    cfg = check.common.source.settings(a.profile, "rust")
    print("capture", arm, flush=True)
    torch.cuda.reset_peak_memory_stats()
    policy = api.load_mtp(
        a.root,
        depth=7,
        adaptive=True,
        binary=rust,
        projection_bits=(8, 4),
        wide_suffix=True,
        rust_shortlist=arm == "both",
    )
    if arm == "indices":
        # Keep the old W1A8 storage while replacing only topk.
        policy = replace(policy, rust_shortlist=True)
    ev.check(policy.head.single_row == (arm == "both"), "Wrong single-row packing")
    names = {id(fn): k for k, fn in policy.head._code.items()}
    direct = rust.dispatch._launch
    calls = []

    def log(fn, *args, **kwargs):
        if torch.cuda.is_current_stream_capturing():
            calls.append(names[id(fn)])
        return direct(fn, *args, **kwargs)

    with ExitStack() as stack:
        with patch.object(rust.dispatch, "_launch", log):
            runner = stack.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    capacity=2048,
                    draft=policy,
                    retain_prefill=True,
                    accelerated=True,
                    **cfg,
                )
            )
        study.equal(calls, check.launches(arm), "Per-graph score and index calls")
        result = short.generation(runner, inputs, data, ctrl)
        print(arm, check.common.rates(result["timed"]), flush=True)
        return {
            **result,
            "calls": calls,
            "settings": cfg,
            "arm": arm,
            "peak": torch.cuda.max_memory_allocated(),
            "layout": compact_mtp_run.projection(policy, None),
        }


@torch.inference_mode()
def run(a):
    r.setup()
    path = a.folder / (a.profile + ".json")
    ev.check(not path.exists(), "Use a new output path")
    packages = dash.modules()
    api, rust, _, _ = packages
    data = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    data.update(
        profile=a.profile,
        input_seed=check.SEED,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    if a.profile == "components":
        data["measurements"] = components(a, api, rust)
    else:
        _, ctrl, _, sha = check.common.source.references(a, a.profile)
        prior = ev.read(a.panel.parent / "short-mixer" / (a.profile + ".json"))
        data.update(
            control=ev.fingerprint(ctrl), cache=sha, prior=prior["verified"], runs=[]
        )
        tok = AutoTokenizer.from_pretrained(
            a.root / "tokenizer-compat", local_files_only=True
        )
        inputs = short.prompts(tok, a.panel.parent)
        if a.profile == "channel4":
            p = a.private / "channel4.safetensors"
            study.equal(study.file_hash(p), sha, "Packed model")
            model = api.load_cache(a.root, p)
            api.prepare_(model)
        else:
            model = api.load_lossless(a.root, dense="extended")
            api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
        for arm in check.ORDER:
            data["runs"].append(trial(a, arm, packages, model, inputs, data, ctrl))
            r.save(path.with_suffix(".pending"), data)
            accelerated.release()
    data["verified"] = ev.fingerprint(data)
    r.save(path.with_suffix(".pending"), data)
    result = check.audit(data, a)
    print("verified", a.profile, result.get("gain_pct", list(result)), flush=True)
    path.with_suffix(".pending").rename(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.common.source.q.args(p)
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=("components", *check.PROFILES))
    p.set_defaults(git=True)
    run(p.parse_args())
