"""Compare one HF layer mapping on real Qwen4 inputs and 450 paired generations."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import evidence as ev
import final_eval
import fla_check as check
import fla_package
import holdout
import record as r
import retrieval_check
import search_check
import study


def observe(x, g, w, output, fla, ours):
    def diff(a, b):
        return (a.view(torch.int16) != b.view(torch.int16)).sum()

    # Factor the original arithmetic into two separate BF16 roundings.
    v = x.float()
    normalized = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6)
    gate = g.float().sigmoid()
    scaled = normalized * w.float()
    norm_first = normalized.bfloat16().float() * w.float()
    official = fla(x, g)
    krew = ours(x, g)
    staged = (norm_first.bfloat16().float() * gate).bfloat16()
    if (
        official.shape != output.shape
        or krew.shape != output.shape
        or output.dtype != torch.bfloat16
        or official.dtype != output.dtype
        or krew.dtype != output.dtype
    ):
        raise RuntimeError("Different gate shape or type")
    a = (norm_first * gate).bfloat16()
    b = (scaled.bfloat16().float() * gate).bfloat16()
    late = (scaled * gate).bfloat16()
    return torch.stack(
        (
            diff(staged, output),
            diff(krew, output),
            diff(official, output),
            diff(a, output),
            diff(b, output),
            diff(late, output),
            diff(late, official),
            (official.float() - output.float()).abs().max().view(torch.int32).long(),
            (~torch.isfinite(official)).sum(),
        )
    )


def time_layers(inputs):
    # A timed replay walks 30 separate layers and contains no data copies.
    graphs = {}
    stream = torch.cuda.Stream()
    clocks = []
    for name in check.ARMS:

        def run(name=name):
            return [ops[name](x, g) for x, g, ops in inputs]

        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                eager = run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = run()
        for out in outputs:
            out.fill_(float("nan"))
        graph.replay()
        for x, y in zip(outputs, eager, strict=True):
            ev.check(
                torch.equal(x.view(torch.int16), y.view(torch.int16)),
                "Stale gate replay",
            )
        graphs[name] = graph, outputs
    torch.cuda.synchronize()
    for name in check.ORDER:
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        graphs[name][0].replay()
        end.record()
        clocks.append((name, start, end))
    torch.cuda.synchronize()
    return [[name, a.elapsed_time(b) * 1000] for name, a, b in clocks]


def native(model, inputs):
    ids, raw, scores, cache = r.native(model, inputs, 128, fixed=True, inspect=True)
    state = r.cache_stamp(r.cached(cache), inputs.input_ids.size(1) + 127)
    return r.describe(ids, raw, scores, state), raw


def layer_calls(layer, fla, rms):
    def fused(x, g):
        return fla.layers.FusedRMSNormGated.forward(layer, x, g)

    def single(x, g):
        return rms.rms_norm_gated_gb10(
            x, g, layer.weight, layer.variance_epsilon, layer.activation
        )

    return {"torch": layer.forward, "fla": fused, "krew": single}


def probe(a, tok, fla, ref, rms):
    import kernels

    model = r.b.load_model(a.root)
    layers = model.model.language_model.layers
    norms = [
        layer.linear_attn.norm
        for layer in layers
        if layer.layer_type == "linear_attention"
    ]
    ev.check(
        len(layers) == 40
        and len(norms) == 30
        and all(
            n.activation == "sigmoid" and n.variance_epsilon == 1e-6 for n in norms
        ),
        "Wrong model",
    )
    ev.check(
        rms.single._plan(norms[0].weight.device) is not None, "GB10 preflight failed"
    )
    ops = {m: layer_calls(m, fla, rms) for m in norms}
    records = {}
    prompts = r.inputs(tok)
    originals = {}

    def reject(*args, **kwargs):
        raise RuntimeError("Unexpected eager fallback in the GB10 single kernel")

    for key, inputs in prompts.items():
        length = inputs.input_ids.size(1)
        measurements = []
        captured = [[], []]

        def hook(
            layer, args, output, n=length, measurements=measurements, captured=captured
        ):
            j = len(measurements)
            step, idx = divmod(j, 30)
            x, g = args
            ev.check(
                norms[idx] is layer
                and x.shape == g.shape == ((n if step == 0 else 1) * 32, 128),
                "Changed gate order",
            )
            fn = ops[layer]
            measurements.append(
                observe(x, g, layer.weight, output, fn["fla"], fn["krew"])
            )
            if step < 2:
                captured[step].append((x.clone(), g.clone(), fn))

        with ExitStack() as stack:
            stack.enter_context(patch.object(rms.single, "_reference", reject))
            for norm in norms:
                stack.callback(norm.register_forward_hook(hook).remove)
            expected, raw = native(model, inputs)
        study.equal(expected, ref["traces"][key], "Observed BF16 run")
        originals[key] = raw
        stats = torch.stack(measurements).cpu()
        counts = stats.sum(0).tolist()
        total = dict(zip(check.FIELDS, counts, strict=True))
        total["max_abs"] = float(
            stats[:, 7].int().contiguous().view(torch.float32).max()
        )
        with patch.object(rms.single, "_reference", reject):
            timings = [time_layers(group) for group in captured]
        rec = {
            "totals": total,
            "prompt": length,
            "calls": len(measurements),
            "changed_by_layer": [int(stats[i::30, 2].sum()) for i in range(30)],
            "changed_by_step": stats[:, 2].view(-1, 30).sum(1).tolist(),
            "timings": timings,
        }
        records[key] = rec
        del captured, stats
        print("observed", key, total, flush=True)
    repo = kernels.LayerRepository(
        "kernels-community/fla", version=3, layer_name="FusedRMSNormGated"
    )
    with kernels.use_kernel_mapping({"RMSNormGated": {"cuda": repo}}):
        for norm in norms:
            kernels.kernelize(norm, mode=kernels.Mode.INFERENCE, use_fallback=False)
    ev.check(all(m.forward != ops[m]["torch"] for m in norms), "Layer mapping skipped")
    for key, inputs in prompts.items():
        calls = []

        def count(layer, args, out, calls=calls):
            ev.check(norms[len(calls) % 30] is layer, "Wrong order")
            calls.append(1)

        with ExitStack() as stack:
            for layer in norms:
                stack.callback(layer.register_forward_hook(count).remove)
            trace, logits = native(model, inputs)
        different = (
            (logits.view(torch.int32) != originals[key].view(torch.int32))
            .sum(-1)
            .tolist()
        )
        records[key].update(trace=trace, mapped=len(calls), changed_logits=different)
        print("mapped", key, len(calls), sum(different), flush=True)
    return records


def answer(a, tok, fla, trace, ref):
    api, binary, att, _ = dash.modules()
    model = api.load_lossless(a.root, dense="extended")
    api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    counts = Counter()

    def gate(x, g, w, eps, activation):
        ev.check(eps == 1e-6 and activation == "sigmoid", "Wrong gate constants")
        counts["capture" if torch.cuda.is_current_stream_capturing() else "host"] += 1
        layer = SimpleNamespace(weight=w, variance_epsilon=eps, activation=activation)
        return fla.layers.FusedRMSNormGated.forward(layer, x, g)

    adapter = SimpleNamespace(rms_norm_gated_gb10=gate)
    draft = api.load_mtp(
        a.root, depth=7, adaptive=True, binary=binary, projection_bits=(8, 4)
    )
    rows = []
    tokens = []
    cases = list(holdout.questions(r.q))
    with api.decoder(
        model,
        att,
        rms=adapter,
        router=True,
        accelerated=True,
        draft=draft,
        screen_head=True,
        screen_bits=4,
        retain_prefill=True,
        rust_gate_kv=True,
        capacity=2048,
    ) as runner:
        observed = r.runner_stamp(runner, tok)
        study.equal(
            observed,
            {k: v["trace"] for k, v in trace["cases"].items()},
            "Direct mapped model and graph",
        )
        setup = dict(counts)
        print("matched mapped model", setup, flush=True)
        counts.clear()
        buffer = torch.empty(64 * 2**20, device="cpu", dtype=torch.uint8)
        for i, case in enumerate(cases):
            before = runner.head.projected
            row, _, ids = final_eval.answer(None, runner, tok, case, buffer)
            ev.check(
                runner.head.projected == before,
                "Screened output in the full-logit check",
            )
            rows.append(row)
            tokens.append(ids)
            if (i + 1) % 50 == 0:
                print("graded", i + 1, sum(x["correct"] for x in rows), flush=True)
    for sample, ids in zip(rows, tokens, strict=True):
        ev.check(
            accuracy.digest(ids) == sample["output_sha256"],
            "Missing private token history",
        )
    r.save(a.private / "hf-fla-v3.json", tokens)
    return {
        "profile": "hf-fla-v3",
        "control": ref["verified"],
        "protocol": ref["protocol"],
        "trace": trace["verified"],
        "traces": ev.fingerprint(observed),
        "setup": setup,
        "calls": dict(counts),
        "results": rows,
        "draft_bytes": draft.nbytes,
    }


@torch.inference_mode()
def run(a):
    import kernels

    r.setup()
    fla_package.configure(a.packages)
    mod = kernels.get_kernel("kernels-community/fla", version=3, backend="cuda")
    ev.check(
        Path(mod.__file__).samefile(a.packages / "fla/build/torch-cuda/__init__.py"),
        "Wrong FLA package",
    )
    ref, base = check.prior(a.records, a.panel, True)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    dst = a.out / (a.mode + ".json")
    ev.check(not dst.exists(), "Expected a new record")
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    data.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        pin=fla_package.PINS,
    )
    if a.mode == "trace":
        rms = kernels.get_local_kernel(search_check.summarize.RMS / "build")
        data["cases"] = probe(a, tok, mod, ref, rms)
        data["control"] = ev.fingerprint(ref["traces"])
        data["verified"] = ev.fingerprint(data)
        r.save(dst.with_suffix(".pending"), data)
        check.audit_trace(data, ref, git=True)
    else:
        trace = ev.read(a.out / "trace.json")
        check.audit_trace(trace, ref, git=True)
        data.update(answer(a, tok, mod, trace, base))
        data["verified"] = ev.fingerprint(data)
        r.save(dst.with_suffix(".pending"), data)
        check.audit_answers(data, trace, ref, base, git=True)
    dst.with_suffix(".pending").replace(dst)
    print("verified", a.mode, data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "packages", "records", "panel", "out", "private"):
        p.add_argument(name, type=Path)
    p.add_argument("mode", choices=("trace", "answers"))
    run(p.parse_args())
