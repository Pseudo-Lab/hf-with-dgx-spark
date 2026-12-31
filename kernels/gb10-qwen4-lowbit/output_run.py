"""Single-position GB10 attention output projections. Keep every BF16 bit."""

import argparse
import importlib
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import block_run
import evidence as ev
import greedy_check
import lane_bench
import lane_check
import output_check as check
import record as r
import retrieval_check
import search_check
import study


def env(builds):
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    data["build"] = {p.name: study.experiment.check_build(p) for p in builds}
    return data


def group(api, mod, binding, reader, kind, key, layers):
    raw = []
    shared = []
    prior = []
    for i in layers:
        path = f"model.language_model.layers.{i}.{kind}.{key}.weight"
        w = reader.tensor(path, check.SHAPE, torch.bfloat16).cuda()
        raw.append(w)
        view = w.view(*mod.EXTRA[key])
        old = api.lossless.encode(view)
        api.lanes.transform(old)
        prior.append(old)
        shared.append(mod.Projection(view, binding))
    seed = 741 + 32 * check.previous.SEEDS[key] + 1
    gen = torch.Generator(device="cuda").manual_seed(seed)
    xs = [
        torch.randn(1, 1, 4096, dtype=w.dtype, device=w.device, generator=gen)
        for w in raw
    ]
    gold = [torch.nn.functional.linear(x, w) for x, w in zip(xs, raw, strict=True)]
    digest = lane_bench.digest(gold)
    graphs = {}
    # Change only the selected function and the launch geometry. These
    # Python decisions are captured once, never repeated during timing.
    for mode in check.MODES:
        warps = 2 if mode.endswith("2") else 8
        for p in shared:
            p.share_input = mode.startswith("share")
        tables = prior if mode == "lane" else shared
        with (
            patch.object(mod, "OUTPUT_WARPS", {**mod.OUTPUT_WARPS, 1: warps}),
            patch.object(mod, "SHARED_WARPS", warps),
        ):
            graph, out = lane_bench.execute(
                lambda x, w: api.pairs.project(binding, x, w),
                list(zip(xs, tables, strict=True)),
            )
        ev.check(lane_bench.digest(out) == digest, "Changed GEMV before timing")
        graphs[mode] = graph, out
    times = {m: [] for m in check.MODES}
    for order in check.schedule()[: check.WARM]:
        for m in order:
            graphs[m][0].replay()
    torch.cuda.synchronize()
    for order in check.schedule():
        for m in order:
            times[m].append(lane_bench.elapsed(graphs[m][0]))
    after = {k: lane_bench.digest(out) for k, (_, out) in graphs.items()}

    def restored(weights):
        return lane_bench.digest(
            api.kernels.unpack(t).view(check.SHAPE) for t in weights
        )

    return {
        "layers": layers,
        "source": [accuracy.checksum(v) for v in raw],
        "shared": restored(shared),
        "prior": restored(prior),
        "input": lane_bench.digest(xs),
        "expected": digest,
        "after": after,
        "ms": times,
    }


@torch.inference_mode()
def tiles(a):
    path = a.folder / "tiles.json"
    ev.check(not path.exists(), "Choose a fresh tile folder")
    ref = ev.read(a.records / "reference.json")
    data = env((ev.HERE,))
    api = kernels.get_local_kernel(ev.HERE / "build")
    mod = importlib.import_module(api.__name__ + ".qkv")
    binding = mod.qualify(torch.device("cuda:0"), projections=True)
    ev.check(
        mod.SHARED_WARPS == 8 and mod.OUTPUT_WARPS[1] == 2, "Changed shared dispatch"
    )
    reader = api.loader._Shards(a.root)
    data.update(
        order=check.schedule(),
        replays=lane_check.REPEATS,
        warmup=check.WARM,
        groups={
            k: group(api, mod, binding, reader, *args)
            for k, args in check.GROUPS.items()
        },
    )
    data["verified"] = ev.fingerprint(data)
    print(check.tiles(data, ref, git=True), flush=True)
    r.save(path, data)


def attach_capture(stack, weights, share):
    calls = Counter()
    for w in weights:
        w.share_input = share
        owner, table, launch = w.tiles.binding
        names = {id(table[k]): k for k in ("attn_out_shared", "attn_out_d1")}

        def watch(fn, blocks, threads, *tensors, _names=names, _fn=launch):
            if torch.cuda.is_current_stream_capturing():
                k = _names[id(fn)]
                ev.check(
                    (blocks, threads) == ((128, 256) if share else (512, 64)),
                    "Wrong output grid",
                )
                calls[k] += 1
            _fn(fn, blocks, threads, *tensors)

        stack.enter_context(patch.object(w.tiles, "binding", (owner, table, watch)))
    return calls


def model(a):
    path = a.folder / "model.json"
    ev.check(
        not path.exists() and a.public is not None,
        "Use a fresh model folder and supply --public",
    )
    ref, _, _, plain = greedy_check.controls(a.records, a.prior, git=True)
    data = env(search_check.BUILDS)
    data.update(baseline=plain["verified"], runs=[])
    api, _, att, rms = [
        kernels.get_local_kernel(p / "build") for p in search_check.BUILDS
    ]
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    target = api.load_lossless(a.root, dense="extended")
    api.prepare_(target, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    weights = [
        getattr(owner, attr).packed
        for owner, attr in api.dense.targets(target, "extended")
        if attr in ("out_proj", "o_proj")
    ]
    ev.check(
        len(weights) == 40 and len({id(w) for w in weights}) == 40, "Missing projection"
    )
    for i, key in enumerate(check.ORDER):
        share = key == "B"
        row = {"method": key, "run": i, "shared": share}
        print("capture", i, key, flush=True)
        with torch.inference_mode(), ExitStack() as stack:
            with ExitStack() as observed:
                calls = attach_capture(observed, weights, share)
                runner = stack.enter_context(
                    api.decoder(
                        target,
                        att,
                        rms=rms,
                        router=True,
                        accelerated=True,
                        screen_head=True,
                        screen_bits=4,
                        retain_prefill=True,
                        rust_gate_kv=True,
                        capacity=2048,
                    )
                )
                row["dispatch"] = dict(calls)
                fn = "attn_out_shared" if share else "attn_out_d1"
                ev.check(row["dispatch"] == {fn: 40}, f"Incorrect capture {calls}")
            row["trace"], row["screened"] = block_run.traces(runner, tok, ref, 0)
            row["before"] = r.hardware()
            row["public"] = accelerated.public(
                runner, 0, tok, a.public, plain["public"]["samples"]
            )
            row["after"] = r.hardware()
        del runner
        accelerated.release()
        data["runs"].append(row)
        print(i, key, search_check.aggregate(row["public"]["samples"]), flush=True)
    data["verified"] = ev.fingerprint(data)
    print(check.full(data, ref, plain, git=True), flush=True)
    r.save(path, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("tiles", "model"))
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--prior", type=Path, default=ev.OUT.parent / "accelerated")
    p.add_argument("--public", type=Path)
    a = p.parse_args()
    r.setup()
    (model if a.mode == "model" else tiles)(a)
