"""Direct launch scan for 32-position expert tiles with unchanged compiled kernels."""

import hashlib
import sys
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

import accelerated
import accuracy
import dash_run as dash
import evidence as ev
import int8_panel_check as check
import record as r
import search_check
import study

WARP_COUNTS = (1, 2, 4, 8)
ORDERS = [
    (0, 1, 2, 4, 8),
    (1, 2, 4, 8, 0),
    (2, 4, 8, 0, 1),
    (4, 8, 0, 1, 2),
    (8, 0, 1, 2, 4),
]
REPEATS = 5


def inputs(copies):
    if copies in (50, 101):
        g = torch.Generator(device="cpu").manual_seed(741)
        return (
            torch.randn(50 if copies == 50 else 128, 256, generator=g)
            .topk(8, dim=-1)
            .indices
        )
    return torch.tensor(check.labels(copies), dtype=torch.long).view(128, 8)


def sweep(api, runner, profile, part, copies):
    w = getattr(runner.text.layers[check.LAYER].mlp.experts, part)
    _, m, k = w.shape
    dev = w.low.device
    labels = inputs(copies).to(dev)
    slots = labels.numel()
    x = torch.randn(
        slots // 8 if k == 2048 else slots,
        k,
        device=dev,
        dtype=torch.bfloat16,
        generator=torch.Generator(device=dev).manual_seed(741 + k),
    )
    graphs = {}
    outputs = {}
    jobs = []
    results = []

    def launch(n):
        mapped = api.front._gather(runner.front, labels, tile=(32 if n else 8))
        if profile == check.queue.micro.PEER:
            return api.kernels.fragments.project(x, w, labels, mapped=mapped)
        return api.microscale.project(x, w, labels, mapped=mapped)

    for n in (0, *WARP_COUNTS):
        launch(n)
        graph = torch.cuda.CUDAGraph()
        seen = []
        original = api.front._launch

        def override(
            fn, blocks, threads, *args, n=n, seen=seen, original=original, **kwargs
        ):
            if (
                n
                and len(args) == 8
                and kwargs.get("rows") == slots
                and args[0].data_ptr() == x.data_ptr()
            ):
                if blocks * threads != m * 2 or threads != (128 if k == 2048 else 256):
                    raise ValueError("Unexpected projection grid")
                seen.append((blocks, threads))
                return original(fn, m // (16 * n), 32 * n, *args, **kwargs)
            return original(fn, blocks, threads, *args, **kwargs)

        api.front._launch = override
        try:
            with api.front.observe(graph_only=True) as hits, torch.cuda.graph(graph):
                mark = api.checks._CAPTURING.set(True)
                try:
                    output = launch(n)
                finally:
                    api.checks._CAPTURING.reset(mark)
        finally:
            api.front._launch = original
        ev.check(
            hits == [check.kernel(profile, part, 32 if n else 8)]
            and len(seen) == int(bool(n)),
            f"Bad capture {n} {hits} {seen}",
        )
        graph.replay()
        ev.check(
            output.shape == (slots, m) and torch.isfinite(output).all().item(),
            "Bad projection",
        )
        graphs[n] = graph
        outputs[n] = output
        if n:
            ev.check(
                torch.equal(output.view(torch.int16), outputs[0].view(torch.int16)),
                "Changed output",
            )
    for order in ORDERS + list(reversed([tuple(reversed(seq)) for seq in ORDERS])):
        for n in order:
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(REPEATS):
                graphs[n].replay()
            b.record()
            jobs.append((n, a, b))
    torch.cuda.synchronize()
    for n, a, b in jobs:
        results.append([n, a.elapsed_time(b)])
    times = [
        median(t for j, t in results if j == n) * 1000 / REPEATS
        for n in (0, *WARP_COUNTS)
    ]
    keys = [accuracy.checksum(outputs[n]) for n in (0, *WARP_COUNTS)]
    ev.check(len(set(keys)) == 1, "Replay changed output")
    print(profile, part, copies, [round(t, 1) for t in times], flush=True)
    return {
        "profile": profile,
        "part": part,
        "copies": copies,
        "slots": slots,
        "input": accuracy.checksum(x),
        "labels": accuracy.checksum(labels),
        "outputs": keys,
        "times": results,
    }


@torch.inference_mode()
def main(root, priv, folder, out):
    r.setup()
    api, _, _, _ = dash.modules()
    dev = torch.device("cuda:0")
    binding = api.front.qualify(dev)
    for profile in ("microscale", "ring-mid"):
        dest = folder / (profile + ".json")
        if dest.is_file():
            continue
        path = priv / (profile + ".safetensors")
        panel = ev.read(out / "packed-tiles" / dest.name)
        ev.check(study.file_hash(path) == panel["cache"], "Changed input model")
        model = api.load_cache(root, path)
        api.prepare_(model, rust_w3=profile == "ring-mid")
        worker = SimpleNamespace(text=model.model.language_model, front=binding)
        d = {
            "driver": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "build": {
                p.name: study.experiment.check_build(p) for p in search_check.BUILDS
            },
            "prior": panel["verified"],
            "sweeps": [],
        }
        for part in ("up", "down"):
            for copies in (4, 8, 16, 32, 128, 50, 101):
                d["sweeps"].append(sweep(api, worker, profile, part, copies))
        d["verified"] = ev.fingerprint(d)
        r.save(dest, d)
        del worker, model
        accelerated.release()
        print("verified", profile, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
