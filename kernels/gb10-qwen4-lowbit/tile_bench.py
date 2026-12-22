"""Isolate prefix tiling with one deliberately inexact negative control."""

import argparse
import importlib
from pathlib import Path

import torch

import accuracy
import evidence as ev
import record as r
import study
import summarize
import tile_check as check


def sample(n, heads):
    return torch.randn(
        (1, n, heads, 256), device="cuda", dtype=torch.bfloat16
    ).transpose(1, 2)


def evaluate(p, n):
    q, k, v = sample(n, 16), sample(n, 2), sample(n, 2)
    scores = torch.randn((1, n, (n + 3) // 4), device=q.device)
    pos = torch.arange(n + 1, device=q.device).view(1, -1)
    selected = p.qsa._select(scores, pos)
    del scores
    ev.check(p.eligible(q, k, v, selected), "Backend or input guard rejected test")
    inputs = {"q": q, "k": k, "v": v, "selected": selected}

    def run(method):
        if method == "expanded":
            return (
                torch.nn.functional.scaled_dot_product_attention(
                    q,
                    k.repeat_interleave(8, 1),
                    v.repeat_interleave(8, 1),
                    p.qsa._selection_mask(selected, n),
                    scale=0.0625,
                )
                .transpose(1, 2)
                .contiguous()
            )
        if method == "shared":
            return p.sdpa._shared(q, k, v, p.qsa._selection_mask(selected, n))
        if method == "truncated":
            # Deliberately remove *all* future keys, even the last masked
            # tile. Never call this negative control from a generation path.
            y = q.new_empty((1, n, 16, 256))
            for i in range(0, n, 1024):
                j = min(i + 1024, n)
                live = p.qsa._selection_mask(selected[:, i:j], j)
                y[:, i:j] = p.sdpa._shared(q[:, :, i:j], k[:, :, :j], v[:, :, :j], live)
            return y
        chunk = int(method)
        if not p.eligible(q, k, v, selected, chunk):
            raise RuntimeError("Eligibility changed")
        return p.prefill(q, k, v, selected, chunk)

    seen = {}
    base = run("expanded")
    ev.check(torch.isfinite(base).all().item(), "Non-finite reference")
    for method in check.METHODS:
        z = run(method)
        ev.check(z.dtype == torch.bfloat16 and z.shape == base.shape, "Wrong output")
        different = int((z.view(torch.int16) != base.view(torch.int16)).sum().item())
        if method != "truncated" and different:
            raise ValueError((n, method, different))
        seen[method] = {
            "changed": different,
            "digest": accuracy.checksum(z),
            "ms": [],
            "extra_bytes": 0,
        }
        del z
    del base
    # Rotate start offsets. Measurement includes mask construction,
    # allocation, the safety test and host-device synchronization.
    for i in range(check.ROUNDS):
        for key in check.METHODS[i:] + check.METHODS[:i]:
            torch.cuda.reset_peak_memory_stats()
            used = torch.cuda.memory_allocated()
            start = r.clock()
            y = run(key)
            end = r.clock()
            row = seen[key]
            row["ms"].append((end - start) / 1e6)
            row["extra_bytes"] = max(
                row["extra_bytes"], torch.cuda.max_memory_allocated() - used
            )
            del y
    return {
        "n": n,
        "shape": [1, n, 16, 256],
        "inputs": {key: accuracy.checksum(x) for key, x in inputs.items()},
        "measurements": seen,
    }


def phase(kernel, kind, n):
    if kind == "index":
        import math

        qsa = kernel.qsa
        scores = torch.randn(
            (1, n, 4, (n + 3) // 4), device="cuda", dtype=torch.float32
        )
        scores[:, ::5].zero_()
        pos = torch.arange(n + 1, device="cuda")[None]
        payload = {"scores": scores, "positions": pos}

        def base():
            return (qsa._select(scores.relu().sum(-2) / math.sqrt(128), pos),)

        def candidate():
            return (qsa._from_heads(scores, pos),)

        names = ["indices"]
    else:
        pf = importlib.import_module(kernel.__name__ + ".prefill")

        def rand(heads):
            return torch.randn((1, n, heads, 128), device="cuda", dtype=torch.bfloat16)

        q, k, v = rand(16), rand(16), rand(32)
        g = torch.rand(1, n, 32, device="cuda") * -0.2
        beta = torch.rand(1, n, 32, device="cuda", dtype=torch.bfloat16)
        state = torch.randn(1, 32, 128, 128, device="cuda")
        args = pf._prepare(q, k, v, g, beta, state)
        del q, k, v, g, beta, state
        payload = dict(zip(check.SCAN_INPUTS, args[:-1], strict=True))

        def base():
            return pf._loop(*args)

        def candidate():
            ev.check(pf.chunk_scan.eligible(*args), "Unexpected scan fallback")
            return pf.chunk_scan.scan(*args)

        names = ["out", "state"]

    def stamp(xs):
        sizes = check.phase_sizes(kind, n)
        result = {}
        for label, x in zip(names, xs, strict=True):
            ev.check(x.numel() == sizes[label], "Wrong output size")
            target = {
                "indices": torch.int32,
                "out": torch.bfloat16,
                "state": torch.float32,
            }[label]
            ev.check(
                x.dtype == target and torch.isfinite(x).all().item(), "Invalid output"
            )
            result[label] = accuracy.checksum(x)
        return result

    hashes = {key: accuracy.checksum(x) for key, x in payload.items()}
    samples = {}
    paths = {"prior": base, "fused": candidate}
    for method, fn in paths.items():
        samples[method] = {"outputs": stamp(fn()), "ms": [], "extra_bytes": 0}
    ev.check(
        samples["prior"]["outputs"] == samples["fused"]["outputs"],
        "Different prefill results",
    )
    for i in range(check.PHASE_ROUNDS):
        for name in ("prior", "fused") if i % 2 == 0 else ("fused", "prior"):
            torch.cuda.reset_peak_memory_stats()
            used = torch.cuda.memory_allocated()
            start = r.clock()
            y = paths[name]()
            end = r.clock()
            row = samples[name]
            row["ms"].append((end - start) / 1e6)
            row["extra_bytes"] = max(
                row["extra_bytes"], torch.cuda.max_memory_allocated() - used
            )
            del y
    return {"n": n, "operator": kind, "inputs": hashes, "runs": samples}


@torch.inference_mode()
def benchmark(a):
    dest = a.folder / "tiles.json"
    if dest.exists():
        raise FileExistsError(dest)
    r.setup()
    meta = r.environment([summarize.SOURCES.get(f, ev.HERE) / f for f in check.SOURCES])
    meta["build"] = study.experiment.check_build(summarize.ATTN)
    kernel = study.experiment.kernel()
    passage = importlib.import_module(kernel.__name__ + ".passage")
    meta["tests"] = []
    for n in check.LENGTHS:
        trial = evaluate(passage, n)
        meta["tests"].append(trial)
        print(
            n,
            [(k, diff, t) for _, k, _, diff, t, *_ in check.ratios(trial)],
            flush=True,
        )
    meta["phases"] = []
    for kind, n in check.PHASES:
        case = phase(kernel, kind, n)
        print(check.phase_rows(case), flush=True)
        meta["phases"].append(case)
    meta["verified"] = ev.fingerprint(meta)
    check.audit(meta, ev.read(a.records / "reference.json"), True)
    r.save(dest, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    benchmark(p.parse_args())
