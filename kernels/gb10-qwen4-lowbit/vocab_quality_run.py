"""Compare language model heads without changing the hidden states of Qwen 4."""

import argparse
import json
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path

import basalt_quality_run as runner
import basalt_score
import record
import retrieval_check
import search_check
import study
import torch
import vocab_quality_check as check
import wiki_trace
from safetensors import safe_open
from vocab_quality_check import base, ev


def importance(gain):
    """Equal independent residual streams, unit second moment, equal gate gain.

    Qwen 4 scales groupwise RMS-normalized streams by 1 + weight, then
    mixes them with a sigmoid gate. Ignoring correlations and the variation
    in that gate gives a diagonal estimate, not an observed activation.
    """
    ev.check(
        gain.dtype == torch.bfloat16
        and gain.shape == (8192,)
        and torch.isfinite(gain).all(),
        "Expected 4 x 2048 RMSNorm gains",
    )
    std = (1 + gain.float().view(4, 2048)).square().mean(dim=0).sqrt()
    return (std / std.mean().clamp_min(1e-8)).clamp(1 / 16, 16)


def read(root, key):
    files = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    with safe_open(root / files[key], framework="pt", device="cpu") as f:
        return f.get_tensor(key).to(device="cuda")


def error(weight, ref, std):
    # Per-channel energy in FP64, bounded by 4,096 rows of scratch.
    accum = torch.zeros((2, 2048), dtype=torch.float64, device=ref.device)
    for w, x in zip(weight.split(4096), ref.split(4096), strict=True):
        accum[0].add_((w.float() - x.float()).double().square().sum(0))
        accum[1].add_(x.double().square().sum(0))
    raw, scaled = accum.sum(1), (accum * std.double().square()).sum(1)
    return [(p[0] / p[1]).item() for p in (raw, scaled)]


def prepare(model, api, root, slab):
    dense = import_module(api.__name__ + ".dense")
    src = read(root, check.HEAD)
    gains = read(root, check.NORM)
    raw = {
        check.HEAD: wiki_trace.digest(src, slab),
        check.NORM: wiki_trace.digest(gains, slab),
    }
    ev.check(
        raw == check.ORIGINAL
        and src.shape == (ev.V, 2048)
        and src.dtype == torch.bfloat16,
        "Different snapshot",
    )
    prior = importance(gains)
    info = {
        "inputs": raw,
        "importance": wiki_trace.digest(prior, slab),
        "bytes": {},
        "dense": {},
        "error": {},
    }
    tiles = src.view(check.SHAPE)
    weights = {}
    # All choices are fixed before any prompt data is loaded.
    for mode in check.MODES:
        if mode == "bf16":
            w = src
            length = w.nbytes
        else:
            if mode == "w4":
                t = model.lm_head.packed
            elif mode == "norm4":
                t = dense.pack(
                    tiles, 4, group=32, prior=prior.expand(97, 2048).contiguous()
                )
            else:
                t = dense.symmetric.pack(tiles)
            length = t.nbytes
            restored = dense.unpack(t)
            dense._same(restored, t.reference())
            w = restored.view(ev.V, -1)
        info["bytes"][mode] = length
        info["dense"][mode] = wiki_trace.digest(w, slab)
        info["error"][mode] = error(w, src, prior)
        weights[mode] = w
    check.projection(info)
    return info, weights


def step(d, entry, ref, model, api, slab, weights, control):
    hidden = []

    def capture(_module, args):
        (x,) = args
        hidden.append(x.detach())

    with model.lm_head.register_forward_pre_hook(capture):
        baseline = runner.exercise(model, api, ref, entry, slab)
    ev.check(baseline == control and len(hidden) == 1, "Changed Channel4 or W3 control")
    (x,) = hidden
    meta = entry[0]
    ev.check(
        x.shape == (1, meta["tokens"], 2048) and x.dtype == torch.bfloat16,
        "Unexpected head input",
    )
    d["hidden"].append(wiki_trace.digest(x, slab))
    for key, w in weights.items():
        logits = torch.nn.functional.linear(x, w)
        h = wiki_trace.digest(logits, slab)
        if key == "w4":
            ev.check(
                h == baseline["bf16"],
                "Saved hidden states do not reconstruct all logits",
            )
            row = baseline
        else:
            row = (
                meta
                | {"bf16": h, "lanes": {}}
                | basalt_score.score(logits[0], ref, entry)
            )
            base.validate_row(row, d["profile"])
        d["scores"][key].append(row)
        del logits


@torch.inference_mode()
def run(a):
    record.setup()
    torch.cuda.reset_peak_memory_stats()
    anchor = check.baseline(a.inputs, a.profile, True)
    d = record.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        source=anchor["source"],
        profile=a.profile,
        control=anchor["verified"],
        suite=base.suite.META,
        disk=check.payload(a.profile),
        hidden=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        scores={mode: [] for mode in check.MODES},
    )
    a.folder.mkdir(exist_ok=True, parents=True)
    target = a.folder / (a.profile + ".json")
    pending = target.with_suffix(".pending")
    ev.check(not target.exists() and not pending.exists(), "Choose a new folder")
    with ExitStack() as stack:
        model, api = runner.load(a, d, stack, None)
        slab = torch.empty(32 * 2**20, dtype=torch.uint8)
        d["projection"], weights = prepare(model, api, a.root, slab)
        print("projection", d["projection"]["error"], flush=True)
        ref, entries = base.suite.load(a.public)
        base.reference([e[0] for e in entries])
        for pos, (entry, control) in enumerate(
            zip(entries, anchor["scores"], strict=True), 1
        ):
            step(d, entry, ref, model, api, slab, weights, control)
            if pos == 1 or not pos % 25:
                print(a.profile, pos, torch.cuda.max_memory_allocated(), flush=True)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    record.save(pending, d)
    check.audit(ev.read(pending), a.inputs, a.profile, True)
    pending.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "private", "inputs", "public", "folder"):
        p.add_argument(arg, type=Path)
    p.add_argument("profile", choices=tuple(check.ANCHORS))
    run(p.parse_args())
