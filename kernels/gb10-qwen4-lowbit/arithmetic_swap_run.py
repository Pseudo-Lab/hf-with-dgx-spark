"""Exchange entire expert projections with no graph replay and evaluate the first token."""

import argparse
import gc
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import torch

import accuracy
import arithmetic_swap_check as check
import dash_run as dash
import evidence as ev
import record as r
import retrieval_check
import search_check
import study


def inventory(path):
    # Hash each tensor and the complete file in one sequential CPU pass.
    # No CUDA dereference of an mmap. Never serialize weights or file paths.
    sha = hashlib.sha256()
    with path.open("rb") as f:

        def read(n):
            b = f.read(n)
            ev.check(len(b) == n, "Truncated file")
            sha.update(b)
            return b

        n = int.from_bytes(read(8), "little")
        ev.check(0 < n <= 16 << 20, "Invalid header")
        header = json.loads(read(n))
        header.pop("__metadata__")
        tensors = {}
        pos = 0
        for name, meta in sorted(
            header.items(), key=lambda item: item[1]["data_offsets"]
        ):
            begin, end = meta["data_offsets"]
            ev.check(begin == pos and end >= begin, "Invalid tensor offset")
            h = hashlib.sha256()
            while pos < end:
                block = read(min(8 << 20, end - pos))
                h.update(block)
                pos += len(block)
            tensors[name] = [meta["dtype"], meta["shape"], end - begin, h.hexdigest()]
        ev.check(not f.read(1), "Unaccounted bytes")
    return {"sha": sha.hexdigest(), "tensors": tensors}


def heads(runner, ids):
    # No decode graph here: each intervention starts from a fresh model
    # prefill with no history. Project every vocabulary item once.
    ev.check(not runner.busy and not runner._prefill_graphs, "No graph reuse")
    logits = runner._front(ids).logits.reshape(-1).float()
    ev.check(
        logits.numel() == ev.V and torch.isfinite(logits).all(), "Incomplete vocabulary"
    )
    top = logits.argmax().item()
    return {
        "id": top,
        "score": logits[top].item(),
        "digits": logits[15:25].tolist(),
        "digest": accuracy.checksum(logits),
    }


@contextmanager
def load(a, paths):
    host, other = check.MODELS
    api, _, att, rms = dash.modules()
    peer = api.load_cache(a.root, paths[other])
    api.prepare_(peer, rust_w3=False)
    donors = [layer.mlp.experts for layer in peer.model.language_model.layers]
    del peer
    gc.collect()
    torch.cuda.empty_cache()
    model = api.load_cache(a.root, paths[host])
    api.prepare_(model, rust_w3=True)
    settings = check.arithmetic.code.settings(host)
    with api.decoder(model, att, rms=rms, **settings) as runner:
        ev.check(
            runner.head is None and runner.predictor is None, "Direct comparison only"
        )
        yield runner, donors


def experiment(runner, donors, questions, order, measure=heads):
    layers = runner.text.layers
    originals = [x.mlp.experts for x in layers]
    ev.check(len(originals) == len(donors) == 40, "Wrong target")
    candidates = []
    for original, peer in zip(originals, donors, strict=True):
        # Each replacement keeps its own immutable packed buffers and
        # storage signature. Never edit a captured module's contents.
        pair = type(original)
        ev.check(type(peer) is pair, "Mismatched expert module")
        candidates.append(
            (
                original,
                pair(original, peer.up, original.down),
                pair(original, original.up, peer.down),
                peer,
            )
        )
    samples = {str(q): {} for q in questions}
    try:
        for j, mask in enumerate(order):
            m = int(mask, 16)
            for i, layer in enumerate(layers):
                layer.mlp.experts = candidates[i][(m >> (2 * i)) & 3]
            for q, x in questions.items():
                samples[str(q)][mask] = measure(runner, x)
            if j % 32 == 0 or j == len(order) - 1:
                print(
                    "checked",
                    j + 1,
                    len(order),
                    mask,
                    samples["43"][mask]["id"],
                    flush=True,
                )
    finally:
        for layer, op in zip(layers, originals, strict=True):
            layer.mlp.experts = op
    restored = {str(q): measure(runner, x) for q, x in questions.items()}
    return samples, restored


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(parents=True, exist_ok=True)
    out = a.folder / "result.json"
    pending = out.with_suffix(".pending")
    ev.check(not (out.exists() or pending.exists()), "Use a fresh destination")
    refs = check.controls(a)
    paths = {tag: a.private / (tag + ".safetensors") for tag in check.MODELS}
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        weights={k: inventory(path) for k, path in paths.items()},
        references={k: v["verified"] for k, v in refs.items()},
        host=check.MODELS[0],
        questions=list(check.QUESTIONS),
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    changed = check.inventory(d["weights"], refs)
    same = sum(1 << j for j, k in enumerate(check.NAMES) if k not in changed)
    order = check.masks(same)
    print("different projections", len(changed), "masks", len(order), flush=True)
    with load(a, paths) as (runner, donors):
        questions = {
            q: torch.tensor(
                [refs[check.MODELS[0]]["inputs"][q - 10]],
                dtype=torch.int64,
                device=runner.device,
            )
            for q in check.QUESTIONS
        }
        d["rows"], d["restored"] = experiment(runner, donors, questions, order)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    result = check.audit(ev.read(pending), refs, True)
    print(result["questions"]["43"], flush=True)
    pending.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    run(p.parse_args())
