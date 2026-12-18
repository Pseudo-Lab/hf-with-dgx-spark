"""Measure dispatch as a function of prompt length without a model checkpoint."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import torch
import torch.nn.functional as F
from kernels import get_local_kernel

import prefill_shape_check as verify
import record
import study
from evidence import HERE, check, fingerprint, read
from vocab_extent import digest


class Projection:
    def __init__(self, w):
        self._gb10_prompt_weight = w

    def __call__(self, x):
        return F.linear(x, self._gb10_prompt_weight)


def values(k, n, stress):
    seed = 1263290 + n + int(stress)
    torch.manual_seed(seed)
    w = (torch.randn(n, k, device="cuda") / k**0.5).bfloat16()
    x = torch.randn(1, 2048, k, device="cuda").bfloat16()
    if stress:
        x[:, :, 4::79] *= 2.0**16
        x[:, :, 7::97] *= 2.0**-116
        x[:, 3, 7] = 2.0**25
        x[:, 3, k - 11] = -(2.0**25)
        w[:, k - 11] = w[:, 7]
    return seed, w, x


def compare(api, x, w, lengths, *, timing=False):
    proj = Projection(w)
    t = x[:, : sum(lengths)]
    parts = t.split(lengths, dim=1)

    def serial():
        return [proj(s) for s in parts]

    def packed():
        return api.packed(t, proj, lengths)

    item = {
        "lengths": lengths,
        "one": digest(torch.cat(serial(), dim=1)),
        "joint": digest(proj(t)),
        "packed": digest(torch.cat(packed(), dim=1)),
    }
    check(
        item["one"] == item["packed"]
        and (item["joint"] != item["one"]) == (min(lengths) <= 96),
        "Changed grouped projection",
    )
    if timing:
        trials = []
        for op in verify.ORDER:
            fn = serial if op == "one" else packed
            # Same return convention in both cases. Include packing,
            # dispatch and GPU completion in the Python call time.
            fn()
            torch.cuda.synchronize()
            start = record.clock()
            for _ in range(verify.STEPS):
                fn()
            torch.cuda.synchronize()
            trials.append({"op": op, "ns": record.clock() - start})
        item.update(trials=trials, steps=verify.STEPS)
    return item


def matrix(api, name, k, n, stress):
    seed, w, x = values(k, n, stress)
    whole = F.linear(x, w)
    item = {
        "name": name,
        "shape": [k, n],
        "stress": stress,
        "seed": seed,
        "x": digest(x),
        "weight": digest(w),
        "whole": digest(whole),
        "finite": all(bool(torch.isfinite(t).all()) for t in (x, w, whole)),
    }
    changed = torch.empty(2036, device=x.device, dtype=torch.int32)
    cuts = {}
    if name == "out":
        item["packs"] = [compare(api, x, w, ns) for ns in verify.PACKS]
        item["cut"] = []
        for span, (a, b) in verify.CUTS.items():
            y = api.project(x[0], w, span)
            cuts[span] = y.unsqueeze(0)
            item["cut"].append({"span": span, "sha": digest(y[:b]), "counts": []})
    for i in range(13, 2049):
        serial = F.linear(x[:, :i], w)
        v = serial.view(torch.int16)
        torch.sum(
            v != whole[:, :i].view(torch.int16),
            dim=(0, 1, 2),
            dtype=torch.int32,
            out=changed[i - 13],
        )
        if name == "out":
            for cut in item["cut"]:
                a, b = verify.CUTS[cut["span"]]
                if a <= i <= b:
                    same = cuts[cut["span"]][:, :i].view(torch.int16)
                    cut["counts"].append(int((same != v).sum()))
                    if i == b:
                        cut["serial"] = digest(serial)
    item["changed"] = changed.tolist()
    res = verify.matrix(item, name, stress)
    print(name, stress, res["different_sizes"], res["changes"], flush=True)
    return item


@torch.inference_mode()
def run(prior):
    record.setup()
    api = get_local_kernel(HERE / "build")
    cut = import_module(api.__name__ + ".prefill_cut")
    seq = verify.lengths(prior)
    src = sorted(verify.SOURCES)
    data = record.environment([HERE / name for name in src])
    data["sources"] = {name: data["sources"][Path(name).name] for name in src}
    data.update(
        parent=prior["verified"], build={HERE.name: study.experiment.check_build(HERE)}
    )
    data["runs"] = [
        [matrix(cut, name, k, n, test) for name, (k, n) in verify.SHAPES.items()]
        for test in (False, True)
    ]
    _, w, x = values(*verify.SHAPES["out"], False)
    data["times"] = [compare(cut, x, w, seq[:n], timing=True) for n in (8, 16)]
    data["peak"] = torch.cuda.max_memory_allocated()
    data["verified"] = fingerprint(data)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--wide", type=Path, default=verify.wide.OUT)
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    target = a.folder / "result.json"
    check(not target.exists(), "Choose a fresh output directory")
    prior = read(a.wide / "w3.json")
    data = run(prior)
    print(verify.audit(data, prior, True)["times"])
    target.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
