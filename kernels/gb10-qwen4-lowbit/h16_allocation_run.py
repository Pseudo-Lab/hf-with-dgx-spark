"""Fix three 3.75 bpw policies without decoding tokens or collecting activations."""

import argparse
from pathlib import Path

import kernels
import torch

import cyclic_check as cyclic
import evidence as ev
import h16_allocation_check as check
import h16_distortion as proxy
import record
import retrieval_check
import study
from cyclic_weights import digest


def projections(api, reader, layer, i, row):
    ex = layer.mlp.experts
    for key, part in (("gate_up_proj", ex.up), ("down_proj", ex.down)):
        path = f"{api.loader.PREFIX}{i}.mlp.experts.{key}"
        raw = reader.tensor(path, part.shape, torch.bfloat16)
        row["weights"].append(digest(raw))
        weights = (
            raw.to(part.low.device),
            api.kernels.unpack(part.base),
            api.kernels.unpack(part),
        )
        j = row["index"]
        row["sample"].append([digest(w[j]) for w in weights])
        yield weights


def scores(api, reader, i, layer):
    gain = layer.mlp_hyper_connection.hc_norm.weight
    prior = api.canonical.moments.incoming(gain)
    j = cyclic.index(i)
    row = {
        "layer": i,
        "index": j,
        "prior": digest(prior[j]),
        "weights": [],
        "sample": [],
    }
    up, down = projections(api, reader, layer, i, row)
    blocks = []
    for start in range(0, 256, 8):
        sl = slice(start, start + 8)
        blocks.append(
            proxy.distortions([w[sl] for w in up], [w[sl] for w in down], prior[sl])
        )
    row["experts"] = proxy.integers(torch.cat(blocks), check.SCALE)
    return row


@torch.no_grad()
def run(a):
    record.setup()
    dest = a.out / "weights.json"
    ev.check(not dest.exists(), "Choose a new output directory")
    data = record.environment(
        [retrieval_check.source(k) for k in sorted(check.SOURCES)]
    )
    control = ev.read(a.shards / "shards.json")
    api = kernels.get_local_kernel(ev.HERE / "build")
    model, sha = study._verified_h16(api, a.root, a.control, a.private)
    ev.check(sha == control["cache"], "Different H16 cache")
    data.update(
        build={ev.HERE.name: study.experiment.check_build(ev.HERE)},
        cache=sha,
        rows=[],
        scale=check.SCALE,
        limit=check.LIMIT,
    )
    reader = api.loader._Shards(a.root)
    totals = []
    for i, layer in enumerate(model.model.language_model.layers):
        row = scores(api, reader, i, layer)
        totals.append(check.aggregate(row, i, control))
        data["rows"].append(row)
        print(i, *(round(v / (256 * check.SCALE), 6) for v in totals[-1]), flush=True)
    data["plans"] = check.plans(totals)
    data["verified"] = ev.fingerprint(data)
    check.audit(data, control, git=True)
    record.save(dest, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--shards", type=Path, default=check.shards.OUT)
    p.add_argument("--control", type=Path, default=check.shards.CONTROL)
    run(p.parse_args())
