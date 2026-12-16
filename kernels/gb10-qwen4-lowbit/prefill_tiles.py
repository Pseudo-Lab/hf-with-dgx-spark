"""Compare two GB10 expert layouts and two prefill implementations on the same data."""

import argparse
import importlib
from pathlib import Path

import kernels
import torch

import accuracy
import evidence as ev
import expert_tiles as harness
import expert_tiles_check as base
import lane_bench
import prefill_tiles_check as check
import record as r
import retrieval_check
import study


def group(api, binding, previous, previous_binding, reader, name):
    m, k = base.SHAPES[name]
    raw = [
        reader.tensor(
            f"model.language_model.layers.{idx}.mlp.experts.{name}",
            (256, m, k),
            torch.bfloat16,
        ).cuda()
        for idx in base.LAYERS
    ]
    print("Loaded", name, flush=True)
    tables = []
    for mod, owner, paired in (
        (api, binding, False),
        (api, binding, True),
        (previous, previous_binding, True),
    ):
        tables.append([mod.exponent.Exponents(w, owner, paired=paired) for w in raw])
    for old, tuned in zip(tables[2], tables[1], strict=True):
        for a, b in zip(old.buffers(), tuned.buffers(), strict=True):
            ev.check(torch.equal(a, b), "Changed packed weights")
    layouts = {}
    for label, weights in zip(base.TRIPLE, tables, strict=True):
        spec = {
            "bytes": sum(w.nbytes for w in weights),
            "side": sum(w.literals.nbytes for w in weights),
            "restored": lane_bench.digest(w.restore() for w in weights),
        }
        if label != "prior":
            spec["pairs"] = [w.overflow_pairs for w in weights]
        layouts[label] = spec
    cases = [
        harness.measure(api, binding, spec, raw, tables, 741 + i, paired=True)
        for i, spec in check.plan()
    ]
    return {
        "name": name,
        "source": [accuracy.checksum(w) for w in raw],
        "layouts": layouts,
        "cases": cases,
    }


@torch.inference_mode()
def run(a):
    r.setup()
    target = a.folder / "times.json"
    ev.check(not target.exists(), "Choose a new timings directory")
    api, previous = [
        kernels.get_local_kernel(p / "build") for p in (ev.HERE, a.previous)
    ]
    ev.check(api is not previous, "Expected two distinct HF packages")
    device = torch.device("cuda", torch.cuda.current_device())

    # get_local_kernel loads only modules imported by the entry point.
    def qualify(package):
        module = importlib.import_module(package.__name__ + ".exponent")
        return module.qualify(device, paired=True)

    binding, old = qualify(api), qualify(previous)
    doc = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    doc.update(
        build={ev.HERE.name: study.experiment.check_build(ev.HERE)},
        previous=study.experiment.check_build(a.previous),
        layers=list(base.LAYERS),
        rounds=base.ROUNDS,
        replays=base.PAIRED_REPLAYS,
        warmups=base.WARMUPS,
    )
    check.builds(doc)
    reader = api.loader._Shards(a.root)
    doc["groups"] = [
        group(api, binding, previous, old, reader, name) for name in base.SHAPES
    ]
    doc["verified"] = ev.fingerprint(doc)
    r.save(target, doc)
    print(check.report(doc, ev.read(a.records / "reference.json"), a.initial, True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "previous", type=Path, help="Built lowbit directory at " + check.PREVIOUS
    )
    p.add_argument("folder", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--initial", type=Path, default=check.INITIAL)
    run(p.parse_args())
