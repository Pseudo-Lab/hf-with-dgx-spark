"""Time Qwen4 P4 conversion and compare all payload bytes with the frozen run."""

import argparse
import hashlib
from pathlib import Path

import kernels
import torch

import accelerated
import accuracy
import evidence as ev
import h16_run
import lut_check as check
import record as r
import retrieval_check
import study
import wiki_trace


def non_experts(model, buffer):
    # Match micro_run.non_experts without staging a second copy of the model.
    h = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        if ".mlp.experts." in key:
            continue
        h.update(repr((key, tuple(tensor.shape), str(tensor.dtype))).encode())
        for block in accuracy.bits(tensor).split(buffer.numel()):
            slab = buffer[: block.numel()]
            slab.copy_(block)
            h.update(slab.numpy())
    return h.hexdigest()


def pack(api, root):
    reader = api.loader._Shards(root)
    rows = []
    for i in check.LAYERS:
        for j, name in enumerate(("gate_up_proj", "down_proj")):
            shape = check.micro.SHAPES[2 * i + j]
            w = reader.tensor(
                f"{api.loader.PREFIX}{i}.mlp.experts.{name}", shape, torch.bfloat16
            )
            z = w[: check.EXPERTS].contiguous().cuda()
            first = api.microscale.pack(z, lookup=False)
            study.equal(
                torch.equal(first.low, api.microscale.pack(z).low),
                True,
                "Warm-up codes",
            )
            samples = []
            for mode in check.PANEL:
                # Include range checking, temporary table construction and allocation.
                value, secs = h16_run.clock(
                    lambda fast=mode == "B", src=z: api.microscale.pack(
                        src, lookup=fast
                    )
                )
                ev.check(torch.equal(value.low, first.low), "Sampled codes changed")
                samples.append(secs)
                del value
            print("panel", i, name, samples, flush=True)
            rows.append(
                {
                    "index": 2 * i + j,
                    "samples": samples,
                    "packed": accuracy.checksum(first.low),
                }
            )
            del z, first
    return rows


def convert(api, root, mode, slab):
    accelerated.release()
    torch.cuda.reset_peak_memory_stats()
    model, elapsed = h16_run.clock(
        lambda: api.load_microscale(root, lookup=mode == "B")
    )
    print("converted", mode, elapsed, flush=True)
    item = {
        "mode": mode,
        "seconds": elapsed,
        "peak": torch.cuda.max_memory_allocated(),
        "model_bytes": sum(t.nbytes for t in model.state_dict().values()),
        "packed": [wiki_trace.digest(w.low, slab) for w in h16_run.matrices(model)],
        "non_expert": non_experts(model, slab),
    }
    return item


@torch.inference_mode()
def run(a):
    r.setup()
    ref, control = check.controls(a.inputs, True)
    dst = a.out / "conversion.json"
    ev.check(not dst.exists(), "Use a fresh directory")
    data = r.environment([retrieval_check.source(p) for p in sorted(check.SOURCES)])
    data.update(
        build={ev.HERE.name: study.experiment.check_build(ev.HERE)},
        control=control["verified"],
        order=check.ORDER,
        panel_order=check.PANEL,
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    slab = torch.empty(8 * 2**20, dtype=torch.uint8, device="cpu")
    data["panel"] = pack(api, a.root)
    data["full"] = []
    for mode in check.ORDER:
        row = convert(api, a.root, mode, slab)
        check.payload(row, mode, control)
        data["full"].append(row)
        print("verified", mode, row["model_bytes"], flush=True)
    data["verified"] = ev.fingerprint(data)
    r.save(dst.with_suffix(".pending"), data)
    check.validate(data, ref, control, True)
    dst.with_suffix(".pending").replace(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inputs", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
