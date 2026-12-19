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


def embeddings(api, root):
    import table_fit_check as audit

    reader = api.loader._Shards(root)
    study.equal(api.loader.ROWS, audit.ROWS, "Qwen4 table extent")
    rows = []
    for shard, index in audit.SLICES:
        name = f"{api.loader.NGRAM}.shard_{shard}.weight"
        start = index * audit.CHUNK
        src = reader.tensor(name, (audit.BLOCK, 128), torch.bfloat16)
        x = src[start : start + audit.CHUNK].clone().cuda()
        legacy = api.trellis.Table(len(x), 3, x.device)
        test = api.trellis.Table(len(x), 3, x.device)
        legacy.fill(x, 0, signed_scales=True, rust_table=False)

        def stamp(t):
            return {
                k: accuracy.checksum(getattr(t, k)) for k in ("weight", "high", "scale")
            }

        data = {
            "shard": shard,
            "offset": start,
            "rows": len(x),
            "input": accuracy.checksum(x),
            "legacy": stamp(legacy),
            "samples": [],
        }
        for mode in "B" + audit.PANEL:
            _, secs = h16_run.clock(
                lambda fast=mode == "B", t=test, v=x: t.fill(
                    v, 0, signed_scales=True, rust_table=fast
                )
            )
            for k in ("weight", "high", "scale"):
                expected = accuracy.bits(getattr(legacy, k))
                observed = accuracy.bits(getattr(test, k))
                ev.check(torch.equal(expected, observed), "Changed PLE " + k)
            data["samples"].append(secs)
        del data["samples"][0]
        data["rust"] = stamp(test)
        print("panel", shard, len(x), data["samples"], flush=True)
        rows.append(data)
    return rows


def convert(api, root, mode, slab, *, table=False):
    accelerated.release()
    torch.cuda.reset_peak_memory_stats()
    model, elapsed = h16_run.clock(
        lambda: api.load_microscale(
            root, lookup=table or mode == "B", rust_table=table and mode == "B"
        )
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
    if a.table:
        import table_fit_check as audit
    else:
        audit = check
    ref, control = check.controls(a.inputs, True)
    dst = a.out / "conversion.json"
    ev.check(not dst.exists(), "Use a fresh directory")
    data = r.environment([retrieval_check.source(p) for p in sorted(audit.SOURCES)])
    data.update(
        build={ev.HERE.name: study.experiment.check_build(ev.HERE)},
        control=control["verified"],
        order=check.ORDER,
        panel_order=check.PANEL,
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    slab = torch.empty(8 * 2**20, dtype=torch.uint8, device="cpu")
    data["panel"] = (embeddings if a.table else pack)(api, a.root)
    data["full"] = []
    for mode in check.ORDER:
        row = convert(api, a.root, mode, slab, table=a.table)
        check.payload(row, mode, control)
        data["full"].append(row)
        print("verified", mode, row["model_bytes"], flush=True)
    data["verified"] = ev.fingerprint(data)
    r.save(dst.with_suffix(".pending"), data)
    audit.validate(data, ref, control, True)
    dst.with_suffix(".pending").replace(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inputs", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--table",
        action="store_true",
        help="Compare signed PLE encoders at fixed P4 lookup",
    )
    run(p.parse_args())
