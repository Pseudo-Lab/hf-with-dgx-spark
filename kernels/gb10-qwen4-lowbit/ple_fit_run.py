"""Time CUDA Rust scale fitting on all W2/W3 PLE rows of the pinned Qwen4."""

import argparse
from pathlib import Path

import kernels
import torch

import accuracy
import evidence as ev
import ple_fit_check as audit
import record as r
import retrieval_check
import study
import table_fit_check as tables


def source(api, reader, i, chunk=None):
    part = reader.tensor(
        f"{api.loader.NGRAM}.shard_{i}.weight", (tables.BLOCK, 128), torch.bfloat16
    )
    if chunk is not None:
        part = part[chunk * tables.CHUNK : (chunk + 1) * tables.CHUNK]
    # Complete a CPU copy before submitting a transfer to the device.
    return part.clone().cuda()


def convert(api, x, bits, signed, sequence, warm=False):
    reference = None
    measured = []
    for arm in ("ABCD" if warm else "") + sequence:
        with (
            api.rust_viterbi(arm in "CD") as paths,
            api.rust_ple_fit(arm in "BD") as fits,
        ):
            start = r.clock()
            result = api.trellis.Table(len(x), bits, x.device)
            result.fill(x, 0, signed_scales=signed)
            ns = r.clock() - start
        calls = {"fit": dict(fits), "search": dict(paths)}
        ev.check(
            calls == audit.calls(len(x), bits, signed, arm), "Unexpected PLE calls"
        )
        if reference is None:
            reference = result
            packed = {
                k: accuracy.checksum(t) for k, t in reference.state_dict().items()
            }
            ev.check(set(packed) == set(audit.KEYS), "Different packed buffers")
        else:
            for key in audit.KEYS:
                a, b = getattr(result, key), getattr(reference, key)
                ev.check(
                    a.shape == b.shape
                    and a.dtype == b.dtype
                    and torch.equal(a.view(torch.uint8), b.view(torch.uint8)),
                    f"Different PLE {key}",
                )
        measured.append(
            {"arm": arm, "ns": ns, "calls": calls, "digest": ev.fingerprint(packed)}
        )
    row = {
        "config": audit.config(bits, signed),
        "rows": len(x),
        "packed": packed,
        "runs": measured[-len(sequence) :],
    }
    audit.verify(row, len(x), bits, signed, sequence)
    if not warm:
        # Include the transition between 2**18-row chunks and the last row.
        ids = torch.linspace(
            0, len(x) - 1, audit.PROBES, device=x.device, dtype=torch.float64
        ).long()
        ids[1:3] = torch.tensor([tables.CHUNK - 1, tables.CHUNK], device=x.device)
        vals = result(ids)
        ev.check(
            torch.equal(
                vals.view(torch.int16), reference.reference(ids).view(torch.int16)
            ),
            "Different decoded lookup",
        )
        row.update(
            checked_rows=len(ids),
            decoded=accuracy.checksum(vals),
            negative=int((reference.scale.view(torch.int16) < 0).sum().item()),
        )
    return row


@torch.inference_mode()
def run(a):
    dst = a.folder / "result.json"
    temp = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not temp.exists(), "Choose a fresh destination")
    r.setup()
    prior = ev.read(a.inputs / "survivor" / "result.json")
    audit.control.compare(prior, a.inputs, True)
    hashes = ev.read(a.inputs / "host-grams" / "0.json")["grams"]
    ev.check(ev.fingerprint(hashes) == audit.TABLE, "Different checkpoint fingerprints")
    data = r.environment([retrieval_check.source(k) for k in sorted(audit.SOURCES)])
    data.update(
        previous=prior["verified"],
        table=audit.TABLE,
        order=audit.ORDER,
        warmup="ABCD",
        build={ev.HERE.name: study.experiment.check_build(ev.HERE)},
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    torch.cuda.reset_peak_memory_stats()
    reader = api.loader._Shards(a.root)
    data["samples"] = []
    for i, (shard, chunk) in enumerate(tables.SLICES):
        x = source(api, reader, shard, chunk)
        row = {
            "shard": shard,
            "chunk": chunk,
            "source": accuracy.checksum(x),
            "records": [
                convert(api, x, *factor, audit.ORDER, warm=True)
                for factor in audit.rotation(i)
            ],
        }
        data["samples"].append(row)
        print("checked slice", shard, chunk, len(x), flush=True)
        del x
    audit.check_samples(data["samples"], prior)
    reader = api.loader._Shards(a.root)
    data["full"] = []
    for i in range(128):
        x = source(api, reader, i)
        digest = accuracy.checksum(x)
        ev.check(digest == hashes[i], "Changed n-gram shard")
        row = {
            "shard": i,
            "source": digest,
            "records": [
                convert(api, x, *factor, audit.order(i)) for factor in audit.rotation(i)
            ],
        }
        data["full"].append(row)
        if i % 8 == 7 or i == 0:
            print("verified shards", i + 1, flush=True)
        del x
    data["peak"] = torch.cuda.max_memory_allocated()
    data["verified"] = ev.fingerprint(data)
    r.save(temp, data)
    result = audit.audit(data, a.inputs, True)
    temp.rename(dst)
    for k, v in result["full"].items():
        print(k, v["a_over_d"], v["d_faster"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "inputs", "folder"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
