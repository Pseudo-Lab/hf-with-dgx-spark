"""Compare signed open and circular expert paths on fixed Qwen4 weight slices."""

import argparse
import hashlib
import importlib
from pathlib import Path

import kernels
import torch

import cyclic_check as check
import evidence as ev
import record as r
import retrieval_check
import study


def digest(x):
    return hashlib.sha256(x.contiguous().cpu().view(torch.uint8).numpy()).hexdigest()


def measure(api, x, prior, bits):
    ops = importlib.import_module(api.__name__ + ".kernels")
    raw = x.float()

    def costs(y):
        return (y * prior[:, None]).view(-1, 128).square().sum(-1)

    energy = costs(raw)
    errors, sse, sizes, hashes = [], [], [], []
    for closed in (False, True):
        w = api.trellis.pack(x, bits, 128, prior, signed_scales=True, cyclic=closed)
        expected = w.reference()
        sizes.append(w.nbytes)
        hashes.append(digest(expected))
        for fragment in (False, True):
            if fragment:
                ops.fragments.transform(w)
            actual = ops.unpack(w)
            ev.check(
                w.nbytes == sizes[-1]
                and torch.equal(expected.view(torch.int16), actual.view(torch.int16)),
                "Reconstruction mismatch",
            )
        diff = raw - expected.float()
        errors.append(costs(diff))
        sse.append(float(diff.square().sum(dtype=torch.float64)))
    a, b = errors
    ev.check(sizes[0] == sizes[1], "Unequal packed storage")
    return {
        "bits": bits,
        "values": raw.numel(),
        "bytes": sizes[0],
        "input_sha256": digest(x),
        "decoded_sha256": hashes,
        "equal_elements": raw.numel() * 4,
        "weighted_energy": float(energy.sum(dtype=torch.float64)),
        "energy": float(raw.square().sum(dtype=torch.float64)),
        "weighted_sse": [float(e.sum(dtype=torch.float64)) for e in errors],
        "sse": sse,
        "better": int((b < a).sum()),
        "same": int((b == a).sum()),
        "worse": int((b > a).sum()),
    }


@torch.inference_mode()
def run(root, dest, records):
    r.setup()
    ev.check(not dest.exists(), "Choose an empty directory")
    data = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    data.update(build={ev.HERE.name: study.experiment.check_build(ev.HERE)}, rows=[])
    api = kernels.get_local_kernel(ev.HERE / "build")
    moment = importlib.import_module(api.__name__ + ".moments")
    reader = api.loader._Shards(root)

    def read(key, *shape):
        return reader.tensor(key, shape, torch.bfloat16)

    for layer in range(40):
        expert = check.index(layer)
        prefix = api.loader.PREFIX + str(layer) + "."
        gain = read(prefix + "mlp_hyper_connection.hc_norm.weight", 8192)
        prior = moment.incoming(gain.cuda())[expert : expert + 1]
        for name, m, k in check.PARTS:
            matrix = read(prefix + "mlp.experts." + name + "_proj", 256, m, k)
            x = matrix[expert : expert + 1].clone().cuda()
            del matrix
            for bits in (2, 3):
                row = measure(api, x, prior, bits)
                data["rows"].append(dict(row, layer=layer, expert=expert, part=name))
            if name == "gate_up":
                prior = moment.hidden(x, prior)
        print("layer", layer, "expert", expert, flush=True)
    data["verified"] = ev.fingerprint(data)
    print(check.report(data, records, True))
    r.save(dest, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    args = p.parse_args()
    run(args.root, args.folder / "sample.json", args.records)
