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


def measure(api, x, prior, bits, *, extra=None, timed=False):
    ops = importlib.import_module(api.__name__ + ".kernels")
    raw = x.float()

    def costs(y):
        return (y * prior[:, None]).view(-1, 128).square().sum(-1)

    energy = costs(raw)
    errors, sse, sizes, hashes = [], [], [], []
    unchanged = []
    names = ("open", "cyclic") if extra is None else ("open", "cyclic", "refined")
    timings = None
    for method in names:
        w = api.trellis.pack(
            x,
            bits,
            128,
            prior,
            signed_scales=True,
            cyclic=method != "open",
            closed_search=method == "refined",
        )
        if extra is not None and method != "open":
            unchanged.append([digest(t) for t in (w.scale, w.column, w.bias)])
        if timed and method == "cyclic":
            import ring_bench

            timings = ring_bench.benchmark(api, x, prior, w, extra)
        if timed and method == "refined" and "pairs" in extra.METHODS:
            import ring_bench

            timings.update(ring_bench.compare_pack(api, x, prior, w, extra))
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
    ev.check(len(set(sizes)) == 1, "Unequal packed storage")
    a, b = errors[-2:]
    ev.check(
        extra is None or (unchanged[0] == unchanged[1] and not bool((b > a).any())),
        "Changed scales, columns or codebook, or worse panel",
    )
    row = {
        "bits": bits,
        "values": raw.numel(),
        "bytes": sizes[0],
        "input_sha256": digest(x),
        "decoded_sha256": hashes[-2:],
        "equal_elements": raw.numel() * 4,
        "weighted_energy": float(energy.sum(dtype=torch.float64)),
        "energy": float(raw.square().sum(dtype=torch.float64)),
        "weighted_sse": [float(e.sum(dtype=torch.float64)) for e in errors[-2:]],
        "sse": sse[-2:],
        "better": int((b < a).sum()),
        "same": int((b == a).sum()),
        "worse": int((b > a).sum()),
    }

    if extra is not None:
        base = errors[0]
        row.update(
            open_sha256=hashes[0],
            stable_sha256=unchanged,
            open_weighted_sse=float(base.sum(dtype=torch.float64)),
            open_sse=sse[0],
            cyclic_worse=int((a > base).sum()),
            still_worse=int((b > base).sum()),
            timing=timings,
        )
    return row


@torch.inference_mode()
def run(root, dest, records, *, closed_search=False, paired_search=False):
    if paired_search:
        import ring_pairs_check as audit

        closed_search = True
    elif closed_search:
        import ring_check as audit
    else:
        audit = check
    r.setup()
    ev.check(not dest.exists(), "Choose an empty directory")
    data = r.environment([retrieval_check.source(n) for n in sorted(audit.SOURCES)])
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
                row = measure(
                    api,
                    x,
                    prior,
                    bits,
                    extra=audit if closed_search else None,
                    timed=closed_search and layer in audit.LAYERS,
                )
                data["rows"].append(dict(row, layer=layer, expert=expert, part=name))
            if name == "gate_up":
                prior = moment.hidden(x, prior)
        print("layer", layer, "expert", expert, flush=True)
    data["verified"] = ev.fingerprint(data)
    print(audit.report(data, records, True))
    r.save(dest, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--paired-search",
        action="store_true",
        help="Compare both CUDA Rust encoders with Triton and time full expert conversion",
    )
    modes.add_argument(
        "--closed-search",
        action="store_true",
        help="Also exhaust the 16 circular starting states at the stored scales",
    )
    args = p.parse_args()
    run(
        args.root,
        args.folder / "sample.json",
        args.records,
        closed_search=args.closed_search,
        paired_search=args.paired_search,
    )
