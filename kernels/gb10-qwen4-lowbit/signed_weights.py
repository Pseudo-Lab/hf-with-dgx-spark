"""Read two portable caches, then score their BF16 weights against the original."""

import argparse
import importlib
from pathlib import Path

import kernels
import torch

import evidence as ev
import plans
import record as r
import retrieval_check
import signed_weights_check as check
import study


def fixed(api, a, b, *, cyclic=False, closed=False):
    # Compare every other checkpoint tensor directly, including the W4
    # projections, column factors, codebooks and any unchanged buffers.
    check.metric(cyclic, closed)
    names = set()
    for prefix, mod in a.named_modules():
        if isinstance(mod, api.trellis.Expert):
            other = b.get_submodule(prefix)
            ev.check(
                isinstance(other, api.trellis.Expert)
                and mod.cyclic is closed
                and other.cyclic is cyclic,
                "Wrong trellis path mode",
            )
            keys = ("low", "high") if closed else ("low", "high", "scale")
        elif not cyclic and isinstance(mod, api.trellis.Table):
            keys = ("weight", "high", "scale")
        else:
            continue
        names.update(f"{prefix}.{key}" for key in keys)
    old, new = a.state_dict(), b.state_dict()
    ev.check(
        old.keys() == new.keys() and names <= old.keys(), "Different cache tensors"
    )
    size = 0
    for k, v in old.items():
        w = new[k]
        ev.check(
            w.dtype == v.dtype and w.size() == v.size(), "Different shape or dtype"
        )
        if k not in names:
            ev.check(
                torch.equal(
                    v.reshape(-1).view(torch.uint8), w.reshape(-1).view(torch.uint8)
                ),
                f"Changed fixed tensor {k}",
            )
            size += v.nbytes
    return size


def score(
    parts, number, kind, bits, g, old_scale, new_scale, *, cyclic=False, closed=False
):
    ev.check(
        old_scale.dtype == new_scale.dtype == torch.float16
        and (cyclic or bool((old_scale >= 0).all()))
        and bool(torch.isfinite(old_scale).all())
        and bool(torch.isfinite(new_scale).all()),
        "Invalid signed-scale inputs",
    )
    if closed:
        ev.check(
            g == 128
            and torch.equal(old_scale.view(torch.int16), new_scale.view(torch.int16)),
            "Changed stored FP16 scale",
        )
    tally = torch.zeros(6, dtype=torch.float64, device=old_scale.device)
    n = 0
    for x, a, b, prior in parts:

        def cost(y, prior=prior):
            return (y * prior).view(-1, 128).square().sum(-1)

        t = x.float()
        ca = cost(t - a.float())
        cb = cost(t - b.float())
        n += t.numel()
        tally += torch.stack(
            [
                cost(t).sum(dtype=torch.float64),
                ca.sum(dtype=torch.float64),
                cb.sum(dtype=torch.float64),
                (cb < ca).sum(),
                (cb == ca).sum(),
                (cb > ca).sum(),
            ]
        )
    energy, old, new, win, tie, worse = tally.tolist()
    ev.check(old_scale.numel() == new_scale.numel() == n // g, "Skipped scale rows")
    return {
        "index": number,
        "part": kind,
        "bits": bits,
        "values": n,
        "group": g,
        "energy": energy,
        "original": old,
        check.metric(cyclic, closed): new,
        "improved": int(win),
        "tied": int(tie),
        "worse": int(worse),
        "negative": int((new_scale < 0).sum()),
    }


def rows(api, models, root, options, *, cyclic=False, closed=False):
    reader = api.loader._Shards(root)
    moment = importlib.import_module(api.__name__ + ".moments")
    layers = [model.model.language_model.layers for model in models]

    def read(name, shape):
        return reader.tensor(name, shape, torch.bfloat16).clone().cuda()

    def batches(raw, a, b, prior):
        for i in range(0, len(raw), 8):
            yield (
                raw[i : i + 8],
                a.reference(i, i + 8),
                b.reference(i, i + 8),
                prior[i : i + 8, None],
            )

    for i, widths in enumerate(options["bits"]):
        prefix = f"{api.loader.PREFIX}{i}."
        prior = moment.incoming(
            read(prefix + "mlp_hyper_connection.hc_norm.weight", (8192,))
        )
        for key, kind, bits in zip(
            ("up", "down"), ("gate_up", "down"), widths, strict=True
        ):
            a, b = (getattr(l[i].mlp.experts, key) for l in layers)
            ev.check(a.bits == b.bits == bits, "Different expert widths")
            if bits == 4 and (key == "down" or widths[1] == 4):
                continue
            raw = read(prefix + "mlp.experts." + kind + "_proj", a.shape)
            if bits < 4:
                yield score(
                    batches(raw, a, b, prior),
                    i,
                    kind,
                    bits,
                    options["group"],
                    a.scale,
                    b.scale,
                    cyclic=cyclic,
                    closed=closed,
                )
            if key == "up" and widths[1] < 4:
                prior = moment.hidden(raw, prior)
            del raw
        if (i + 1) % 10 == 0:
            print("layers", i + 1, flush=True)
    if cyclic:
        return
    a, b = (l[1].ple.ple_embedding.ngram_embedding for l in layers)
    ev.check(a.bits == b.bits == options["ple_bits"], "Different PLE widths")
    count = api.loader.ROWS // 128

    def table(raw, offset):
        for i, x in enumerate(raw.split(2**17)):
            start = offset + i * (2**17)
            ids = torch.arange(start, start + len(x), device=x.device)
            yield x, a.reference(ids), b.reference(ids), 1.0

    for i in range(128):
        raw = read(f"{api.loader.NGRAM}.shard_{i}.weight", (count, 128))
        sl = slice(i * count, (i + 1) * count)
        yield score(
            table(raw, sl.start), i, "ple", a.bits, 128, a.scale[sl], b.scale[sl]
        )
        del raw
        if (i + 1) % 32 == 0:
            print("shards", i + 1, flush=True)


def run(args):
    r.setup()
    mode = check.modes(args.candidate)
    prior = check.CONTROLS[args.candidate]
    path = args.folder / (args.candidate + ".json")
    ev.check(not path.exists(), "Choose a new result path")
    data = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    data.update(
        prior=prior,
        candidate=args.candidate,
        cache={},
        rows=[],
        build={ev.HERE.name: study.experiment.check_build(ev.HERE)},
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    options, _ = plans.layout(prior, args.records)
    models = []
    for key in (prior, args.candidate):
        cache = args.private / (key + ".safetensors")
        record = ev.read(args.records / (key + ".json"))
        data["cache"][key] = {
            "bytes": cache.stat().st_size,
            "sha256": check.checksum(cache),
            "record": record["verified"],
        }
        models.append(api.load_cache(args.root, cache))
        print("loaded", key, flush=True)
    with torch.inference_mode():
        data["fixed_bytes"] = fixed(api, *models, **mode)
        for row, spec in zip(
            rows(api, models, args.root, options, **mode),
            check.specs(options, cyclic=mode["cyclic"]),
            strict=True,
        ):
            check.validate_row(row, spec, **mode)
            data["rows"].append(row)
    data["verified"] = ev.fingerprint(data)
    print(check.report(data, args.records, True, audits=args.folder))
    r.save(path, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("candidate", choices=check.CONTROLS)
    p.add_argument("private", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    run(p.parse_args())
