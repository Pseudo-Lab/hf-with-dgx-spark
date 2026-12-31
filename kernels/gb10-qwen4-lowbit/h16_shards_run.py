"""Check shard-invariant H16 conversion against both real conversion histories."""

import argparse
from pathlib import Path
from unittest.mock import patch

import kernels
import torch
from safetensors import safe_open

import cyclic_check as cyclic
import evidence as ev
import h16_shards_check as check
import record
import retrieval_check
import study
from cyclic_weights import digest


def bits(t):
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def compare(before, after):
    ev.check(
        before.shape == after.shape and before.dtype == after.dtype,
        "Incompatible comparison",
    )
    count = int((bits(before) != bits(after)).sum())
    return [digest(before), digest(after), count]


def cached(api, file, prefix, index, m, k):
    empty = api.trellis.Expert((1, m, k), 3, 128, torch.device("cuda", 0), cyclic=True)
    z = api.canonical.parity.Coded.empty(empty, "h16")
    for name, t in z.named_buffers():
        a = file.get_tensor(prefix + name)
        if name not in ("base.bias", "tag"):
            ev.check(a.shape[0] == 256, "Missing experts")
            a = a[index : index + 1]
        ev.check(a.dtype == t.dtype and a.shape == t.shape, "Unexpected cache entry")
        t.copy_(a)
    return z


def prove(obj, target):
    buffers = dict(obj.named_buffers())
    shared = dict(target.named_buffers())
    ev.check(buffers.keys() == shared.keys(), "Missing tensor")
    for k, a in buffers.items():
        b = shared[k]
        ev.check(
            a.dtype == b.dtype and a.shape == b.shape and torch.equal(bits(a), bits(b)),
            "Shard changed " + k,
        )
    gold = target.reference()
    for actual in (obj.reference(), obj.restore(), target.restore()):
        ev.check(torch.equal(bits(gold), bits(actual)), "Decoder mismatch")
    return {k: digest(a) for k, a in buffers.items()} | {"decoded": digest(gold)}


def ordinary(api, x, p):
    base = api.trellis.pack(
        x, 3, 128, p, signed_scales=True, cyclic=True, closed_search=True
    )
    return api.canonical.parity.encode(x, base, p)


def differences(a, b):
    return {k: compare(v, dict(b.named_buffers())[k]) for k, v in a.named_buffers()} | {
        "decoded": compare(a.reference(), b.reference()),
        "base": compare(a.base.reference(), b.base.reference()),
    }


def diagnose(api, x, p, ref, old):
    # Repeat the one-expert conversion, replacing just its rounded column
    # scale with that of the same expert from a whole layer. This test never
    # runs in the public converter or changes the loaded checkpoint.
    def column(data, group, iterations):
        ev.check(
            data.shape == x.shape and group == 128 and iterations == 3,
            "Unexpected column statistics",
        )
        return ref.base.column.clone()

    with patch.object(api.trellis, "_columns", column):
        replacement = ordinary(api, x, p)
    row = differences(replacement, ref)
    out = {k: q[2] for k, q in row.items()}
    delta = bits(ref.base.column).int() - bits(old.base.column).int()
    return {"column_substitution": out, "max_half_steps": int(delta.abs().amax())}


@torch.inference_mode()
def run(a):
    record.setup()
    dest = a.out / "shards.json"
    ev.check(not dest.exists(), "Choose a new output directory")
    a.out.mkdir(parents=True, exist_ok=True)
    before = ev.read(a.sample)
    full = ev.read(a.control / "parity-h16.json")
    filename = a.private / "parity-h16.safetensors"
    sha = study.file_hash(filename)
    ev.check(sha == full["cache"]["sha256"], "Changed private cache")
    data = record.environment(
        [retrieval_check.source(k) for k in sorted(check.SOURCES)]
    )
    data.update(
        build={ev.HERE.name: study.experiment.check_build(ev.HERE)},
        sample=before["verified"],
        cache=sha,
        rows=[],
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    f = api.canonical
    reader = api.loader._Shards(a.root)
    with safe_open(filename, framework="pt", device="cpu") as file:
        for i in range(40):
            j = cyclic.index(i)
            prefix = api.loader.PREFIX + str(i) + "."
            gain = (
                reader.tensor(
                    prefix + "mlp_hyper_connection.hc_norm.weight",
                    (8192,),
                    torch.bfloat16,
                )
                .clone()
                .cuda()
            )
            p = f.moments.incoming(gain)[j : j + 1]
            for key, m, k in cyclic.PARTS:
                part = "up" if key == "gate_up" else "down"
                raw = reader.tensor(
                    prefix + "mlp.experts." + key + "_proj", (256, m, k), torch.bfloat16
                )
                x = raw[j : j + 1].clone().cuda()
                del raw
                if part == "up":
                    pi, pd = api.h16_priors(x, gain)
                    stable = pi
                else:
                    stable = pd
                ref = cached(api, file, prefix + "mlp.experts." + part + ".", j, m, k)
                old = ordinary(api, x, p)
                new = api.pack_h16(x, stable)
                values = prove(new, ref)
                delta = differences(old, ref)
                out = {
                    "layer": i,
                    "expert": j,
                    "part": key,
                    "input_sha256": digest(x),
                    "prior": compare(p, stable),
                    "old_vs_cache": delta,
                    "shard": values,
                    "bytes": new.nbytes,
                }
                if any(v[2] for v in delta.values()):
                    out.update(diagnose(api, x, p, ref, old))
                    print(
                        "changed",
                        i,
                        key,
                        {k: v[2] for k, v in delta.items() if v[2]},
                        out["column_substitution"],
                        flush=True,
                    )
                data["rows"].append(out)
                if part == "up":
                    p = f.moments.hidden(x, p)
            print("layer", i, j, flush=True)
    data["verified"] = ev.fingerprint(data)
    check.audit(data, before, full, git=True)
    record.save(dest, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--sample", type=Path, default=check.SAMPLE)
    p.add_argument("--control", type=Path, default=check.CONTROL)
    run(p.parse_args())
