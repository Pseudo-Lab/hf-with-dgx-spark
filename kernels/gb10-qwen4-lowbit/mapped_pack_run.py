"""Keep byte verification separate from the four mapped expert startup trials."""

import argparse
import importlib
from pathlib import Path
from unittest.mock import patch

import torch

import dash_run as dash
import evidence as ev
import lossless_import_run as old
import mapped_grams_run as prior
import mapped_pack_check as check
import record as r
import retrieval_check
import search_check
import study


@torch.inference_mode()
def verify(a):
    r.setup()
    path = a.folder / "verify.json"
    scratch = path.with_suffix(".pending")
    ev.check(not path.exists() and not scratch.exists(), "Choose a fresh folder")
    refs = check.control(a)
    api, *_ = dash.modules()
    loader = importlib.import_module(api.__name__ + ".loader")
    mod = importlib.import_module(api.__name__ + ".mapped_pack")
    d = r.environment([retrieval_check.source(name) for name in sorted(check.SOURCES)])
    d.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        packed=ev.fingerprint(refs[2]),
        options=check.options(1),
        depth=mod.DEPTH,
        experts=[],
    )
    original = mod._encode
    other = loader._Shards(a.root)
    expected = check.expected(refs[2])

    def compare(x, device, fns):
        i = len(d["experts"])
        key = expected[i]["key"]
        packed = original(x, device, fns)
        # Reopen by the expected name, using the original loader and eager encoder.
        source = other.tensor(key, x.shape, torch.bfloat16).clone().to(device)
        eager = api.lossless.encode(source)
        entry = {
            "identity": {
                "key": key,
                "elements": x.numel(),
                "literals": packed.literals.numel() // 128,
                "pieces": len(x.flatten().split(mod.pack_lossless.PIECE)),
            },
            "torch": {},
            "rust": {},
        }
        for field in check.prior.old.FIELDS:
            u, w = getattr(eager, field), getattr(packed, field)
            old.same(u, w, key + " " + field)
            entry["torch"][field] = r.checksum(u)
            entry["rust"][field] = r.checksum(w)
        restored = packed.reference()
        old.same(restored, source, key + " BF16")
        entry.update(checkpoint=r.checksum(source), reconstructed=r.checksum(restored))
        ev.check(entry["identity"] == expected[i], "Wrong pieces or escapes")
        d["experts"].append(entry)
        if (i + 1) % 10 == 0:
            print("verified matrices", i + 1, flush=True)
            r.save(scratch, d)
        return packed

    with patch.object(mod, "_encode", compare):
        model = api.load_lossless(a.root, **d["options"])
    d["tables"], d["bytes"] = old.inventory(api, model)
    d["verified"] = ev.fingerprint(d)
    print("verified words", check.verify(d, refs, True), flush=True)
    r.save(scratch, d)
    scratch.rename(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("slot", choices=["verify", *map(str, range(len(check.ORDER)))])
    check.args(p)
    p.set_defaults(git=True)
    args = p.parse_args()
    if args.slot == "verify":
        verify(args)
    else:
        args.slot = int(args.slot)
        prior.run(args, spec=check)
