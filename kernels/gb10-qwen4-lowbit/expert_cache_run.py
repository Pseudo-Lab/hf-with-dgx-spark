"""Direct Qwen4 BF16 conversion and a fresh one-file load with identical draft settings."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

import accuracy
import dash_run
import draft_public_run as public
import evidence as ev
import expert_cache_check as check
import expert_model_run as model
import micro_run
import record as r
import retrieval_check
import search_check
import study


def compare(prefix, mask, a, b, target):
    """Byte-compare every selected W3/P4 tensor, in bounded host slabs."""
    layout = check.model.widths.choices(mask)
    found = set()
    results = []
    for i, bits in enumerate(layout):
        name = f"{prefix}{i // 2}.mlp.experts.{('up', 'down')[i % 2]}."
        indices = [[j for j, width in enumerate(bits) if width == k] for k in (3, 4)]
        sha = hashlib.sha256()
        count = total = 0
        for src, ids, bank, fields in zip(
            (a, b),
            indices,
            ("three.", "four."),
            (("bias", "column", "high", "low", "scale"), ("low",)),
            strict=True,
        ):
            if not ids:
                continue
            for label in fields:
                original = src.get_tensor(name + label)
                key = name + ("" if len(ids) == 256 else bank) + label
                x = target.get_tensor(key)
                found.add(key)
                order = ids if label != "bias" else list(range(len(original)))
                ev.check(
                    x.shape == (len(order), *original.shape[1:])
                    and x.dtype == original.dtype,
                    "Wrong portable tensor geometry",
                )
                for j in range(0, len(order), 8):
                    rows = torch.tensor(
                        order[j : j + 8], dtype=torch.int64, device="cpu"
                    )
                    ref = accuracy.bits(original.index_select(0, rows))
                    got = accuracy.bits(x[j : j + 8])
                    ev.check(
                        torch.equal(ref, got),
                        f"Different compact source bytes at {key} row {j}",
                    )
                    sha.update(got.numpy())
                    total += got.numel()
                count += 1
        results.append(
            {
                "projection": i,
                "p4": len(indices[1]),
                "sha256": sha.hexdigest(),
                "bytes": total,
                "checked": total,
                "fields": count,
            }
        )
    keys = target.keys()
    ev.check(
        found == {k for k in keys if ".mlp.experts." in k},
        "Unexpected expert keys",
    )
    return results


def inspect(a, api, path, layout, refs, d):
    sources = model.source(a)
    api.expert_mix.verify(sources, refs["hashes"])
    d["non_expert"] = micro_run.non_experts(path)
    ev.check(
        d["non_expert"] == refs["weights"]["non_expert"], "Changed non-expert weights"
    )
    with (
        safe_open(sources[0], framework="pt", device="cpu") as w3,
        safe_open(sources[1], framework="pt", device="cpu") as p4,
        safe_open(path, framework="pt", device="cpu") as data,
    ):
        study.equal(
            list(api.expert_store.layout(data.metadata())),
            layout["mask"],
            "Portable mask",
        )
        rows = compare(api.loader.PREFIX, layout["mask"], w3, p4, data)
    check.matrices(rows, layout["stats"])
    d["source_bytes"] = rows
    print("All portable operands checked", sum(x["bytes"] for x in rows), flush=True)


@torch.inference_mode()
def run(a):
    r.setup()
    refs = check.model.references(a.inputs, True)
    c = check.target(refs, a.inputs / "expert-widths", a.profile, True)
    stock = check.stock(a.inputs)
    layout = refs["plans"]["plans"][a.profile]
    folder = a.folder / a.profile
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / (a.mode + ".json")
    pending = dest.with_suffix(".pending")
    path = a.private / "expert-cache" / (a.profile + ".safetensors")
    ev.check(not dest.exists() and not pending.exists(), "Use a new result path")
    packages = dash_run.modules()
    api = packages[0]
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    inputs = public.render(tok, a.source, stock)
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        mode=a.mode,
        baseline=check.public.STOCK,
        proposal_config=check.CONFIG,
        native=c["verified"],
        capacity=2048,
        depth=7,
        bits=check.public.common.expert_check.PACK,
        mask=layout["stats"]["mask_sha256"],
        sources_w3_p4=refs["hashes"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    direct = a.mode == "direct"
    if direct:
        ev.check(not path.exists(), "Choose a new private file")
    else:
        prior = ev.read(folder / "direct.json")
        check.verify(prior, refs, a.profile, "direct", c, stock, True)
        study.equal(study.file_hash(path), prior["cache"], "Portable checkpoint")
    torch.cuda.reset_peak_memory_stats()
    start = r.clock()
    m = (
        api.load_expert_widths(a.root, layout["mask"])
        if direct
        else api.load_cache(a.root, path)
    )
    d["load_ns"] = r.clock() - start
    print("loaded", a.mode, d["load_ns"] / 1e9, flush=True)
    d["portable_bytes"] = sum(t.nbytes for t in m.state_dict().values())
    torch.cuda.empty_cache()
    d["save_ns"] = 0
    if direct:
        start = r.clock()
        api.save_cache(m, path)
        d["save_ns"] = r.clock() - start
    d["file_bytes"] = path.stat().st_size
    d["cache"] = study.file_hash(path)
    print("cache", a.mode, d["file_bytes"], d["cache"], flush=True)
    if direct:
        inspect(a, api, path, layout, refs, d)
    else:
        # The full, raw checkpoint digest protects the byte comparison above.
        for k in ("source_bytes", "non_expert"):
            d[k] = prior[k]
    api.prepare_(m)
    d["prepared_bytes"] = sum(t.nbytes for t in m.state_dict().values())
    d["restored"] = model.decoded(api, m)
    study.equal(d["restored"], c["restored"], "Restored BF16 operands")
    d["build_peak"] = torch.cuda.max_memory_allocated()
    # Reuse the accelerator options that were measured on Channel4. Pass
    # the actual model, native reference and profile of this experiment.
    settings = SimpleNamespace(root=a.root, profile=check.CONFIG)
    d["run"] = public.trial(settings, "B", True, packages, m, c, inputs, stock, d, tok)
    d["after"] = model.decoded(api, m)
    d["checked_cache"] = study.file_hash(path)
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    check.verify(d, refs, a.profile, a.mode, c, stock, True)
    if not direct:
        check.pair(prior, d)
    pending.rename(dest)
    print("verified", a.profile, a.mode, d["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "inputs", "source", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("profile", choices=check.model.PROFILES)
    p.add_argument("mode", choices=check.ARMS)
    run(p.parse_args())
