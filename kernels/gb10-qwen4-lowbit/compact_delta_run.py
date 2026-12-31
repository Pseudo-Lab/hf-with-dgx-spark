"""Compare raw and compact BF16 checkpoints on the same Qwen4 edits."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import compact_delta_check as check
import dash_run as dash
import evidence as ev
import expert_rows_run as core
import record as r
import retrieval_check
import search_check
import study


def inventory(att):
    mod = att.delta_prefix

    def info(blob):
        if isinstance(blob, mod.checkpoint.Packed):
            return {
                "exceptions": len(blob.side),
                "base": blob.base,
                "bytes": blob.nbytes,
            }
        return {"bytes": blob.nbytes}

    return [
        {
            "layer": layer,
            "qkv": info(entry.inputs[0]),
            "output": info(entry.out),
            "bytes": entry.nbytes,
        }
        for layer, entry in mod._active.get().entries.items()
    ]


def measure(runner, att, key, stream, profile, ctrl, save):
    n, start = map(int, key.split("-"))
    items = core.prompts(stream, n, start)
    inputs = check.prior.fmt_ids(items)
    ev.check(
        ev.fingerprint(inputs) == check.prior.INPUTS[key], "Unexpected prompt edits"
    )
    x = {
        k: torch.tensor([v], device="cuda", dtype=torch.int64)
        for k, v in items.items()
        if k in check.CASES
    }
    print("warm", key, flush=True)
    limit = check.BUDGET[profile]
    # Exercise both the full and short shapes, including the checkpoint
    # comparison and suffix. Release all three banks before measurement.
    with att.rust_scan():
        runner._front(x["shorter"])
        for compact in (False, True):
            with (
                runner.reuse_expert_rows(),
                att.reuse_qsa(),
                att.reuse_delta(max_bytes=limit, compact=compact),
            ):
                runner._front(x["anchor"])
                runner._front(x["tail1"])
    result = {"inputs": inputs, "passes": []}
    expected = ctrl["families"][key]
    proofs = {r["case"]: r["proof"] for r in expected["passes"][0]["records"]}
    for i, arm in enumerate(check.ORDER):
        records = []
        with ExitStack() as stack:
            scans = stack.enter_context(att.rust_scan())
            experts = stack.enter_context(runner.reuse_expert_rows())
            qsa = stack.enter_context(att.reuse_qsa())
            delta = stack.enter_context(
                att.reuse_delta(max_bytes=limit, compact=arm == "B")
            )
            saved = None
            for name in check.cases(i):
                before = len(qsa), len(delta), scans["delta_scan"]
                row = core.generate(runner, x[name], experts, name)
                row.update(
                    scans=scans["delta_scan"] - before[2],
                    qsa=[v._asdict() for v in qsa[before[0] :]],
                    delta=[v._asdict() for v in delta[before[1] :]],
                )
                ev.check(
                    row["proof"] == proofs[name],
                    f"Different outputs {key} {arm} {name}",
                )
                records.append(row)
                print(
                    key,
                    i,
                    arm,
                    name,
                    round(row["total_ns"] / 1e6, 2),
                    [v["rows"] for v in row["qsa"]],
                    [v["action"] for v in row["delta"]],
                    row["scans"],
                    flush=True,
                )
                actual = inventory(att)
                if saved is None:
                    saved = actual
                    print(
                        "retained",
                        len(saved),
                        sum(item["bytes"] for item in saved),
                        flush=True,
                    )
                ev.check(saved == actual, "Different checkpoint selection")
                check.counters(row, arm, n, profile, name, saved)
        ev.check(runner._expert_rows is None, "Leaked expert cache")
        result["passes"].append({"arm": arm, "records": records, "inventory": saved})
        save(result)
    stats = check.family(result, expected, key, profile)
    print("edits", key, stats["wall_ms"], flush=True)


@torch.inference_mode()
def run(a):
    r.setup()
    dest = a.folder / (a.profile + ".json")
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Choose a fresh output")
    refs, ctrl = check.references(a, a.profile)
    d = r.environment([retrieval_check.source(name) for name in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        mapped_grams=a.profile == "lossless-plus",
        experts=ev.fingerprint(ctrl),
        budget=check.BUDGET[a.profile],
        model_cache=refs[3],
        steps=check.prior.STEPS,
        settings=check.prior.settings(a.profile),
        corpus=accuracy.WIKI_SHA,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        families={},
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    stream = accuracy.corpus(tok)
    api, _, att, rms = dash.modules()
    if a.profile == "lossless-plus":
        # Leave room for all three prefix banks on the unified-memory GB10.
        model = api.load_lossless(
            a.root, dense="extended", rust_pack=True, mapped_grams=True
        )
        ev.check(
            type(
                model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
            ).__module__
            == api.__name__ + ".mapped_grams",
            "Use mapped n-grams for both BF16 arms",
        )
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        path = a.private / (a.profile + ".safetensors")
        study.equal(study.file_hash(path), refs[3], "Packed checkpoint")
        model = api.load_cache(a.root, path)
        api.prepare_(model)
    with api.decoder(model, att, rms=rms, **d["settings"]) as runner:
        for key in check.FAMILIES:

            def save(data, case=key):
                d["families"][case] = data
                r.save(pending, d)

            measure(runner, att, key, stream, a.profile, ctrl, save)
            torch.cuda.empty_cache()
    d["verified"] = ev.fingerprint(d)
    check.audit(d, refs, ctrl, a.profile, True)
    r.save(pending, d)
    pending.rename(dest)
    print("verified", a.profile, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.args(p)
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.prior.PROFILES)
    p.set_defaults(git=True)
    run(p.parse_args())
