"""Crossover for cyclic W2/W3 experts with the same packed file and MTP policy."""

import argparse
import importlib
from contextlib import ExitStack
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import evidence as ev
import h16_run as mma
import record as r
import retrieval_check
import study
import w3_check as check


@torch.inference_mode()
def trial(i, key, api, rust, att, rms, root, path, tok, control, natural):
    mixed = control["profile"] == check.core.FIT3
    use_rust, drafting = check.methods(key)
    row = {"index": i, "method": key}
    model, row["load_s"] = mma.clock(lambda: api.load_cache(root, path))
    study.equal(
        mma.inspect(model, ring=True, control=control),
        check.core.layout(control, False),
        "Cyclic expert cache",
    )
    _, row["prepare_s"] = mma.clock(
        lambda: api.prepare_(
            model, rust_w3=use_rust and not mixed, rust_cyclic=use_rust and mixed
        )
    )
    row["storage"] = mma.inspect(model, ring=True, control=control)
    experts = mma.matrices(model)
    row["rust_matrices"] = sum(getattr(w, f"rust_w{w.bits}", False) for w in experts)
    if i < 2:
        restore = (
            importlib.import_module(api.__name__ + ".w3").audit_weights
            if use_rust
            else api.kernels.unpack
        )
        row["weights"] = [accuracy.checksum(restore(w)) for w in experts]
        print("emitted 80 matrices", flush=True)
    accelerated.release()
    draft = None
    if drafting:
        draft, row["draft_s"] = mma.clock(
            lambda: api.load_mtp(
                root,
                depth=7,
                adaptive=True,
                binary=rust,
                projection_bits=tuple(check.expert_check.PACK),
            )
        )
    row["draft_bytes"] = draft.nbytes if draft else 0
    row["packed_layers"] = (
        sum(isinstance(m, rust.DraftVector) for m in draft.network.modules())
        if draft
        else 0
    )
    start = r.clock()
    with ExitStack() as stack:
        with api.front.observe(graph_only=True) as hits:
            runner = stack.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    accelerated=True,
                    draft=draft,
                    screen_head=False,
                )
            )
        row["capture_s"] = (r.clock() - start) / 1e9
        row["calls"] = [
            k
            for k in hits
            if k
            in (
                "tc_up",
                "tc_down",
                "tc2_up",
                "tc2_down",
                "w2_up",
                "w2_down",
                "w3_up",
                "w3_down",
                "ph_up",
                "ph_down",
                "pw_up",
                "pw_down",
            )
        ]
        check.setup(row, control)
        mma.observe(
            row,
            runner,
            tok,
            control,
            natural,
            draft,
            i in (0, check.core.ORDER.index("C")),
        )
    return row


def run(a):
    out = a.out / "crossover.json"
    part = a.out / "partial.json"
    ev.check(not out.exists() and not part.exists(), "Use a clean output directory")
    r.setup()
    control, natural, first = check.prior(a.prior, a.pair, a.records, True, fit3=a.fit3)
    path = a.private / (control["profile"] + ".safetensors")
    study.equal(
        study.file_hash(path), control["cache"]["sha256"], "Cyclic expert cache"
    )
    data = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    data.update(
        build={p.name: study.experiment.check_build(p) for p in check.core.BUILDS},
        cache=control["cache"]["sha256"],
        control=first["verified"],
        runs=[],
    )
    modules = [kernels.get_local_kernel(p / "build") for p in check.core.BUILDS]
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    for i, key in enumerate(check.core.ORDER):
        print("trial", i, key, flush=True)
        data["runs"].append(
            trial(i, key, *modules, a.root, path, tok, control, natural)
        )
        r.save(part, data)
        check.partial(data["runs"], control, natural, first)
        accelerated.release()
    data["verified"] = ev.fingerprint(data)
    check.verify(data, control, natural, first, True)
    r.save(part, data)
    part.rename(out)
    print("verified", data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "prior", "pair", "records", "private", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--fit3", action="store_true")
    run(p.parse_args())
