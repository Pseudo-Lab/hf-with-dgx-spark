"""Time one W3 H16 model with and without precomputed correlations."""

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
import h16_table_check as check
import record as r
import retrieval_check
import study


@torch.inference_mode()
def trial(
    i, key, api, rust, att, rms, root, path, tok, control, natural, *, share_book=False
):
    use_variant, drafting = check.methods(key)
    shared = share_book and use_variant
    table = use_variant and not shared
    row = {"index": i, "method": key}
    model, row["load_s"] = mma.clock(lambda: api.load_cache(root, path))
    study.equal(mma.inspect(model), check.core.layout(control, False), "H16 cache")
    _, row["prepare_s"] = mma.clock(
        lambda: api.prepare_(model, rust_h16=True, h16_table=table, h16_shared=shared)
    )
    row["storage"] = mma.inspect(model)
    h = importlib.import_module(api.__name__ + ".hproj")
    experts = mma.matrices(model)
    ev.check(
        all(w.h16_table is table and w.h16_shared is shared for w in experts),
        "Mixed lookup tables",
    )
    row["table_bytes"] = h._table(experts[0].low.device).nbytes if table else 0
    if i < 2:
        row["weights"] = [accuracy.checksum(h.audit_weights(w)) for w in experts]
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
            if k in ("ph_up", "ph_down", "pw_up", "pw_down", "ps_up", "ps_down")
        ]
        check.setup(row, shared=share_book)
        mma.observe(
            row, runner, tok, control, natural, draft, i == check.core.ORDER.index("C")
        )
    return row


def run(a):
    out = a.out / "crossover.json"
    part = a.out / "partial.json"
    ev.check(not out.exists() and not part.exists(), "Use a clean output directory")
    r.setup()
    control, natural, first = check.prior(a.prior, a.pair, a.records, True)
    path = a.private / "parity-h16.safetensors"
    study.equal(study.file_hash(path), control["cache"]["sha256"], "H16 cache")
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
            trial(
                i,
                key,
                *modules,
                a.root,
                path,
                tok,
                control,
                natural,
                share_book=a.shared,
            )
        )
        r.save(part, data)
        check.partial(data["runs"], control, first, shared=a.shared)
        accelerated.release()
    data["verified"] = ev.fingerprint(data)
    check.verify(data, control, first, True, shared=a.shared)
    r.save(part, data)
    part.rename(out)
    print("verified", data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "prior", "pair", "records", "private", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--shared", action="store_true")
    run(p.parse_args())
