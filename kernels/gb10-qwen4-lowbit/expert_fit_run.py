"""Time only generate.prepare in a fresh process. Inspect the weights afterwards."""

import argparse
from hashlib import sha256
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run
import evidence as ev
import expert_fit_check as audit
import expert_model_run as model
import expert_payload as payload
import generate
import mixed_decode_run as mixed
import record as r
import retrieval_check
import search_check
import study

DTYPES = {
    torch.bfloat16: "BF16",
    torch.float16: "F16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
}


def digest(weights, metadata):
    tensors = {}
    for k, t in weights.items():
        ev.check(t.is_contiguous() and t.dtype in DTYPES, "Not a portable tensor")
        h = sha256()
        for chunk in accuracy.bits(t).split(payload.BLOCK):
            h.update(chunk.cpu().numpy())
        tensors[k] = [
            DTYPES[t.dtype],
            list(t.shape),
            t.numel() * t.element_size(),
            h.hexdigest(),
        ]
    return payload.signature(tensors, metadata)


@torch.inference_mode()
def run(a):
    r.setup()
    p = a.profile
    order = audit.ORDERS[p]
    dest = a.folder / p / f"{a.index}.json"
    pending = dest.with_suffix(".pending")
    ev.check(not dest.exists() and not pending.exists(), "Choose a fresh trial")
    control = audit.mixed.reference(a.inputs, p, True)
    refs, native, _, ref = control
    source = ev.read(a.folder / "reference" / (p + ".json"))
    stamp = audit.payload(source, ref)
    arm = order[a.index]
    api, rust, att, rms = dash_run.modules()
    mask = refs["plans"]["plans"][p]["mask"]
    config = argparse.Namespace(
        root=a.root,
        profile=p,
        save_cache=None,
        cached=None,
        engine="stream",
        records=a.inputs / ("lowbit" if (a.inputs / "lowbit").exists() else "raw"),
        rust_expert_fit=arm == "B",
    )
    d = r.environment([retrieval_check.source(k) for k in sorted(audit.SOURCES)])
    d.update(
        profile=p,
        index=a.index,
        arm=arm,
        order=order,
        build={b.name: study.experiment.check_build(b) for b in search_check.BUILDS},
        mask=ref["mask"],
        control=ref["verified"],
    )
    torch.cuda.reset_peak_memory_stats()
    start = r.clock()
    m = generate.prepare(api, config)
    d["ns"] = r.clock() - start
    d.update(
        reserved=torch.cuda.max_memory_reserved(),
        allocated=torch.cuda.max_memory_allocated(),
        calls=getattr(config, "expert_fit_calls", {}),
        layers=len(m.model.language_model.layers),
    )
    print("loaded", p, a.index, arm, d["ns"] / 1e9, d["calls"], flush=True)
    d["tensor_digest"] = digest(
        m.state_dict(), api.expert_store.metadata(tuple(m._gb10_expert_mask))
    )
    study.equal(d["tensor_digest"], stamp, "Different packed model")
    study.equal(list(m._gb10_expert_mask), list(mask), "Different assignments")
    print("verified", stamp["bytes"], flush=True)
    api.prepare_(m)
    d["restored"] = model.decoded(api, m)
    study.equal(d["restored"], ref["restored"], "Expert values")
    public = audit.mixed.cache.public
    d["policy"] = public.config("B")
    d["settings"] = public.common.settings(audit.mixed.cache.CONFIG, "rust")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    draft = api.load_mtp(
        a.root,
        depth=7,
        adaptive=True,
        binary=rust,
        projection_bits=(8, 4),
        **d["policy"],
    )
    with (
        api.mixed_decode(),
        api.front.observe(graph_only=True) as names,
        api.decoder(
            m,
            att,
            rms=rms,
            router=True,
            capacity=2048,
            accelerated=True,
            draft=draft,
            retain_prefill=True,
            **d["settings"],
        ) as runner,
    ):
        d["graphs"] = mixed.selected(names)
        d["traces"] = r.runner_stamp(runner, tok)
        study.equal(
            d["traces"], native["traces"], "IDs, logits, scores or cache changed"
        )
    d["after"] = model.decoded(api, m)
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    audit.verify(d, p, a.index, control, source, True)
    pending.rename(dest)
    print("verified traces", d["verified"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inputs", "folder"):
        cli.add_argument(name, type=Path)
    cli.add_argument("profile", choices=audit.ORDERS)
    cli.add_argument("index", type=int, choices=range(4))
    run(cli.parse_args())
