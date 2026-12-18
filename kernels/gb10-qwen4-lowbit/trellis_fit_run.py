"""Build one 2.998-bit Qwen4 in a fresh process, then check its greedy outputs."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

import dash_run
import evidence as ev
import expert_fit_run as prior
import generate
import record as r
import retrieval_check
import search_check
import study
import trellis_fit_check as audit


@torch.inference_mode()
def run(a):
    dest = a.folder / f"{a.index}.json"
    tmp = dest.with_suffix(".pending")
    ev.check(not dest.exists() and not tmp.exists(), "Choose a fresh trial")
    r.setup()
    refs = audit.inputs(a.records, True)
    ref, options, budget = refs
    arm = audit.ORDER[a.index]
    api, _, att, rms = dash_run.modules()
    d = r.environment([retrieval_check.source(k) for k in sorted(audit.SOURCES)])
    d.update(
        index=a.index,
        order=audit.ORDER,
        arm=arm,
        profile=audit.PROFILE,
        reference=ev.fingerprint(ref),
        moments=audit.MOMENTS,
        options=options,
        budget=budget,
        build={b.name: study.experiment.check_build(b) for b in search_check.BUILDS},
    )
    config = argparse.Namespace(
        profile=audit.PROFILE,
        root=a.root,
        cached=None,
        save_cache=None,
        engine="stream",
        records=a.records,
        rust_trellis_fit=arm == "B",
    )
    torch.cuda.reset_peak_memory_stats()
    start = r.clock()
    m = generate.prepare(api, config)
    d.update(
        ns=r.clock() - start,
        reserved=torch.cuda.max_memory_reserved(),
        allocated=torch.cuda.max_memory_allocated(),
        layers=len(m.model.language_model.layers),
        calls=getattr(config, "trellis_fit_calls", {}),
    )
    print("loaded", a.index, arm, d["ns"] / 1e9, d["calls"], flush=True)
    study.equal(d["calls"], audit.expected(options, arm), "CUDA Rust launches")
    d["tensors"] = prior.digest(
        {k: t.contiguous() for k, t in m.state_dict().items()}, options
    )
    print("checked", d["tensors"], flush=True)
    study.equal(
        d["tensors"]["bytes"], budget["model_bytes"] + 280, "Total model payload"
    )
    if a.index:
        base = ev.read(a.folder / "0.json")
        audit.verify(base, 0, refs, True)
        study.equal(base["tensors"], d["tensors"], "Changed weights")
    api.interleave_(m)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    with api.decoder(m, att, rms=rms, router=True) as runner:
        d["traces"] = r.runner_stamp(runner, tok)
        if a.index:
            study.equal(
                base["traces"], d["traces"], "Changed logits, scores, IDs or cache"
            )
        d["quality"] = r.runner_quality(runner, tok)
    if a.index:
        audit.matched(base, d)
    d["verified"] = ev.fingerprint(d)
    r.save(tmp, d)
    result = audit.verify(d, a.index, refs, True)
    tmp.rename(dest)
    print("verified", result["trace_tokens"], result["other_tokens"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "records", "folder"):
        p.add_argument(field, type=Path)
    p.add_argument("index", type=int, choices=range(len(audit.ORDER)))
    run(p.parse_args())
