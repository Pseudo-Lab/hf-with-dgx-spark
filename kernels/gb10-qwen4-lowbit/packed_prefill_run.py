"""Alternate the existing and CUDA Rust prefill readers on a single full model."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer, BatchEncoding

import accuracy
import dash_run as dash
import evidence as ev
import packed_prefill_check as check
import record as r
import retrieval_check
import search_check
import study


def inputs(root):
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    work = r.inputs(tok)
    ids = accuracy.corpus(tok)
    ev.check(len(ids) == 297193, "Wrong WikiText-2 test data")
    for name, (offset, n, _) in check.WIKI.items():
        x = torch.tensor(
            ids[offset : offset + n], dtype=torch.long, device="cuda"
        ).view(1, n)
        work[name] = BatchEncoding(
            {"input_ids": x, "attention_mask": torch.ones_like(x)}
        )
    for name, (n, sha) in check.INPUTS.items():
        x = work[name].input_ids
        ev.check(
            x.shape == (1, n) and accuracy.digest(x[0].tolist()) == sha,
            "Unexpected prompt",
        )
    return work


def trial(api, runner, source, name, profile, ctrl):
    x = source.input_ids
    result = {
        "length": x.size(1),
        "input": accuracy.digest(x[0].tolist()),
        "positions": r.STEPS,
        "vocabulary": ev.V,
        "runs": [],
    }
    for mode in "AB":
        with api.front.packed_prefill(mode == "B"), api.front.observe() as hits:
            trace = r.trace_runner(runner, source)
        ops = Counter(k for k in hits if k in api.front._GROUP_WARPS)
        if name in ev.CASES:
            study.equal(trace, ctrl["traces"][name], "Classic " + profile)
        if mode == "A":
            baseline = trace
        else:
            study.equal(trace, baseline, "Changed tokens, logits or final cache")
        result[mode] = {
            "trace": check.target(trace),
            "ops": dict(ops),
            "routed": hits.count("routed"),
        }
        print("proof", name, mode, dict(ops), hits.count("routed"), flush=True)
    for mode in "AB" + check.ORDER:
        with api.front.packed_prefill(mode == "B"):
            values, clocks = r.stream_runner(runner, source, check.COUNT)
        study.equal(values, baseline["output"][: check.COUNT], "Changed timed IDs")
        result["runs"].append(
            {"mode": mode, "digest": ev.fingerprint(values), **clocks}
        )
    del result["runs"][:2]
    print(name, check.paired(result["runs"], result["A"]["trace"]["timed"]), flush=True)
    return result


@torch.inference_mode()
def run(a):
    r.setup()
    dest = a.folder / (a.profile + ".json")
    dest.parent.mkdir(exist_ok=True, parents=True)
    ev.check(not dest.exists(), "Choose a new output path")
    refs = check.queue.references(a, a.profile)
    _, ctrl, _, sha = refs
    path = a.private / (a.profile + ".safetensors")
    ev.check(study.file_hash(path) == sha, "Different weight cache")
    work = inputs(a.root)
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    data.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        profile=a.profile,
        control=ctrl["verified"],
        cache=sha,
        capacity=8192,
        proof=r.STEPS,
        count=check.COUNT,
        cases={},
    )
    api, _, att, rms = dash.modules()
    w3 = a.profile == check.queue.micro.PEER
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=w3)
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        capacity=data["capacity"],
        accelerated=True,
        retain_prefill=True,
        rust_gate_kv=w3,
        rust_delta=True,
    ) as runner:
        ev.check(
            runner.head is None and runner.predictor is None,
            "Expect full-vocabulary greedy generation",
        )
        data.update(
            prefill_bytes=runner.prefill_bytes,
            gate_kv_bytes=runner.gate_kv_bytes,
            delta_bytes=runner.delta_bytes,
            int8_copy_bytes=runner.signed_bytes,
        )
        for name in check.INPUTS:
            data["cases"][name] = trial(api, runner, work[name], name, a.profile, ctrl)
    data["verified"] = ev.fingerprint(data)
    r.save(dest.with_suffix(".partial"), data)
    check.audit(data, refs, a.profile, True)
    dest.with_suffix(".partial").rename(dest)
    print("verified", a.profile, data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.queue.args(p)
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.queue.PROFILES)
    p.set_defaults(git=True)
    run(p.parse_args())
