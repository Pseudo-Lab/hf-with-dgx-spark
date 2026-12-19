"""A/B test prefill without changing the exact target, draft or decode policy."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import evidence as ev
import long_answers_check as check
import ranked_inputs as text
import ranked_suffix_run as old
import record as r
import retrieval_check
import search_check
import study


def execute(api, att, key, arm, fn):
    b = arm == "B"
    with (
        att.rust_scan(b) as scans,
        att.pipelined_qsa(b, skip_empty=b) as qsa,
        att.fused_delta_prepare(b) as fused,
        api.fused_residual(b) as join,
    ):
        row = fn()
    calls = {
        "scan": dict(scans),
        "qsa": dict(qsa),
        "fusion": dict(fused),
        "join": dict(join),
    }
    ev.check(
        calls == check.expected(key, arm), f"Unexpected dispatch at {key} {arm} {calls}"
    )
    return row, calls


def prepare(root, d, packages):
    api, draft, att, rms = packages

    def load(path, *, dense):
        # Preserve the measured MTP7 setup. Only checkpoint packing changes,
        # once before either arm runs, outside all inference measurements.
        ev.check(dense == "extended", "Unexpected BF16 import")
        d["settings"] = {
            "mode": "mixer",
            "dense": dense,
            "capacity": check.CAP,
            "rust_pack": True,
        }
        return api.load_lossless(path, dense=dense, rust_pack=True)

    wrapper = SimpleNamespace(
        __name__=api.__name__,
        load_lossless=load,
        prepare_=api.prepare_,
        load_mtp=api.load_mtp,
        decoder=api.decoder,
    )
    meta = {"mode": "mixer"}
    model, ctx, _ = dash.prepare(
        root, meta, False, capacity=check.CAP, packages=(wrapper, draft, att, rms)
    )
    d["draft_bytes"] = meta["draft_bytes"]
    ev.check(len(model.model.language_model.layers) == 40, "Incomplete Qwen4")
    return model, ctx


def measure(tok, model, runner, api, att, key, native):
    cap, task = check.CASES[key]
    prompt = text.metadata(cap)[task]
    x = r.q.encode(tok, text.prompt(cap, task))
    ev.check(
        x.input_ids.shape == (1, prompt["length"])
        and accuracy.digest(x.input_ids[0].tolist()) == prompt["ids"],
        "Changed Korean prompt",
    )
    limit = text.MAXIMUM[task]
    data = {"input": prompt, "proof": {}, "runs": []}
    expected = check.outputs(native, key)

    def proof():
        return dash.proof(model, runner, x, limit, False)

    def timed():
        return dash.timed(runner, x, limit, "mixer", expected)

    for arm in "AB":
        result, calls = execute(api, att, key, arm, proof)
        study.equal(result, expected, "Changed logits, IDs or cache for " + key)
        data["proof"][arm] = {"output": result, "calls": calls}
        print("proof", key, arm, result["tokens"], calls, flush=True)
    for arm in check.ORDER:
        result, calls = execute(api, att, key, arm, timed)
        data["runs"].append({"arm": arm, "sample": result, "calls": calls})
        print(
            key,
            arm,
            round(result["first_ns"] / 1e6, 3),
            round(result["total_ns"] / 1e6, 3),
            flush=True,
        )
    check.pair(key, data, expected)
    return data


def run(a):
    r.setup()
    path = a.folder / "answers.json"
    scratch = path.with_suffix(".pending")
    ev.check(not path.exists() and not scratch.exists(), "Choose a fresh folder")
    refs = check.control(a)
    base, native = refs
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    data.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        native={k: v["verified"] for k, v in native.items()},
        cases={},
    )
    packages = dash.modules()
    api, _, att, _ = packages
    model, ctx = prepare(a.root, data, packages)
    with torch.inference_mode(), api.fused_residual(), ExitStack() as stack:
        with att.suffix.observe() as calls:
            runner = stack.enter_context(ctx)
        data["layout"] = old.layout(runner, calls)
        data["layout"]["ranked_sixteens"] = calls.count((check.CAP, 16))
        print("capture", data["layout"], flush=True)
        check.placement(data["layout"])
        traces = r.runner_stamp(runner, tok)
        study.equal(traces, base["traces"], "Changed short traces")
        data["traces"] = ev.fingerprint(traces)
        old.select(runner, "mixer")
        torch.cuda.reset_peak_memory_stats()
        for key in check.CASES:
            data["cases"][key] = measure(tok, model, runner, api, att, key, native)
            r.save(scratch, data)
            torch.cuda.empty_cache()
        data["peak"] = torch.cuda.max_memory_allocated()
    data["verified"] = ev.fingerprint(data)
    check.audit(data, refs, True)
    r.save(scratch, data)
    scratch.rename(path)
    print("verified", data["verified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    check.args(p)
    p.set_defaults(git=True)
    run(p.parse_args())
