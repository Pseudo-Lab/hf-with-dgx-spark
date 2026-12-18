"""Alternate two sets of preflighted CUDA graphs on the same W3 model."""

import argparse
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer, BatchEncoding

import accelerated
import code4k_run as study4
import dash_run as bench
import evidence as ev
import record as r
import retrieval_check
import search_check
import study
import vector_draft_check as check


@contextmanager
def select(runner, blocks):
    prev, largest = runner.blocks, runner.block
    try:
        runner.blocks = blocks
        runner.block = blocks[largest.width]
        yield
    finally:
        runner.blocks = prev
        runner.block = largest


def hits(names):
    return [n for n in names if n.startswith("w3_") or n == "gather_vectors"]


def prepare(api, runner, method, block_type):
    blocks = {}
    with api.front.w3_vectors(), api.front.observe(graph_only=True) as names:
        for n in check.WIDTHS[method]:
            blocks[n] = block_type(runner, n, runner.predictor.taps)
    captured = hits(names)
    check.validate_capture(captured, method, "vectors")
    for block in blocks.values():
        runner._preflight(block)
    return blocks, captured


def evaluate(a, packages, model, method, tok, prompts, prior):
    api, _, att, rms = packages
    draft, desc = study4.proposal(a, packages, method)
    config = check.base.prior.common.settings(a.profile, "rust")
    mod = import_module(api.__name__ + ".target")
    block_type = mod.Block
    recorded = []
    widths = []

    def record_block(runner, width, *args, **kw):
        # Exclude the initial single-token graph and any proposal launches.
        with api.front.observe(graph_only=True) as names:
            obj = block_type(runner, width, *args, **kw)
        recorded.extend(hits(names))
        widths.append(width)
        return obj

    with (
        api.front.w3_routes(),
        patch.object(mod, "Block", record_block),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            capacity=check.base.CAPACITY,
            accelerated=True,
            retain_prefill=True,
            draft=draft,
            **config,
        ) as runner,
    ):
        if method == check.base.SERIES:
            runner.enable_suffix(wide=True, series=True)
        else:
            desc["window"] = runner.predictor.capacity
        study.equal(desc, prior["arms"][method]["draft"], "Wrong draft")
        study.equal(list(runner.blocks), check.WIDTHS[method], "Unexpected graph sizes")
        study.equal(widths, list(runner.blocks), "Wrong verifier captures")
        old = list(recorded)
        check.validate_capture(old, method, "routes")
        other, new = prepare(api, runner, method, block_type)
        study.equal(
            ev.fingerprint(r.runner_stamp(runner, tok)), prior["target"], "Wrong traces"
        )
        print("captured", method, len(old), len(new), flush=True)
        original = prior["arms"][method]
        plans = {"routes": runner.blocks, "vectors": other}
        arms = {}
        for name, kernels in (("routes", old), ("vectors", new)):
            proof = []
            with select(runner, plans[name]):
                for i, x in enumerate(prompts):
                    tokens = []
                    row = bench.proof(
                        model,
                        runner,
                        x,
                        check.base.inputs.LIMIT,
                        False,
                        confirmed=tokens,
                    )
                    row["shape"] = check.base.shape(
                        tok.decode(tokens, skip_special_tokens=True)
                    )
                    study.equal(row, original["proof"][i], "Changed verification")
                    proof.append(row)
                    print("checked", method, name, i, row["tokens"], flush=True)
            arms[name] = {"kernels": kernels, "proof": proof}
        runs = []
        for j, name in enumerate(check.ORDER):
            with select(runner, plans[name]):
                rows = [
                    study4.timed(
                        runner, prompts[i], original["proof"][i], method, i, False
                    )
                    for i in check.base.order(False)[j // 2]
                ]
            runs.append({"layout": name, "rows": rows})
            print("timed", method, name, sum(x["total_ns"] for x in rows), flush=True)
        print(
            "verified",
            method,
            check.summarize(runs, original["runs"], original["proof"], method)[
                "decode_tps"
            ],
            flush=True,
        )
        return {
            "settings": config,
            "draft": desc,
            "prefill_bytes": runner.prefill_bytes,
            "arms": arms,
            "widths": list(runner.blocks),
            "preflight": sum(runner.blocks),
            "runs": runs,
        }


@torch.inference_mode()
def run(a):
    r.setup()
    a.git = True
    a.profile = check.PROFILE
    a.folder.mkdir(parents=True, exist_ok=True)
    dst = a.folder / "result.json"
    tmp = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not tmp.exists(), "Use a new output directory")
    prior = check.reference(a)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    inputs, meta = check.base.inputs.examples(tok, a.source)
    study.equal(meta, prior["inputs"], "Input mismatch")
    prompts = []
    for ids in inputs:
        x = torch.tensor([ids], device="cuda", dtype=torch.long)
        prompts.append(
            BatchEncoding({"input_ids": x, "attention_mask": torch.ones_like(x)})
        )
    path = a.private / (a.profile + ".safetensors")
    study.equal(study.file_hash(path), prior["cache"], "Wrong weights")
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        prior=prior["verified"],
        cache=prior["cache"],
        inputs=meta,
        target=prior["target"],
        capacity=check.base.CAPACITY,
        rust_w3=True,
        methods={},
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    torch.cuda.reset_peak_memory_stats()
    packages = bench.modules()
    api = packages[0]
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    for method in check.WIDTHS:
        d["methods"][method] = evaluate(a, packages, model, method, tok, prompts, prior)
        accelerated.release()
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(tmp, d)
    check.audit(ev.read(tmp), a, prior)
    tmp.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "private", "dflash", "folder"):
        p.add_argument(name, type=Path)
    check.options(p)
    run(p.parse_args())
