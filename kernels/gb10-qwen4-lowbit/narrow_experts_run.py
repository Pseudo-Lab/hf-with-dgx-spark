"""Time short verification blocks on two frozen non-repetitive Basalt prompts."""

import argparse
from collections import Counter
from importlib import import_module
from pathlib import Path

import torch
from transformers import AutoTokenizer

import basalt_speed_run as common
import dash_run
import evidence as ev
import narrow_experts_check as check
import record as r
import retrieval_check
import search_check
import study
import vector_draft_run as vectors

base = check.base


def capture(api, runner, mode):
    target = import_module(api.__name__ + ".target")
    blocks = dict(runner.blocks)
    trace = {}
    with (
        api.front.w3_vectors(mode == "vectors"),
        api.front.narrow_experts(mode == "narrow"),
    ):
        for n in check.WIDTHS:
            with api.front.observe(graph_only=True) as names:
                block = target.Block(runner, n, runner.predictor.taps)
            trace[str(n)] = dict(Counter(vectors.hits(names)))
            study.equal(trace[str(n)], check.capture(mode, n), "Unexpected W3 launches")
            runner._preflight(block)
            blocks[n] = block
    return blocks, trace


def compare(api, att, runner, tensors, tok, record, mtp):
    plan = runner.w3_prefill_plan()
    graphs = {}
    reference, events = check.controls(mtp)
    for name in check.MODES:
        graphs[name], log = capture(api, runner, name)
        proofs = {}
        seen = {}
        with vectors.select(runner, graphs[name]):
            for k, x in tensors.items():
                with common.session(api, att, runner, plan, check.REPLAY) as calls:
                    p = common.proof(runner, x, k, tok)
                study.equal(p, reference[k], "Changed scores or state")
                proofs[k] = p
                seen[k] = common.history(runner, check.REPLAY, p["tokens"]) | {
                    "proof": ev.fingerprint(p),
                    "mixer": dict(calls),
                }
                study.equal(seen[k], events[k], "Changed verifier events")
                print(
                    "exact",
                    name,
                    k,
                    p["tokens"],
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
        record["checks"][name] = {"capture": log, "events": seen, "proof": proofs}

    for mode, k in check.schedule():
        with (
            vectors.select(runner, graphs[mode]),
            common.session(api, att, runner, plan, check.REPLAY) as calls,
        ):
            row = common.timed(runner, tensors[k], reference[k], k)
        row.update(
            mode=mode,
            case=k,
            mixer=dict(calls),
            **common.history(runner, check.REPLAY, reference[k]["tokens"]),
        )
        rates = check.equal(row, k, reference[k], events[k])
        record["runs"].append(row)
        print("sample", mode, k, rates["wall_tps"], flush=True)


@torch.inference_mode()
def run(a):
    r.setup()
    _, mtp = check.prior.control(a.inputs, True)
    raw = base.bench.tokens(a.fixtures)
    manifest = base.bench.manifest(raw)
    study.equal(manifest, mtp["fixtures"], "Different prompts")
    a.folder.mkdir(exist_ok=True, parents=True)
    target = a.folder / "measure.json"
    pending = target.with_suffix(".pending")
    ev.check(not target.exists() and not pending.exists(), "Use a new output")
    path = a.private / (base.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == mtp["source"], "Wrong W3 cache")
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        source=mtp["source"],
        config=check.policy(),
        fixtures=manifest,
        anchor=mtp["verified"],
        runs=[],
        checks={},
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    items = {k: raw[k] for k in check.CASES}
    cfg = base.policy()
    torch.cuda.reset_peak_memory_stats()
    api, binary, att, rms = dash_run.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    draft = api.load_mtp(
        a.root, binary=binary, projection_bits=tuple(cfg["bits"]), **cfg["draft"]
    )
    tensors = {
        k: torch.tensor([v], device="cuda", dtype=torch.long) for k, v in items.items()
    }
    with (
        att.rust_window(),
        api.fused_residual(),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=cfg["capacity"],
            retain_prefill=True,
            draft=draft,
            window_limit=cfg["window"],
            **cfg["settings"],
        ) as runner,
        api.fused_residual(False),
    ):
        ev.check(runner.head is None, "Unscreened target required")

        compare(api, att, runner, tensors, tok, d, mtp)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(check.report(ev.read(pending), a.inputs, True)["counts"], flush=True)
    pending.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "private", "inputs", "fixtures", "folder"):
        p.add_argument(arg, type=Path)
    run(p.parse_args())
