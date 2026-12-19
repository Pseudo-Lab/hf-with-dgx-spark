"""Time short verification blocks on two frozen non-repetitive Basalt prompts."""

import argparse
from collections import Counter
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import basalt_speed_run as common
import dash_run
import evidence as ev
import narrow_experts_check as check
import record as r
import retrieval_check
import search_check
import study
import torch
import vector_draft_run as vectors
from transformers import AutoTokenizer

base = check.base


def capture(api, runner, mode, attention):
    target = import_module(api.__name__ + ".target")
    blocks = dict(runner.blocks)
    trace = {}
    active = mode in ("int8", "joint")
    with (
        api.front.w3_vectors(mode == "vectors"),
        api.front.narrow_experts(mode in ("narrow", "joint")),
    ):
        for n in check.WIDTHS:
            # Hold the same weights and allocations live. Select only the
            # dispatch being captured, then restore before every preflight.
            with (
                patch.object(runner, "narrow_int8", active),
                api.front.observe(graph_only=True) as names,
            ):
                block = target.Block(runner, n, runner.predictor.taps)
            hits = vectors.hits(names)
            if attention:
                hits.extend(
                    v for v in names if v.startswith(("sq_", "z_sq_", "nq_", "z_nq_"))
                )
            trace[str(n)] = dict(Counter(hits))
            study.equal(
                trace[str(n)],
                check.capture(mode, n, attention),
                f"Unexpected {mode} capture at {n}: {trace[str(n)]}",
            )
            runner._preflight(block)
            blocks[n] = block
    return blocks, trace


def compare(api, att, runner, tensors, tok, record, mtp, attention):
    plan = runner.w3_prefill_plan()
    graphs = {}
    reference, events = check.controls(mtp)
    if attention:
        size = sum(matrix.nbytes for _, matrix in runner.signed._saved_queries)
        study.equal(size, check.Q_BYTES, "Changed query tables")
        ev.check(runner.narrow_int8 and runner.signed.ready(), "INT8 preflight missing")
    for name in check.arms(attention):
        graphs[name], log = capture(api, runner, name, attention)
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

    for mode, k in check.schedule(attention):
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
        config=check.policy(a.attention),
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
        api.front.narrow_int8(a.attention),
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

        compare(api, att, runner, tensors, tok, d, mtp, a.attention)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(
        check.report(ev.read(pending), a.inputs, True, attention=a.attention)["counts"],
        flush=True,
    )
    pending.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "private", "inputs", "fixtures", "folder"):
        p.add_argument(arg, type=Path)
    p.add_argument(
        "--attention",
        action="store_true",
        help="Cross the INT8 and W3 specializations for two to eight rows.",
    )
    run(p.parse_args())
