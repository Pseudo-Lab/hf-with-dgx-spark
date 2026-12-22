"""Measure W3 prompt projections and CUDA Rust attention separately and together."""

import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import AutoTokenizer

import context_run as context
import dash_run as bench
import evidence as ev
import record as r
import retrieval_check
import search_check
import staged_attention_check as check
import study

ctx, peer = check.ctx, check.peer


@contextmanager
def execute(api, att, mode, plan, *, silu=None, inline_decay=False):
    if mode == "gate":
        ev.check(silu is not None, "Missing activation table")
    enabled = mode in check.ATTENTION
    with (
        api.front._staged_prefill(
            plan if mode in check.STAGING else None,
            gate=silu if mode == "gate" else None,
        ),
        att.rust_scan(enabled) as scan,
        att.fused_delta_prepare(enabled, inline_decay=inline_decay) as fusion,
        att.pipelined_qsa(enabled, skip_empty=enabled) as qsa,
        api.fused_residual(enabled) as join,
    ):
        yield {"scan": scan, "fusion": fusion, "qsa": qsa, "join": join}


def trial(d, model, api, att, runner, prompts, *, gate=False):
    modes = check.GATED if gate else check.MODES
    silu = runner.tables[0] if gate else None
    plan = runner.w3_prefill_plan()
    ev.check(plan.nbytes == check.staged.packed.COLUMN_BYTES, "Changed column storage")
    cases = tuple(prompts)
    gold = dict(zip(cases, d["proof"], strict=True))
    names = (
        {"routed", "extended_w3"}
        | check.staged.packed.OPS[check.staged.base.W3]
        | check.staged.packed.STAGED_OPS
        | check.FUSED_OPS
    )
    for k, mode in enumerate(modes + modes[::-1]):
        first = k < len(modes)
        arm = {"mode": mode, "verified": None, "runs": []}
        if first:
            arm["verified"] = []
            for i in cases:
                with (
                    execute(api, att, mode, plan, silu=silu) as hooks,
                    api.front.observe() as hits,
                ):
                    row = bench.proof(model, runner, prompts[i], peer.LIMIT, False)
                study.equal(row, gold[i], "Changed W3 proof")
                calls = dict(Counter(z for z in hits if z in names))
                observed = {k: dict(v) for k, v in hooks.items()}
                print("exact", mode, i, observed, calls, flush=True)
                study.equal(observed, check.expected(i, mode), "Unexpected dispatch")
                check.paths(calls, i, mode)
                arm["verified"].append(
                    {
                        "index": i,
                        "proof": ev.fingerprint(row),
                        "calls": calls,
                        "attention": observed,
                    }
                )
        for i in cases if first else cases[::-1]:
            with execute(api, att, mode, plan, silu=silu) as hooks:
                row = bench.timed(runner, prompts[i], peer.LIMIT, "series", gold[i])
            row.update(
                index=i, width=1, attention={k: dict(v) for k, v in hooks.items()}
            )
            study.equal(
                row["attention"], check.expected(i, mode), "Unexpected timed dispatch"
            )
            rates = ctx.sample(row, gold[i], i, "series")
            arm["runs"].append(row)
            print(
                "sample",
                mode,
                i,
                round(rates["ttft_s"], 4),
                round(rates["wall_tps"], 2),
                flush=True,
            )
        d["rounds"].append(arm)


@torch.inference_mode()
def run(a):
    r.setup()
    a.git = True
    a.profile = check.staged.base.W3
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / (a.band + ".json")
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Use fresh results")
    _, ctrl, sha = check.staged.base.identity(a, a.profile)
    path = a.private / (a.profile + ".safetensors")
    study.equal(study.file_hash(path), sha, "Unexpected W3 cache")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts, meta = context.render(a, tok)
    stock = peer.audit(ev.read(a.peer))
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    cfg = check.policy(a.band, gate=a.fused_gate)
    control = check.anchor(a, a.band)
    d.update(
        config=cfg,
        prompts=meta,
        rounds=[],
        anchor=control["verified"],
        stock=peer.digest(stock),
        capacity=cfg["capacity"],
        target=ev.fingerprint(ctrl["traces"]),
        cache=sha,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    torch.cuda.reset_peak_memory_stats()
    packages = bench.modules()
    api, binary, att, rms = packages
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    d["proof"] = control["proof"]
    proposal = api.load_mtp(
        a.root,
        depth=7,
        adaptive=True,
        binary=binary,
        projection_bits=tuple(cfg["bits"]),
        **cfg["draft"],
    )
    # Install the normalization adapters first. Each measured prefill
    # then chooses whether to use them and owns a fresh launch counter.
    with (
        api.fused_residual(),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=cfg["capacity"],
            retain_prefill=True,
            draft=proposal,
            **cfg["settings"],
        ) as runner,
        api.fused_residual(False),
    ):
        runner.enable_suffix(wide=True, series=True)
        study.equal(
            ev.fingerprint(r.runner_stamp(runner, tok)),
            d["target"],
            "Different startup",
        )
        trial(d, model, api, att, runner, prompts, gate=a.fused_gate)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    summary = check.audit(ev.read(pending), a, a.band, gate=a.fused_gate)
    print(a.band, summary["verified"], flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--band", choices=ctx.BANDS, required=True)
    check.options(p, gating=True)
    run(p.parse_args())
