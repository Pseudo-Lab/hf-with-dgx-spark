"""Measure adaptive DeltaNet buffering or residual mixing on identical W3 prompts."""

import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accelerated
import adaptive_window_check as check
import context_run as context
import dash_run as bench
import evidence as ev
import record as r
import retrieval_check
import search_check
import staged_attention_run as prefill
import study

ctx, peer = check.ctx, check.peer


def trial(model, packages, tok, prompts, d, proposal, mode, reverse):
    api, _, att, rms = packages
    cfg = d["config"]
    with (
        att.rust_window(mode != "triton") as calls,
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
            window_limit=cfg["limits"][mode],
            **cfg["settings"],
        ) as runner,
        api.fused_residual(False),
        runner.prompt_mixer()
        if mode in check.MIX_KERNEL
        else nullcontext(Counter()) as mixer,
    ):
        runner.enable_suffix(wide=True, series=True)
        study.equal(
            ev.fingerprint(r.runner_stamp(runner, tok)),
            d["target"],
            "Different startup",
        )
        print("capture", mode, dict(calls), flush=True)
        study.equal(dict(calls), check.capture(mode), "Missing verifier graph")
        plan = runner.w3_prefill_plan()
        ev.check(
            plan.nbytes == check.staged.packed.COLUMN_BYTES, "Changed column storage"
        )

        def scope():
            mixer.clear()
            if mode in check.FACTORIAL:
                return prefill.execute(
                    api,
                    att,
                    "gate",
                    plan,
                    silu=runner.tables[0],
                    inline_decay=mode in check.INLINE,
                )
            return prefill.execute(api, att, "combined", plan)

        def counts(hooks):
            result = {k: dict(v) for k, v in hooks.items()}
            if mode in check.FACTORIAL:
                result["mixer"] = dict(mixer)
            return result

        cases = tuple(prompts)
        gold = dict(zip(cases, d["proof"], strict=True))
        factor_bytes = (
            0
            if runner._flex is None
            else sum(f.nbytes for _, f in runner._flex.buffers.values())
        )
        arm = {
            "mode": mode,
            "verified": [],
            "runs": [],
            "capture": dict(calls),
            "factor_bytes": factor_bytes,
        }
        names = (
            {"routed", "extended_w3"}
            | check.staged.packed.OPS[check.staged.base.W3]
            | check.staged.packed.STAGED_OPS
            | check.attention.FUSED_OPS
        )
        for i in cases:
            with (
                scope() as hooks,
                api.front.observe() as hits,
            ):
                row = bench.proof(model, runner, prompts[i], peer.LIMIT, False)
            study.equal(row, gold[i], "Changed W3 proof")
            observed = counts(hooks)
            routes = dict(Counter(z for z in hits if z in names))
            study.equal(observed, check.expected(i, mode), "Unexpected dispatch")
            check.paths(routes, i, mode)
            arm["verified"].append(
                {
                    "index": i,
                    "proof": ev.fingerprint(row),
                    "calls": routes,
                    "attention": observed,
                }
            )
            print("exact", mode, i, len(runner.accepted), flush=True)
        for i in cases[::-1] if reverse else cases:
            with scope() as hooks:
                row = bench.timed(runner, prompts[i], peer.LIMIT, "series", gold[i])
            row.update(index=i, width=1, attention=counts(hooks))
            study.equal(
                row["attention"],
                check.expected(i, mode),
                "Unexpected timed dispatch",
            )
            if runner._flex is not None:
                ev.check(
                    not (
                        runner._flex.width
                        or runner._flex.used
                        or runner._flex.command.item()
                    ),
                    "Uncommitted states",
                )
            rates = check.sample(row, gold[i], i)
            arm["runs"].append(row)
            print(
                "sample",
                mode,
                i,
                round(rates["return_tps"], 2),
                round(rates["wall_tps"], 2),
                flush=True,
            )
        study.equal(dict(calls), arm["capture"], "Verifier ran outside captured graph")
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
    cfg = check.policy(a.band, mixer=a.prompt_mixer, inline=a.inline_decay)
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
    api, binary, _, _ = packages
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
    for j, mode in enumerate(cfg["order"]):
        trial(
            model,
            packages,
            tok,
            prompts,
            d,
            proposal,
            mode,
            j >= len(cfg["order"]) // 2,
        )
        accelerated.release()
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    summary = check.audit(ev.read(pending), a, a.band)
    print(a.band, summary["verified"], flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--band", choices=ctx.BANDS, required=True)
    check.options(p)
    run(p.parse_args())
