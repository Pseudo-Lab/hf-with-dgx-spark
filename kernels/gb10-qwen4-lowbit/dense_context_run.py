"""Change only prompt kernels on one unpruned BF16 decoder, checking every arm."""

import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer

import context_run as context
import dash_run as bench
import dense_context_check as check
import evidence as ev
import record as r
import retrieval_check
import search_check
import staged_attention_run as prefill
import study

ctx = check.ctx
peer = check.peer


def trial(d, model, runner, api, att, prompts, ref):
    keys = tuple(prompts)
    gold = dict(zip(keys, ref["proof"], strict=True))

    def launch(mode, i, inspect):
        hooks = runner.prompt_mixer() if mode == "mixed" else nullcontext(Counter())
        with (
            hooks as mixed,
            prefill.execute(
                api,
                att,
                "current" if mode == "current" else "attention",
                None,
                inline_decay=mode in ("inline", "mixed"),
            ) as recorded,
        ):
            if inspect:
                observed = bench.proof(model, runner, prompts[i], peer.LIMIT, False)
                study.equal(observed, gold[i], "Full BF16 proof")
                row = {"proof": observed}
            else:
                row = bench.timed(runner, prompts[i], peer.LIMIT, "series", gold[i])
                row.update(width=1)
        counts = {k: dict(v) for k, v in recorded.items()} | {"mixer": dict(mixed)}
        study.equal(counts, check.expected(i, mode), "Unexpected prefill")
        bank = runner._flex
        ev.check(
            not (bank.used or bank.width or bank.command.item()), "Uncommitted target"
        )
        row.update(index=i, attention=counts)
        if inspect:
            print("exact", mode, i, gold[i]["tokens"], flush=True)
        else:
            rate = check.window.sample(row, gold[i], i)
            print(
                "sample",
                mode,
                i,
                round(rate["ttft_s"], 4),
                round(rate["wall_tps"], 2),
                flush=True,
            )
        return row

    # Probe, qualify and warm every mode before the first clocked request.
    for mode in check.MODES:
        d["checked"][mode] = [launch(mode, i, True) for i in keys]
    for j, mode in enumerate(check.ORDER):
        cases = keys if j < len(check.MODES) else keys[::-1]
        d["rounds"].append(
            {"mode": mode, "runs": [launch(mode, i, False) for i in cases]}
        )


@torch.inference_mode()
def run(a):
    r.setup()
    a.git = True
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / (a.band + ".json")
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Use fresh results")
    ref, dense = check.anchor(a, a.band)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts, meta = context.render(a, tok)
    cfg = check.policy(a.band)
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        config=cfg,
        prompts=meta,
        reference=ref["verified"],
        dense=dense["verified"],
        target=ref["target"],
        checked={},
        rounds=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    torch.cuda.reset_peak_memory_stats()
    api, rust, att, rms = bench.modules()
    model = context.staged_model(api, a.root)
    api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    draft = api.load_mtp(
        a.root,
        depth=cfg["depth"],
        adaptive=True,
        binary=rust,
        projection_bits=tuple(cfg["bits"]),
        **cfg["draft"],
    )
    with (
        att.rust_window() as calls,
        api.fused_residual(),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=cfg["capacity"],
            draft=draft,
            retain_prefill=True,
            window_limit=cfg["window"],
            **cfg["settings"],
        ) as runner,
        api.fused_residual(False),
    ):
        runner.enable_suffix(wide=True, series=True)
        d["prefill_bytes"] = runner.prefill_bytes
        d["capture"] = dict(calls)
        d["factor_bytes"] = sum(f.nbytes for _, f in runner._flex.buffers.values())
        study.equal(
            d["capture"], check.window.capture("buffer16"), "Unbuffered verification"
        )
        study.equal(
            ev.fingerprint(r.runner_stamp(runner, tok)), d["target"], "Changed startup"
        )
        trial(d, model, runner, api, att, prompts, ref)
        study.equal(dict(calls), d["capture"], "Verifier outside captured graph")
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    result = check.audit(ev.read(pending), a, a.band)
    print(a.band, result["verified"], flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inputs", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--band", choices=ctx.BANDS, required=True)
    check.options(p)
    run(p.parse_args())
