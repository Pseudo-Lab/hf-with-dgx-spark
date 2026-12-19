"""Compare two periodic widths in one worker with a shared, unscreened target."""

import argparse
from contextlib import contextmanager, nullcontext
from pathlib import Path

import basalt_speed_run as base
import context_run as context
import cycle_width_check as check
import dash_run
import evidence as ev
import record as r
import retrieval_check
import search_check
import study
import torch
from transformers import AutoTokenizer


@contextmanager
def path(api, att, runner, plan, limit):
    """Expose the selected subset without rebuilding any graph or projection."""
    saved, largest = runner.blocks, runner.block
    try:
        runner.blocks = {k: v for k, v in saved.items() if k <= limit}
        runner.block = runner.blocks[limit]
        if plan is not None:
            with base.session(api, att, runner, plan, "periodic128"):
                yield
        else:
            runner.enable_suffix(
                wide=True,
                series=True,
                double=True,
                quad=True,
                octet=True,
                periodic=True,
            )
            yield
    finally:
        runner.blocks, runner.block = saved, largest


def trace(runner):
    torch.cuda.synchronize()
    buffer = runner._flex
    ev.check(
        not (buffer.width or buffer.used or buffer.command.item()),
        "Uncommitted final state",
    )
    return {
        "history": [
            list(t)
            for t in zip(
                runner.drafted,
                runner.checked,
                runner.accepted,
                runner.copied,
                strict=True,
            )
        ],
        "cycles": list(runner.periodic_steps),
        "paired": list(runner.paired_steps),
        "groups": [list(t) for t in runner.qsa_groups],
    }


def experiment(api, att, runner, items, tok, d, ref, *, fixed):
    mode = d["mode"]
    plan = runner.w3_prefill_plan() if mode == "w3" else None
    check.preflight(d["preflight"], fixed=fixed)
    for limit in check.sizes(fixed):
        data = d["methods"][str(limit)] = {}
        for k, ids in items.items():
            with path(api, att, runner, plan, limit):
                actual = base.verify_generation(
                    runner,
                    ids,
                    check.w3.limit(k)
                    if k in check.w3.INPUTS
                    else check.bf.speed.bench.LIMITS[k],
                    structure=tok if k == "struct" else None,
                )
            study.equal(actual, ref["proof"][k], "Changed " + k + " generation")
            log = trace(runner)
            stats = check.dispatch(
                log, actual["tokens"], check.length(k), limit, fixed=fixed
            )
            data[k] = {"proof": actual, "trace": log}
            print(
                "exact",
                mode,
                k,
                limit,
                stats["steps"],
                stats["long"],
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    for limit, k in check.sequence(mode, fixed=fixed):
        case = d["methods"][str(limit)][k]
        p = case["proof"]
        count = (
            check.w3.limit(k)
            if k in check.w3.INPUTS
            else check.bf.speed.bench.LIMITS[k]
        )
        with path(api, att, runner, plan, limit):
            row = base.time_generation(runner, items[k], p, count)
        log = trace(runner)
        study.equal(log, case["trace"], "Different verifier path")
        row.update(case=k, limit=limit, trace=ev.fingerprint(log))
        d["trials"].append(row)
        print(
            "timed",
            mode,
            k,
            limit,
            check.w3.timing(row, p["tokens"])["wall_tps"],
            flush=True,
        )


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(parents=True, exist_ok=True)
    dst = a.folder / (a.mode + ".json")
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Pick a fresh output")
    ref = check.gold(a.inputs, a.mode)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    cfg = check.config(a.mode, fixed=a.fixed)
    raw = check.bf.speed.bench.tokens(a.fixtures)
    dense = a.mode == "bf16"
    if dense:
        study.equal(
            check.bf.speed.bench.manifest(raw), ref["fixtures"], "Changed Basalt inputs"
        )
    else:
        local = check.w3.local.render(tok)
        study.equal(
            check.w3.local.ledger(local), check.w3.INPUTS, "Changed local inputs"
        )
        raw.update(local)
    d = r.named_environment(
        {n: retrieval_check.source(n) for n in sorted(check.sources(a.fixed))}
    )
    d.update(
        mode=a.mode,
        config=cfg,
        source=ref.get("source"),
        reference=ref["verified"],
        methods={},
        trials=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    torch.cuda.reset_peak_memory_stats()
    api, binary, att, rms = dash_run.modules()
    if dense:
        model = context.staged_model(api, a.root)
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        cache = a.private / (cfg["profile"] + ".safetensors")
        study.equal(study.file_hash(cache), ref["source"], "Changed W3 weights")
        model = api.load_cache(a.root, cache)
        api.prepare_(model, rust_w3=True)
    draft = api.load_mtp(
        a.root, binary=binary, projection_bits=tuple(cfg["bits"]), **cfg["draft"]
    )
    items = {
        k: torch.tensor([raw[k]], device="cuda", dtype=torch.long)
        for k in check.KEYS[a.mode]
    }
    with (
        att.rust_window(),
        nullcontext() if dense else api.fused_residual(),
        api.front.reuse_preflight(shared=a.fixed, device=a.fixed) as pre,
        api.front.linked_bf16() if dense else api.front.linked_attention("quad"),
        nullcontext() if dense else api.front.linked_experts("column"),
        api.front.linked_shared(),
        api.front.linked_state(),
        api.front.linked_rows("fused"),
        api.front.linked_vocab32(),
        api.front.linked_vocab128(),
        att.compact_suffix(),
        api.front.linked_qsa(bands=not a.fixed, fixed=8 if a.fixed else None),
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
        nullcontext() if dense else api.fused_residual(False),
    ):
        ev.check(runner.head is None, "No vocabulary screening allowed")
        d["preflight"] = list(pre)
        experiment(api, att, runner, items, tok, d, ref, fixed=a.fixed)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(
        check.audit(ev.read(pending), ref, a.mode, True, fixed=a.fixed)["total"],
        flush=True,
    )
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "private", "inputs", "fixtures", "folder"):
        p.add_argument(n, type=Path)
    p.add_argument("mode", choices=check.KEYS)
    p.add_argument(
        "--fixed",
        action="store_true",
        help="Use single compact long graphs and a 512-row upper bound",
    )
    run(p.parse_args())
