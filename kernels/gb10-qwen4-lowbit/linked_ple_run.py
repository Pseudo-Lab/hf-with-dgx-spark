"""Measure shared PLE projections only after full verification in each fresh worker."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import basalt_speed_run as base
import context_run as context
import cycle_width_check as check
import cycle_width_run as cycle
import dash_run
import evidence as ev
import linked_ple_check as panel
import record as r
import retrieval_check
import search_check
import study
import torch
from transformers import AutoTokenizer


def experiment(api, att, runner, items, tok, d, prior):
    mode = d["mode"]
    plan = runner.w3_prefill_plan() if mode == "w3" else None
    panel.validate_capture(d, mode, d["index"])

    def limit(k):
        return (
            check.w3.limit(k)
            if k in check.w3.INPUTS
            else check.bf.speed.bench.LIMITS[k]
        )

    for k, ids in items.items():
        with cycle.path(api, att, runner, plan, 512):
            actual = base.verify_generation(
                runner, ids, limit(k), structure=tok if k == "struct" else None
            )
        case = {"proof": actual, "trace": cycle.trace(runner)}
        study.equal(case, prior["methods"]["512"][k], "Different " + k + " work")
        d["cases"][k] = case
        print("exact", mode, k, actual["tokens"], d["panel_calls"], flush=True)
    for k in panel.sequence(mode, d["index"]):
        case = d["cases"][k]
        p = case["proof"]
        with cycle.path(api, att, runner, plan, 512):
            row = base.time_generation(runner, items[k], p, limit(k))
        log = cycle.trace(runner)
        study.equal(log, case["trace"], "Changed timed verifier path")
        row.update(case=k, trace=ev.fingerprint(log))
        d["trials"].append(row)
        print(
            "timed", mode, k, check.w3.timing(row, p["tokens"])["wall_tps"], flush=True
        )


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(parents=True, exist_ok=True)
    dst = a.folder / f"{a.mode}-{a.index}.json"
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Pick a fresh output")
    ref = check.gold(a.inputs, a.mode)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    cfg = panel.options(a.mode, a.index)
    prior = panel.anchor(a.inputs, a.mode, True)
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
        {n: retrieval_check.source(n) for n in sorted(panel.SOURCES)}
    )
    d.update(
        mode=a.mode,
        config=cfg,
        source=ref.get("source"),
        reference=prior["verified"],
        index=a.index,
        cases={},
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
        for k in panel.CASES[a.mode]
    }
    with (
        att.rust_window(),
        nullcontext() if dense else api.fused_residual(),
        api.front.reuse_preflight(shared=True, device=True) as pre,
        api.front.observe(graph_only=True) as captures,
        api.linked_ple() if cfg["linked_ple"] else nullcontext(),
        api.ahead_grams() if dense else nullcontext(),
        api.graph_gram_reads("recent") if dense else nullcontext(),
        api.front.linked_bf16() if dense else api.front.linked_attention("quad"),
        nullcontext() if dense else api.front.linked_experts("column"),
        api.front.linked_shared(),
        api.front.linked_state(),
        api.front.linked_rows("fused"),
        api.front.linked_vocab32(),
        api.front.linked_vocab128(),
        att.compact_suffix(),
        api.front.linked_qsa(fixed=8),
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
        d.update(
            panel_calls=captures.count("ple_project32"),
            ahead_calls=captures.count("early_grams"),
            bytes=runner.ple_panel.data.nbytes if runner.ple_panel is not None else 0,
        )
        experiment(api, att, runner, items, tok, d, prior)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    panel.audit(ev.read(pending), prior, a.mode, a.index, True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "private", "inputs", "fixtures", "folder"):
        p.add_argument(n, type=Path)
    p.add_argument("mode", choices=check.KEYS)
    p.add_argument("index", type=int, choices=range(4))
    run(p.parse_args())
