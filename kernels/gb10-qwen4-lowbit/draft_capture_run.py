"""Measure compact draft capture and qualify every irregular length in a full worker."""

import argparse
from contextlib import contextmanager, nullcontext
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import accuracy
import basalt_speed_run as base
import context_run as context
import cycle_width_check as check
import cycle_width_run as cycle
import dash_run
import draft_capture_check as panel
import evidence as ev
import record as r
import retrieval_check
import search_check
import study
import torch
from transformers import AutoTokenizer


def agreement(p):
    """Compare all 491 omitted graphs to the same forward body after measurement."""
    device = p.device
    total = 0
    lengths = []

    def grab(prob, n):
        return tuple(
            t.detach().clone()
            for t in (
                prob,
                p.last,
                p.previous,
                p.edge,
                p.keys[:, :, 900 - n : 900],
                p.values[:, :, 900 - n : 900],
            )
        )

    def reset(n):
        p.keys[:, :, 900 - n : 900].zero_()
        p.values[:, :, 900 - n : 900].zero_()
        for t in (p.edge, p.previous, p.last, p.probability):
            t.zero_()

    torch.cuda.synchronize()
    with torch.cuda.stream(p.runner.stream):
        saved = p.position.clone()
        p.tokens.copy_(torch.arange(p.width, device=device).view(1, -1))
        p.position.fill_(900)
        p.h.normal_(generator=torch.Generator(device=device).manual_seed(173))
        p.keys.zero_()
        p.values.zero_()
        for n in range(17, p.width + 1):
            if n & (n - 1) == 0:
                continue
            reset(n)
            a = grab(p.predict(n), n)
            reset(n)
            b = grab(p.body(n), n)
            for u, v in zip(a, b, strict=True):
                ev.check(
                    u.shape == v.shape
                    and u.dtype == v.dtype
                    and torch.equal(accuracy.bits(u), accuracy.bits(v)),
                    f"Different draft for length {n}",
                )
                total += u.nbytes
            lengths.append(n)
            reset(n)
        p.position.copy_(saved)
    torch.cuda.synchronize()
    return {"lengths": lengths, "bytes": total}


@contextmanager
def observe(api, d):
    cls = import_module(api.__name__ + ".draft").Predictor
    old = cls._capture

    def timed(self, lengths):
        ev.check("draft_ns" not in d, "Duplicate draft")
        d["reserved_before"] = torch.cuda.memory_reserved()
        start = r.clock()
        old(self, lengths)
        d["draft_ns"] = r.clock() - start
        d["reserved_after"] = torch.cuda.memory_reserved()
        d["graphs"] = sorted(self.graphs)

    with patch.object(cls, "_capture", timed):
        yield


@contextmanager
def commit_observer(api, data):
    """Track linked captures and shared preflight separately from generation."""
    cls = import_module(api.__name__ + ".target").Block
    trial = import_module(api.__name__ + ".preflight")
    capture, shared = cls._capture, trial.shared
    blocks = data["linked_captures"] = []

    def observe_block(block, taps):
        if block.width < 32:
            return capture(block, taps)
        start = r.clock()
        capture(block, taps)
        elapsed = r.clock() - start
        plan = getattr(block, "_commit_plan", None)
        words = sum(x.numel() for x in plan._tables) if plan else 0
        blocks.append(
            {
                "width": block.width,
                "back": len(block.back),
                "planned": plan is not None,
                "words": words,
                "capture_ns": elapsed,
            }
        )

    def observe_shared(*args, **kwargs):
        ev.check("preflight_ns" not in data, "Duplicate preflight")
        start = r.clock()
        shared(*args, **kwargs)
        data["preflight_ns"] = r.clock() - start

    with (
        patch.object(cls, "_capture", observe_block),
        patch.object(trial, "shared", observe_shared),
    ):
        yield


def experiment(api, att, runner, items, tok, d, prior):
    mode = d["mode"]
    plan = runner.w3_prefill_plan() if mode == "w3" else None
    compact = d["config"]["draft"]["compact_graphs"]
    panel.validate_capture(d, mode, 1 if compact else 0)
    if "linked_commit" in d["config"]:
        totals = panel.counts(d, d["config"]["linked_commit"])
        ev.check(totals["plans"] == len(runner._commit_plans), "Missing linked plan")
        print("rollback", totals, flush=True)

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
        d["direct"][k] = list(runner.predictor.direct)
        d["cases"][k] = case
        print("exact", mode, k, actual["tokens"], d["panel_calls"], flush=True)
    for k in panel.sequence(mode, d["index"]):
        case = d["cases"][k]
        p = case["proof"]
        with cycle.path(api, att, runner, plan, 512):
            row = base.time_generation(runner, items[k], p, limit(k))
        log = cycle.trace(runner)
        study.equal(log, case["trace"], "Changed timed verifier path")
        study.equal(
            list(runner.predictor.direct), d["direct"][k], "Changed direct lengths"
        )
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
    cfg = panel.options(a.mode, a.index, commit=a.commit)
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
        {n: retrieval_check.source(n) for n in sorted(panel.sources(a.commit))}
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
    d["direct"] = {}
    start = r.clock()
    with (
        observe(api, d),
        commit_observer(api, d) if a.commit else nullcontext(),
        api.front.linked_commit() if cfg.get("linked_commit") else nullcontext(),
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
        d["setup_ns"] = r.clock() - start
        d["ready_reserved"] = torch.cuda.memory_reserved()
        d["ready_allocated"] = torch.cuda.memory_allocated()
        print(
            "ready",
            len(d["graphs"]),
            d["draft_ns"] / 1e9,
            d["setup_ns"] / 1e9,
            d["ready_reserved"],
            flush=True,
        )
        ev.check(runner.head is None, "No vocabulary screening allowed")
        d["preflight"] = list(pre)
        d.update(
            panel_calls=captures.count("ple_project32"),
            ahead_calls=captures.count("early_grams"),
            bytes=runner.ple_panel.data.nbytes if runner.ple_panel is not None else 0,
        )
        experiment(api, att, runner, items, tok, d, prior)
        d["peak"] = torch.cuda.max_memory_allocated()
        d["reserved_peak"] = torch.cuda.max_memory_reserved()
        d["agreement"] = (
            agreement(runner.predictor) if not cfg["draft"]["compact_graphs"] else None
        )
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    panel.audit(ev.read(pending), prior, a.mode, a.index, True, commit=a.commit)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "private", "inputs", "fixtures", "folder"):
        p.add_argument(n, type=Path)
    p.add_argument("mode", choices=check.KEYS)
    p.add_argument("index", type=int, choices=range(4))
    p.add_argument("--commit", action="store_true")
    run(p.parse_args())
