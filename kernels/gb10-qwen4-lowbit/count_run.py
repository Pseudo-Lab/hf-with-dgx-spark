"""Qualify bounded and unbounded periodic work against the full Qwen4 target."""

import argparse
import hashlib
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path

import accuracy
import basalt_speed_run as base
import context_run as context
import count_check as check
import count_tasks as src
import cycle_width_run as cycle
import dash_run
import evidence as ev
import record as r
import retrieval_check
import search_check
import study
import torch
from transformers import AutoTokenizer


def reference(model, x, k, tok, native):
    cap = check.limit(k)
    if native:
        cfg = r.q.greedy(model, cap)
        cfg.return_dict_in_generate = True
        cfg.output_logits = cfg.output_scores = True
        out = model.generate(
            input_ids=x, attention_mask=torch.ones_like(x), generation_config=cfg
        )
        ids = out.sequences[0, x.size(1) :].tolist()
        cache = r.cache_stamp(r.cached(out.cache), x.size(1) + len(ids) - 1)
        logits, scores = out.logits, out.scores
    else:
        ids, logits = model.generate(x, cap, output_logits=True)
        cache = base.cache(model, x, len(ids))
        scores = None
    ev.check(
        len(ids) == len(logits)
        and (scores is None or len(scores) == len(ids))
        and not set(ids[:-1]).intersection(accuracy.EOS),
        "Wrong stop or score count",
    )
    digest = hashlib.sha256()
    for j in range(0, len(ids), 64):
        y = ids[j : j + 64]
        matrix = torch.cat(logits[j : j + 64]).view(len(y), ev.V)
        if scores is not None:
            post = torch.cat(scores[j : j + 64]).view_as(matrix)
            ev.check(
                matrix.dtype == post.dtype == torch.float32
                and torch.equal(matrix.view(torch.int32), post.view(torch.int32)),
                "Different greedy scores",
            )
        full = matrix.float()
        ev.check(
            torch.isfinite(full).all().item() and full.argmax(-1).tolist() == y,
            "Greedy mismatch",
        )
        digest.update(accuracy.bits(full).cpu().numpy())
    proof = {
        "tokens": len(ids),
        "output": accuracy.digest(ids),
        "logits": digest.hexdigest(),
        "eos": ids[-1] in accuracy.EOS,
        "cache": cache,
    }
    answer = tok.decode(
        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    lines = list(map(ev.fingerprint, answer.strip().splitlines()))
    return {"proof": proof, "lines": lines, "quality": src.grade(k, lines)}


def controls(engine, items, data, tok, pending):
    for k in src.TASKS:
        row = reference(engine, items[k], k, tok, data["mode"] == "native")
        data["controls"][k] = row
        print(
            "control",
            data["mode"],
            k,
            row["proof"]["tokens"],
            row["quality"],
            flush=True,
        )
        r.save(pending, data)


def observe(runner):
    return {
        "schedule": cycle.trace(runner),
        "direct": list(runner.predictor.direct),
        "cuts": [list(v) for v in runner.cycle_cuts],
    }


def experiment(api, att, runner, items, tok, d, expected, pending):
    mode = d["mode"]
    keys = check.cases(mode)
    plan = runner.w3_prefill_plan() if mode == "w3" else None

    def select(arm):
        runner.enable_suffix(
            wide=True,
            series=True,
            double=True,
            quad=True,
            octet=True,
            periodic=True,
            count_hint=arm == "hint",
        )

    hint = import_module(api.__name__ + ".wide_suffix")._count_hint
    study.equal(
        {k: hint(items[k][0, -2048:].tolist()) for k in src.TASKS},
        {k: s[3] for k, s in src.SHAPES.items()},
        "Unexpected numeric tokenization",
    )
    for arm, w in check.ARMS.items():
        data = d["paths"][arm] = {}
        for k in keys:
            x = items[k]
            with cycle.path(api, att, runner, plan, w):
                select(arm)
                actual = base.verify_generation(
                    runner, x, check.limit(k), structure=tok if k == "struct" else None
                )
            study.equal(actual, expected[k], "Changed " + k + " generation")
            route = observe(runner)
            counts = check.dispatch(k, arm, route, actual["tokens"], x.size(1))
            data[k] = {"proof": actual, **route}
            print(
                "matched",
                mode,
                arm,
                k,
                actual["tokens"],
                counts["steps"],
                route["cuts"],
                flush=True,
            )
        r.save(pending, d)
    for arm, k in check.sequence(mode):
        with cycle.path(api, att, runner, plan, check.ARMS[arm]):
            select(arm)
            row = base.time_generation(runner, items[k], expected[k], check.limit(k))
        route = observe(runner)
        study.equal(
            {"proof": expected[k], **route},
            d["paths"][arm][k],
            "Changed measured route",
        )
        row.update(arm=arm, case=k, route=ev.fingerprint(route))
        d["trials"].append(row)
        print(
            "timed",
            mode,
            arm,
            k,
            round(expected[k]["tokens"] * 1e9 / row["total_ns"], 3),
            flush=True,
        )
        if len(d["trials"]) % len(keys) == 0:
            r.save(pending, d)


def optimized(a, items, data, reference, expected, tok, pending):
    cfg = data["config"]
    dense = a.mode == "bf16"
    scalar = a.mode == "scalar"
    api, binary, att, rms = dash_run.modules()
    if dense:
        model = context.staged_model(api, a.root)
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        cache = a.private / (cfg["profile"] + ".safetensors")
        study.equal(study.file_hash(cache), reference["source"], "Changed W3 cache")
        model = api.load_cache(a.root, cache)
        api.prepare_(model, rust_w3=True)
    draft = (
        None
        if scalar
        else api.load_mtp(
            a.root, binary=binary, projection_bits=tuple(cfg["bits"]), **cfg["draft"]
        )
    )
    options = {
        "rms": rms,
        "router": True,
        "accelerated": True,
        "capacity": cfg["capacity"],
        "retain_prefill": True,
        "draft": draft,
        "window_limit": cfg["window"],
        **cfg["settings"],
    }
    if scalar:
        with (
            att.rust_window(False),
            api.fused_residual(),
            api.decoder(model, att, **options) as runner,
            api.fused_residual(False),
            base.session(api, att, runner, runner.w3_prefill_plan(), "scalar"),
        ):
            ev.check(runner.head is None, "No short target head")
            controls(runner, items, data, tok, pending)
        return
    with (
        att.rust_window(),
        nullcontext() if dense else api.fused_residual(),
        api.front.reuse_preflight(shared=True, device=True) as pre,
        api.front.observe(graph_only=True) as captures,
        api.linked_ple(),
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
        api.decoder(model, att, **options) as runner,
        nullcontext() if dense else api.fused_residual(False),
    ):
        ev.check(runner.head is None, "No short target head")
        data.update(
            preflight=list(pre),
            panels=captures.count("ple_project32"),
            ahead=captures.count("early_grams"),
        )
        data["graphs"] = sorted(runner.predictor.graphs)
        experiment(api, att, runner, items, tok, data, expected, pending)


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(parents=True, exist_ok=True)
    dst = a.folder / (a.mode + ".json")
    pending = dst.with_suffix(".pending")
    ev.check(
        not dst.exists() and not pending.exists(), "Choose a fresh measurement path"
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    raw = src.render(tok)
    study.equal(src.ledger(raw), src.INPUTS, "Changed held-out prompts")
    control = check.gold(a.inputs, a.mode)
    baseline = prior = expected = None
    if a.mode in check.BASE:
        key = check.BASE[a.mode]
        baseline = ev.read(a.folder / (key + ".json"))
        check.audit(baseline, control, key, None, None, True)
        prior = check.anchor(a.inputs, a.mode, True)
        expected = check.expected(baseline, prior, a.mode)
        public = base.bench.tokens(a.fixtures)
        study.equal(
            base.bench.manifest(public),
            control["fixtures"]
            if a.mode == "bf16"
            else check.gold(a.inputs, "bf16")["fixtures"],
            "Changed public inputs",
        )
        raw["struct"] = public["struct"]
        if a.mode == "w3":
            extra = check.c.w3.local.render(tok)
            study.equal(
                check.c.w3.local.ledger(extra),
                check.c.w3.INPUTS,
                "Changed linked prompts",
            )
            raw.update(extra)
    d = r.named_environment(
        {k: retrieval_check.source(k) for k in sorted(check.SOURCES)}
    )
    d.update(
        mode=a.mode,
        config=check.config(a.mode),
        manifest=src.INPUTS,
        reference=control["verified"],
        source=control.get("source"),
        prior=prior and prior["verified"],
        baseline=baseline and baseline["verified"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        paths={},
        trials=[],
        controls={},
        preflight=[],
        panels=0,
        ahead=0,
        graphs=[],
    )
    items = {
        k: torch.tensor([v], device="cuda", dtype=torch.long) for k, v in raw.items()
    }
    torch.cuda.reset_peak_memory_stats()
    if a.mode == "native":
        model = r.b.load_model(a.root)
        controls(model, items, d, tok, pending)
    else:
        optimized(a, items, d, control, expected, tok, pending)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["reserved"] = torch.cuda.max_memory_reserved()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    check.audit(ev.read(pending), control, a.mode, baseline, prior, True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "inputs", "fixtures", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("mode", choices=check.MODES)
    run(p.parse_args())
