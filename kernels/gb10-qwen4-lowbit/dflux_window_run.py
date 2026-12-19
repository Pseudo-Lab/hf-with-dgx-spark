"""Localize scheduler dependence to the first changing DFlux draft tensor."""

import argparse
import gc
import struct
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import accuracy
import dash_run
import dflux_check as duo
import dflux_decision as decision
import dflux_run as small
import dflux_window_check as check
import draft_tiers_run as previous
import evidence as ev
import record as r
import retrieval_check
import search_check
import study


def capture(stream, tok, runner, q, target, price):
    """Copy only live context rows. No extra target calls inside the decoder."""
    p = runner.predictor
    original = p.predict
    choose = stream.width_for
    fc, hidden, guesses, prob = [], [], [], []
    take, keys, values, answers = [], [], [], []
    offset = q.shape[1] - 1

    def record(n):
        nonlocal offset
        take.append(n)
        span = slice(offset, offset + n)
        offset += n
        # Offline diagnostic projection with the exact input and the shape
        # used by Parallel.context. Not used for the proposal or in timing.
        h = p.h if p.shared_graph else p.h[:, :n]
        hidden.append(h[0, :n].clone())
        fc.append(F.linear(h, p.weights["fc.weight"])[0, :n].clone())
        ids, confidence = original(n)
        keys.append(p.keys[:, :, :, span].clone().movedim(3, 0))
        values.append(p.values[:, :, :, span].clone().movedim(3, 0))
        guesses.append(ids.view(1, 7).clone())
        prob.append(confidence.view(1, 7).clone())
        return ids, confidence

    def one(proposed, selected, fixed):
        ev.check(
            fixed
            and len(proposed) == decision.probe(len(answers), duo.N - 1 - len(answers)),
            "Bad survey",
        )
        answers.append(selected[0])
        return 1

    def width(probs, room):
        if price is None:
            return decision.probe(len(answers), room) + 1
        return choose(probs, room, cost=price)

    with ExitStack() as stack:
        stack.enter_context(patch.object(p, "predict", record))
        stack.enter_context(patch.object(stream, "width_for", width))
        if price is None:
            stack.enter_context(patch.object(stream, "accepted", one))
        result = duo.stamp(previous.proof(tok, runner, q, set()))
    study.equal(result, duo.stamp(target), "Different verified target")
    tensors = {
        k: torch.cat(rows)
        for k, rows in zip(
            check.FIELDS, (hidden, fc, keys, values, guesses, prob), strict=True
        )
    }
    events = small.schedule(runner)
    study.equal(take, check.lengths(events), "Wrong committed prefix")
    ev.check(
        len(guesses) == len(events) and prob[0].dtype == torch.float32,
        "Missing probabilities",
    )
    item = {
        "events": events,
        "target": ev.fingerprint(result),
        "hashes": {k: accuracy.checksum(v) for k, v in tensors.items()},
    }
    if price is None:
        ev.check(
            len(answers) == duo.N - 2 and all(n == 1 for n in take),
            "Missing survey row",
        )
        item["rows"] = []
        for i, (pred, probabilities) in enumerate(
            zip(tensors["guess"].tolist(), tensors["prob"].tolist(), strict=True)
        ):
            run = 0
            for token, actual in zip(pred, answers[i:]):
                if token != actual:
                    break
                run += 1
            item["rows"].append([run, struct.pack("<7f", *probabilities).hex()])
    return item, tensors


def compare(item, survey, live):
    # Align by absolute position even when verification advances by eight.
    lengths = check.lengths(item["events"])
    anchors = torch.tensor(lengths, device="cuda").cumsum(0) - 1
    count = int(sum(lengths))
    result = {}
    for k, x in live.items():
        proposal = k in ("guess", "prob")
        y = survey[k].index_select(0, anchors) if proposal else survey[k][:count]
        ev.check(
            x.shape == y.shape
            and x.dtype == y.dtype
            and x.numel() == x.size(0) * check.SIZE[k],
            "Invalid tensor shape",
        )
        a = x.contiguous().view(
            {2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
        )
        b = y.contiguous().view(a.dtype)
        counts = (a != b).reshape(len(a), -1).sum(1).tolist()
        # Compact per-row error counts permit independent commit-size analysis.
        result[k] = [accuracy.checksum(y), counts]
    item["comparison"] = result


def trial(a, d, modules, model, tok, prompts, ctrl, serial, prices, arm, first):
    api, rust, att, rms = modules
    stream = import_module(api.__name__ + ".stream")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter_ns()
    draft = api.load_dflux(
        a.root, a.draft, rust=rust, block_bits=4, shared_graph=arm == "B"
    )
    u = {"arm": arm, "draft_bytes": draft.nbytes, "cases": {}}
    with ExitStack() as stack:
        with api.front.observe(graph_only=True) as hits:
            runner = stack.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    capacity=2048,
                    accelerated=True,
                    draft=draft,
                    retain_prefill=True,
                    **d["settings"],
                )
            )
        torch.cuda.synchronize()
        u.update(
            setup_ns=perf_counter_ns() - start,
            allocated=torch.cuda.memory_allocated(),
            graphs=len(runner.predictor.graphs),
            paths=hits.count("residual_path7"),
            windows=hits.count("dflux_window8"),
        )
        trace = r.runner_stamp(runner, tok)
        study.equal(trace, ctrl["traces"], "Changed short target")
        u["control"] = ev.fingerprint(trace)
        for name, q in prompts.items():
            target = serial["blocks"][name]["target"]
            c = u["cases"][name] = {"proof": {}, "timed": {}}
            if first:
                item, baseline = capture(stream, tok, runner, q, target, None)
                c["survey"] = item
                for cost in prices[name]:
                    key = str(cost)
                    item, actual = capture(stream, tok, runner, q, target, cost)
                    compare(item, baseline, actual)
                    del actual
                    c["proof"][key] = item
                    print(
                        "live",
                        arm,
                        name,
                        key,
                        len(item["events"]),
                        {k: sum(v) for k, (_, v) in item["comparison"].items()},
                        flush=True,
                    )
                del baseline
        runner.generate(prompts["code"], 32, fixed=True)
        # Set the public configuration field. No patches or reference work.
        for name, q in prompts.items():
            for cost in prices[name]:
                runner.predictor.cost = cost
                u["cases"][name]["timed"][str(cost)] = small.timed(runner, q)
        u["peak"] = torch.cuda.max_memory_allocated()
    print("verified", arm, u["graphs"], u["setup_ns"], u["allocated"], flush=True)
    return u


@torch.inference_mode()
def run(a):
    a.folder.mkdir(exist_ok=True, parents=True)
    p = a.profile
    dst = a.folder / (p + ".json")
    tmp = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not tmp.exists(), "Use a fresh destination")
    r.setup()
    _, ctrl, sha, serial = duo.controls(a.inputs, p, True)
    original = ev.read(a.inputs / "dflux" / (p + ".json"))
    duo.verify(original, a.inputs, p, True)
    prior = ev.read(a.inputs / "dflux-decision" / (p + ".json"))
    decision.audit(prior, a.inputs, p, True)
    prices = {k: list(v["prices"].values()) for k, v in prior["cases"].items()}
    study.equal(
        prices,
        {k: [8, v["prices"]["B"]] for k, v in prior["cases"].items()},
        "Unexpected order",
    )
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCE)])
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts = previous.inputs(tok, a.prompts)
    d.update(
        profile=p,
        capacity=2048,
        control=ev.fingerprint(ctrl["traces"]),
        serial=serial["verified"],
        original=original["verified"],
        policy=duo.policy("C"),
        cache=sha,
        settings=duo.previous.settings(p),
        options=duo.previous.options(p),
        build={b.name: study.experiment.check_build(b) for b in search_check.BUILDS},
        prompts={key: accuracy.digest(x[0].tolist()) for key, x in prompts.items()},
        decision=prior["verified"],
        prices=prices,
        runs=[],
    )
    modules = dash_run.modules()
    api = modules[0]
    torch.cuda.reset_peak_memory_stats()
    path = None
    if p == "lossless-plus":
        model = api.load_lossless(a.root, **d["options"])
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        path = a.private / (p + ".safetensors")
        study.equal(study.file_hash(path), sha, "Changed private model")
        model = api.load_cache(a.root, path)
        api.prepare_(model)
    for i, k in enumerate(decision.ORDER):
        gc.collect()
        torch.cuda.empty_cache()
        d["runs"].append(
            trial(a, d, modules, model, tok, prompts, ctrl, serial, prices, k, i < 2)
        )
    d.update(
        after=study.file_hash(path) if path else None,
    )
    d["verified"] = ev.fingerprint(d)
    r.save(tmp, d)
    result = check.audit(d, a.inputs, p, True)
    tmp.rename(dst)
    print("completed", p, result["pct"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "prompts", "draft", "folder"):
        parser.add_argument(k, type=Path)
    parser.add_argument("profile", choices=duo.PROFILES)
    run(parser.parse_args())
