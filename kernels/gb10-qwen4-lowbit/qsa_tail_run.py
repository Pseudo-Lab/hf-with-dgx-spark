"""Compare Qwen4 full and cached edits, with the same MTP7 decoder."""

import argparse
import gc
import importlib
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import compact_delta_run as compact
import dash_run as dash
import evidence as ev
import expert_rows_run as core
import long_answers_run as long
import qsa_tail_check as check
import ranked_suffix_run as old
import record as r
import retrieval_check
import search_check
import study


def operator(att, q, k, v, bits):
    p = att.integration.prompt
    n = q.size(-2)
    passage = importlib.import_module(".passage", att.__name__)
    ref = passage.prefill(q, k, v, p.membership.Membership(bits))
    packed = p.prep(q, k, v, bits)
    fns = p.membership._loaded(q.device)
    ev.check(
        n % 128 == 0 and packed[-1].size(1) == n and ref.dtype == torch.bfloat16,
        "Wrong QSA extent",
    )
    data = {
        "sdpa": r.checksum(ref),
        "elements": ref.numel(),
        "order": check.MICRO,
        "timings": {},
        "operands": {
            name: r.checksum(x)
            for name, x in zip(("q", "k", "v", "bits"), (q, k, v, bits), strict=True)
        },
    }
    out = torch.empty((1, n, 16, 256), dtype=q.dtype, device=q.device)
    for span in check.spans(n):
        start = n - span
        name, width = check.variant(span)
        with att.pipelined_qsa(skip_empty=True, tail=True) as count:
            picked = p._tail(fns, out, span)
        ev.check(
            count == {name: 1} and picked == (fns[name], width),
            "Different suffix kernel",
        )
        ops = {"A": (fns["attend_tail"], 32), "B": picked}
        row = {"kernel": name, "width": width, "exact": {}, "ms": []}

        def call(arm, ops=ops, span=span, start=start):
            fn, w = ops[arm]
            p.membership._launch(
                fn, span // w, 128, *packed, out, rows=16, control=start
            )

        for arm in "AB":
            # Poison the prefix. It must survive a call without a write.
            out.fill_(-73.0)
            call(arm)
            ev.check(
                not (out[:, :start] != -73).any().item()
                and torch.equal(
                    out[:, start:].view(torch.int16), ref[:, start:].view(torch.int16)
                ),
                "Wrong suffix or touched prefix",
            )
            out[:, :start].copy_(ref[:, :start])
            call(arm)
            ev.check(
                torch.equal(out.view(torch.int16), ref.view(torch.int16)),
                "Different full QSA output",
            )
            row["exact"][arm] = r.checksum(out)
        for arm in check.MICRO:
            t0, t1 = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            t0.record()
            call(arm)
            t1.record()
            t1.synchronize()
            row["ms"].append(t0.elapsed_time(t1))
        data["timings"][str(span)] = row
    print(
        "layer",
        n,
        {s: v["ratio"] for s, v in check.operator(n, data).items()},
        flush=True,
    )
    return data


def operators(api, att, runner, x):
    p = att.integration.prompt
    visited = []
    result = {}
    invoke = p.attend

    def observe(q, k, v, selection, *, layer=None):
        value = invoke(q, k, v, selection, layer=layer)
        slot = check.store.old.QSA[len(visited)] if layer is None else layer
        ev.check(
            value is not None and q.size(-2) == x.size(1),
            "Unexpected attention fallback",
        )
        visited.append(slot)
        if str(slot) in check.LAYERS:
            result[str(slot)] = operator(att, q, k, v, selection.bits)
        return value

    with (
        patch.object(p, "attend", observe),
        att.rust_scan(),
        att.fused_delta_prepare(),
        api.fused_residual(),
        att.pipelined_qsa(skip_empty=True),
    ):
        runner._front(x)
    ev.check(tuple(visited) == check.store.old.QSA, "Incomplete QSA prompts")
    return result


@contextmanager
def pauses():
    events = []

    def collect(phase, info):
        if info["generation"] != 2:
            return
        if phase == "start":
            events.append(time.perf_counter_ns())
        elif events:
            events[-1] = time.perf_counter_ns() - events[-1]

    gc.callbacks.append(collect)
    try:
        yield events
    finally:
        gc.callbacks.remove(collect)


def request(api, att, runner, x, arm, name, experts, qsa, delta):
    before = len(qsa), len(delta)
    with (
        pauses() as events,
        att.rust_scan() as scans,
        att.fused_delta_prepare() as fused,
        api.fused_residual() as join,
        att.pipelined_qsa(skip_empty=True, tail=arm == "B") as sparse,
    ):
        row = core.generate(runner, x, experts, name)
    row.update(
        scans=scans["delta_scan"],
        gc2_ns=events,
        minimum=runner.minimum,
        checked=list(runner.checked),
        accepted=list(runner.accepted),
        calls={
            "scan": dict(scans),
            "qsa": dict(sparse),
            "join": dict(join),
            "fusion": dict(fused),
        },
        qsa=[v._asdict() for v in qsa[before[0] :]],
        delta=[v._asdict() for v in delta[before[1] :]],
    )
    print(arm, name, round(row["total_ns"] / 1e6, 2), row["calls"], flush=True)
    check.calls(arm, row)
    return row


def measure(api, att, runner, key, stream, expected, save):
    n, offset = map(int, key.split("-"))
    items = core.prompts(stream, n, offset)
    data = {"inputs": check.store.prior.fmt_ids(items), "operators": {}, "passes": []}
    ev.check(data["inputs"] == expected["inputs"], "Different text")
    target = {x["case"]: x["proof"] for x in expected["passes"][0]["records"]}
    x = {
        k: torch.tensor([v], device="cuda", dtype=torch.int64)
        for k, v in items.items()
        if k in check.PROMPTS
    }
    if key in check.KEYS[:2]:
        data["operators"] = operators(api, att, runner, x["anchor"])
        torch.cuda.empty_cache()
    print("warm", key, flush=True)
    # Warm shapes, both tail kernels and the checkpoint encoders outside
    # every measured pass. Release all retained inputs before starting T.
    with (
        att.rust_scan(),
        att.fused_delta_prepare(),
        api.fused_residual(),
        att.pipelined_qsa(skip_empty=True, tail=True),
    ):
        runner._front(x["shorter"])
        with (
            runner.reuse_expert_rows(compact=True),
            att.reuse_qsa(),
            att.reuse_delta(max_bytes=check.LIMIT, compact=True),
        ):
            runner._front(x["anchor"])
            runner._front(x["tail1"])
    torch.cuda.synchronize()
    for i, arm in enumerate(check.ORDER):
        step = {"arm": arm, "records": [], "inventory": []}
        with ExitStack() as stack:
            experts = None
            qsa, delta = [], []
            if arm != "T":
                experts = stack.enter_context(runner.reuse_expert_rows(compact=True))
                qsa = stack.enter_context(att.reuse_qsa())
                delta = stack.enter_context(
                    att.reuse_delta(max_bytes=check.LIMIT, compact=True)
                )
            for name in check.cases(i):
                row = request(api, att, runner, x[name], arm, name, experts, qsa, delta)
                ev.check(
                    row["proof"] == target[name], "Output, score or cache mismatch"
                )
                if arm != "T":
                    inventory = compact.inventory(att)
                    if name == "anchor":
                        step["inventory"] = inventory
                    ev.check(step["inventory"] == inventory, "Changed checkpoint")
                    check.store.counters(row, "B", n, check.PROFILE, name, inventory)
                step["records"].append(row)
        ev.check(runner._expert_rows is None, "Leaked expert bank")
        data["passes"].append(step)
        save(data)
    stats = check.family(data, expected, key)
    print(key, stats["series"]["all"]["total_ns"], flush=True)


def run(a):
    r.setup()
    dest = a.folder / (check.PROFILE + ".json")
    scratch = dest.with_suffix(".pending")
    ev.check(not scratch.exists() and not dest.exists(), "Choose a fresh path")
    refs, ctrl = check.store.references(a, check.PROFILE)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    stream = accuracy.corpus(tok)
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        profile=check.PROFILE,
        experts=ev.fingerprint(ctrl),
        budget=check.LIMIT,
        steps=check.store.prior.STEPS,
        corpus=accuracy.WIKI_SHA,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        families={},
    )
    packages = dash.modules()
    api, _, att, _ = packages
    load = api.load_lossless

    def mapped(root, **kwargs):
        model = load(root, mapped_grams=True, **kwargs)
        ev.check(
            type(
                model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
            ).__module__
            == api.__name__ + ".mapped_grams",
            "Expected mapped n-grams",
        )
        return model

    with patch.object(api, "load_lossless", mapped):
        _model, ctx = long.prepare(a.root, d, packages)
    d["settings"]["mapped_grams"] = True
    with torch.inference_mode(), api.fused_residual(), ExitStack() as stack:
        with att.suffix.observe() as calls:
            runner = stack.enter_context(ctx)
        d["layout"] = old.layout(runner, calls)
        d["layout"]["ranked_sixteens"] = calls.count((check.long.CAP, 16))
        check.long.placement(d["layout"])
        d["traces"] = ev.fingerprint(r.runner_stamp(runner, tok))
        ev.check(
            d["traces"] == ev.fingerprint(refs[0]["traces"]), "Changed short traces"
        )
        old.select(runner, "mixer")
        print("verified decoder", d["layout"], flush=True)
        for key in check.KEYS:

            def save(data, case=key):
                d["families"][case] = data
                r.save(scratch, d)

            measure(api, att, runner, key, stream, ctrl["families"][key], save)
            torch.cuda.empty_cache()
    d["verified"] = ev.fingerprint(d)
    check.audit(d, refs, ctrl, True)
    r.save(scratch, d)
    scratch.rename(dest)
    print("verified", d["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.store.args(p)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.set_defaults(git=True)
    run(p.parse_args())
