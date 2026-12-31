"""Separate the effects of DFlash2's packed blocks and its proposal head.

Keep one target resident for the forward and reverse orders. Real output
traces, verifier caches, and independent weight checks are outside timing.
"""

import argparse
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import block_check as check
import evidence as ev
import greedy_check as greedy
import greedy_run
import record as r
import retrieval_check
import search_check
import study
import verify_weights


def graph_us(predictor):
    # The real two-trace check has just primed the predictor. Replay
    # a single accepted anchor. This measures throughput in isolation.
    # The next request primes the private draft cache from scratch.
    pairs = [
        (torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(check.EVENTS)
    ]
    for _ in range(3):
        predictor.predict(1)
    for a, b in pairs:
        a.record()
        for _ in range(check.REPLAYS):
            predictor.predict(1)
        b.record()
    torch.cuda.synchronize()
    return [a.elapsed_time(b) * 1000 / check.REPLAYS for a, b in pairs]


def traces(runner, tok, control, depth=check.WIDTH):
    trace = r.runner_stamp(runner, tok)
    study.equal(trace, control["traces"], "Full scores and cache")
    greedy_traces = {}
    for name, x in r.inputs(tok).items():
        ids = greedy_run.restricted(runner, x.input_ids, 128, depth, True)
        state = greedy_run.cache_after(runner, x.input_ids.size(1) + 127)
        study.equal(ids, trace[name]["output"], "Greedy-only tokens")
        study.equal(state, trace[name]["cache"], "Greedy-only state")
        greedy_traces[name] = ev.fingerprint([ids, state])
    return ev.fingerprint(trace), greedy_traces


def audit(runner, tok, control, natural, plain, depth=check.WIDTH):
    stamp = runner.head.projected if runner.head else 0
    forced = accelerated.verify_replay(runner, tok, plain["forced"])
    ev.check(
        runner.head is None or runner.head.projected == stamp,
        "Screened teacher forcing",
    )
    return {
        "forced_sha256": ev.fingerprint(forced),
        "natural": greedy_run.natural_ids(runner, tok, depth, control, natural),
        "limits": greedy_run.states(runner, depth, plain),
    }


def run(a):
    target = a.folder / (a.profile + ".json")
    ev.check(not target.exists(), "Choose a new output directory")
    r.setup()
    inputs = greedy.controls(a.records, a.prior, git=True, profile=a.profile)
    _, control, natural, plain = inputs
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    builds = search_check.BUILDS
    api, rust, att, rms = [kernels.get_local_kernel(p / "build") for p in builds]
    data.update(
        build={p.name: study.experiment.check_build(p) for p in builds},
        profile=a.profile,
        baseline=plain["verified"],
        draft_revision=api.parallel.REVISION,
        draft_sha256=api.parallel.DIGEST,
        replays=check.REPLAYS,
        runs=[],
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    a.cache = a.profile != greedy.PROFILE
    model = accelerated.new_model(api, a, control, data)
    for i, key in enumerate(check.ORDER):
        bits, binary = check.METHODS[key]
        t = r.clock()
        draft = api.load_dflash(
            a.root,
            a.dflash_root,
            depth=check.WIDTH,
            adaptive=True,
            rust=rust if bits or binary else None,
            block_bits=bits,
            binary=binary,
        )
        row = {
            "run": i,
            "method": key,
            "block_bits": bits,
            "binary": binary,
            "draft_s": (r.clock() - t) / 1e9,
            "draft_bytes": draft.nbytes,
            "packed_layers": sum(
                isinstance(m, rust.BlockLinear) for m in draft.network.modules()
            ),
        }
        t = r.clock()
        with (
            torch.inference_mode(),
            api.decoder(
                model,
                att,
                rms=rms,
                router=True,
                accelerated=True,
                draft=draft,
                capacity=2048,
                screen_head=not a.cache,
            ) as runner,
        ):
            row["capture_s"] = (r.clock() - t) / 1e9
            row["index_bytes"] = runner.head.index.nbytes if runner.head else 0
            row["prefill_bytes"] = runner.prefill_bytes
            row["traces_sha256"], row["greedy_traces"] = traces(runner, tok, control)
            row["draft_us"] = graph_us(runner.predictor)
            row["before"] = r.hardware()
            row["public"] = accelerated.public(
                runner, check.WIDTH, tok, a.prompts, plain["public"]["samples"]
            )
            row["after"] = r.hardware()
            check.counts(row, a.profile)
            if i == check.ORDER.rindex("B"):
                row["audit"] = audit(runner, tok, control, natural, plain)
                check.audit_primary(row["audit"], control, natural, plain)
        del runner, draft
        accelerated.release()
        data["runs"].append(row)
        print(
            "complete",
            i,
            key,
            search_check.aggregate(row["public"]["samples"]),
            flush=True,
        )
    restored = verify_weights.verify(
        api, model, a.root, a.private, lossless=not a.cache
    )
    study.equal(restored, control["weights"], "Target payload after the experiment")
    data["weights"] = ev.fingerprint(restored)
    data["verified"] = ev.fingerprint(data)
    summary = check.analyze(data, *inputs, git=True)
    print(check.summary_table({a.profile: summary}), flush=True)
    r.save(target, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    for key in ("records", "private", "prior", "dflash_root", "prompts", "folder"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
