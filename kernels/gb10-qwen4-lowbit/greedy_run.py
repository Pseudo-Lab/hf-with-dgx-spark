"""Full-model original-BF16 checks on the greedy-only path and on full-score requests."""

import argparse
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import boundary
import evidence as ev
import greedy_check as audit
import limits_check
import quick_suite
import record as r
import study
import summarize
import verify_weights


def restricted(runner, source, limit, depth, fixed=False):
    stamp = runner.head.projected if runner.head else 0
    ids, logits = runner.generate(source, limit, fixed=fixed)
    if logits:
        raise RuntimeError("A greedy-only call exposed an internal score buffer")
    audit.coverage(
        [
            {
                "output_tokens": len(ids),
                "projected": runner.head.projected - stamp if runner.head else 0,
                **accelerated.coverage(runner, depth, len(ids)),
            }
        ],
        depth,
        runner.head is not None,
        mtp_wide=depth == 7 and getattr(runner, "drafted", None) is not None,
    )
    return ids


def natural_ids(runner, tok, depth, control, answers):
    rows = []
    for (_, _, prompt, _), first, answer in zip(
        r.q.questions(), control["quality"]["kmmlu"], answers["answers"], strict=True
    ):
        row = r.q.encode(tok, prompt).input_ids
        study.equal(
            accuracy.digest(row[0].tolist()), first["ids_sha256"], "KMMLU input"
        )
        ids = restricted(runner, row, 32, depth)
        study.equal(ids, answer["output"], "greedy KMMLU IDs")
        rows.append(ev.fingerprint(ids))
        if len(rows) % 50 == 0:
            print("kmmlu", len(rows), flush=True)
    tasks = []
    for (task, prompt, _), item in zip(
        r.q.exercises(), control["quality"]["checks"], strict=True
    ):
        row = r.q.encode(tok, prompt).input_ids
        study.equal(
            (task, accuracy.digest(row[0].tolist())),
            (item["task"], item["ids_sha256"]),
            "JSON input",
        )
        ids = restricted(runner, row, 48, depth)
        study.equal(ids, item["output"], "greedy JSON IDs")
        tasks.append(ev.fingerprint(ids))
    return {"kmmlu": rows, "json": tasks}


def cache_after(runner, length):
    if runner.length != length or runner.position.item() != length:
        raise RuntimeError("Cache pointer or length after generation")
    return r.cache_stamp(r.from_runner(runner, length), length)


def states(runner, depth, earlier):
    result = []
    for i, ((prompt, n), old) in enumerate(
        zip(limits_check.CASES, earlier["cases"], strict=True)
    ):
        x = boundary.inputs(prompt, i)
        target = boundary.candidate(runner, x, n)
        study.equal(target, old, "boundary with full scores")
        ids = restricted(runner, x.input_ids, n, depth, True)
        observed = {
            "input": accuracy.checksum(x.input_ids),
            "output": accuracy.digest(ids),
            "state": ev.fingerprint(
                cache_after(runner, prompt + n - 1) if n > 1 else None
            ),
            "full": ev.fingerprint(target),
        }
        study.equal(observed, audit.boundary_record(old), "greedy-only boundary")
        result.append(observed)
    return result


def compare(runner, tok, depth, a, control, natural, plain, out):
    traces = r.runner_stamp(runner, tok)
    study.equal(traces, control["traces"], "original logits and caches")
    out["traces_sha256"] = ev.fingerprint(traces)
    out["greedy_traces"] = {}
    for name, prompt in r.inputs(tok).items():
        ids = restricted(runner, prompt.input_ids, 128, depth, True)
        state = cache_after(runner, prompt.input_ids.size(1) + 127)
        observed = ev.fingerprint([ids, state])
        study.equal(
            observed,
            ev.fingerprint([traces[name]["output"], traces[name]["cache"]]),
            "greedy cache",
        )
        out["greedy_traces"][name] = observed

    def timed(x, n, replay):
        stamp = runner.head.projected if runner.head else 0
        ids, sample = r.stream_runner(runner, x, n, replay)
        sample["projected"] = runner.head.projected - stamp if runner.head else 0
        sample.update(accelerated.coverage(runner, depth, len(ids)))
        sample["output_sha256"] = ev.fingerprint(ids)
        return ids, sample

    out["timing"] = r.timings(tok, timed, traces)
    stamp = runner.head.projected if runner.head else 0
    forced = accelerated.verify_replay(runner, tok, plain["forced"])
    out["forced_sha256"] = ev.fingerprint(forced)
    ev.check(
        runner.head is None or runner.head.projected == stamp,
        "Teacher forcing used screened logits",
    )
    out["rejected"] = boundary.guards(runner)
    out["natural"] = natural_ids(runner, tok, depth, control, natural)
    out["limits"] = states(runner, depth, plain)
    print("limits", len(out["limits"]), flush=True)
    out["public"] = accelerated.public(
        runner, depth, tok, a.public, plain["public"]["samples"]
    )
    out["quick"] = quick_suite.run(runner, tok, a.quick, depth, accelerated.coverage)
    quick_suite.compare(out["quick"], plain["quick"])


def run(a):
    r.setup()
    ev.check(
        a.method in audit.deployments(a.profile), "Unsupported verifier configuration"
    )
    mode, screen, resident = audit.settings(a.method)
    builds = [ev.HERE, summarize.ATTN, summarize.RMS]
    if audit.rust(a.method):
        builds.append(audit.RUST)
    depth = audit.DEPTH[mode]
    target = a.out / (a.method + ".json")
    ev.check(not target.exists(), "Use a fresh measurement folder")
    inputs = audit.controls(a.records, a.prior, git=True, profile=a.profile)
    _, control, natural, plain = inputs
    files = [summarize.SOURCES.get(f, ev.HERE) / f for f in sorted(audit.SOURCES)]
    out = r.environment(files)
    out.update(
        build={p.name: study.experiment.check_build(p) for p in builds},
        method=a.method,
        depth=depth,
        baseline=plain["verified"],
        profile=a.profile,
        index_bytes=0,
        draft_revision=None,
        draft_sha256=None,
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    rms = kernels.get_local_kernel(summarize.RMS / "build")
    att = study.experiment.kernel()
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    a.cache = a.profile != audit.PROFILE
    model = accelerated.new_model(api, a, control, out)
    t = r.clock()
    draft = None
    if mode == "mtp2":
        draft = api.load_mtp(a.root, depth=depth)
    elif mode == "mtauto":
        binary = (
            kernels.get_local_kernel(audit.RUST / "build")
            if audit.rust(a.method)
            else None
        )
        draft = api.load_mtp(a.root, depth=depth, adaptive=True, binary=binary)
    elif mode == "dfauto":
        draft = api.load_dflash(a.root, a.dflash_root, depth=depth, adaptive=True)
        out.update(
            draft_sha256=api.parallel.DIGEST, draft_revision=api.parallel.REVISION
        )
    out["draft_s"] = (r.clock() - t) / 1e9
    out["draft_bytes"] = 0 if draft is None else draft.nbytes
    with torch.inference_mode():
        t = r.clock()
        with api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            draft=draft,
            screen_head=screen,
            retain_prefill=resident,
        ) as runner:
            out["prefill_bytes"] = runner.prefill_bytes
            out["capture_s"] = (r.clock() - t) / 1e9
            if screen:
                out["index_bytes"] = runner.head.index.nbytes
            print(
                "ready",
                a.method,
                out["index_bytes"],
                round(out["capture_s"], 3),
                flush=True,
            )
            compare(runner, tok, depth, a, control, natural, plain, out)
        boundary.reject(
            lambda worker=runner: worker.generate(boundary.inputs(1, 1).input_ids, 1),
            RuntimeError,
        )
        out["rejected"] += 1
    del runner, draft
    accelerated.release()
    measured = verify_weights.verify(
        api, model, a.root, a.private, lossless=not a.cache
    )
    study.equal(measured, control["weights"], "verified weight payload")
    out["weights_sha256"] = ev.fingerprint(measured)
    out["verified"] = ev.fingerprint(out)
    audit.audit(out, *inputs, git=True)
    r.save(target, out)
    print("verified", a.method, out["verified"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("method", choices=audit.METHODS)
    for key in ("records", "private", "prior", "public", "quick", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--dflash-root", type=Path)
    parser.add_argument(
        "--profile", choices=(audit.PROFILE, *audit.LOWBIT), default=audit.PROFILE
    )
    args = parser.parse_args()
    if args.method.endswith("dfauto") != (args.dflash_root is not None):
        parser.error("Pass --dflash-root only for dfauto")
    run(args)
