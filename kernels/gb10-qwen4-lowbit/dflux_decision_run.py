"""Measure five verifier widths without committing speculative tokens, then time ABBA."""

import argparse
import struct
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run
import dflux_check as duo
import dflux_decision as check
import dflux_run as small
import draft_tiers_run as previous
import evidence as ev
import record as r
import retrieval_check
import search_check
import study


def survey(stream, tok, runner, q, expected):
    stamps = []
    widths = []
    answers = []
    confidence = []
    guesses = []
    predict = runner.predictor.predict

    def remember(n):
        stamps.append(perf_counter_ns())
        tokens, p = predict(n)
        guesses.append(tokens.clone())
        return tokens, p

    def choose(probs, room):
        k = check.probe(len(widths), room)
        widths.append(k)
        confidence.append(probs)
        return k + 1

    def one(proposed, choices, fixed):
        if not fixed or len(proposed) != widths[-1]:
            raise RuntimeError("Changed probe width")
        answers.append(choices[0])
        return 1

    with (
        patch.object(runner.predictor, "predict", remember),
        patch.object(stream, "width_for", choose),
        patch.object(stream, "accepted", one),
    ):
        ref = duo.stamp(previous.proof(tok, runner, q, set()))
    study.equal(
        ref, duo.stamp(expected), "The one-position survey changed target state"
    )
    ev.check(
        len(widths)
        == len(guesses)
        == len(stamps)
        == len(confidence)
        == len(answers)
        == duo.N - 2
        and runner.checked == widths
        and not any(runner.accepted),
        "Missing target prefix",
    )
    full = torch.stack(guesses).view(len(widths), 7)
    rows = []
    for i, pred in enumerate(full.tolist()):
        run = 0
        for got, want in zip(pred, answers[i:]):
            if got != want:
                break
            run += 1
        # Mark it as missing: there is no following predictor invocation.
        ns = stamps[i + 1] - stamps[i] if i + 1 < len(stamps) else None
        rows.append([widths[i], run, struct.pack("<7f", *confidence[i]).hex(), ns])
    return {
        "target": ev.fingerprint(ref),
        "guesses": accuracy.checksum(full),
        "rows": rows,
    }


def compare(stream, tok, runner, q, target, c, other):
    c.update(prices={"A": 8, "B": other}, proof={}, times=[])

    def width(probs, room):
        return check.width(probs, room, other)

    baseline = stream.width_for
    for key in "AB":
        with patch.object(stream, "width_for", baseline if key == "A" else width):
            c["proof"][key] = small.verify(tok, runner, q, "C", target)
    for key in check.ORDER:
        with patch.object(stream, "width_for", baseline if key == "A" else width):
            c["times"].append({"arm": key, **small.timed(runner, q)})
    print("measured", other, [x["total_ns"] for x in c["times"]], flush=True)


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
        cases={},
    )
    api, rust, att, rms = dash_run.modules()
    stream = import_module(api.__name__ + ".stream")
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
    draft = api.load_dflux(a.root, a.draft, rust=rust, block_bits=4, fused=True)
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        capacity=2048,
        accelerated=True,
        draft=draft,
        retain_prefill=True,
        **d["settings"],
    ) as runner:
        study.equal(
            r.runner_stamp(runner, tok), ctrl["traces"], "Changed short controls"
        )
        profiles = {}
        for name, q in prompts.items():
            target = serial["blocks"][name]["target"]
            c = survey(stream, tok, runner, q, target)
            profiles[name] = check.profile(c["rows"])
            d["cases"][name] = c
            print("prefixes", name, profiles[name], flush=True)
        for name, q in prompts.items():
            compare(
                stream,
                tok,
                runner,
                q,
                serial["blocks"][name]["target"],
                d["cases"][name],
                check.selection(profiles, name),
            )
    d.update(
        peak=torch.cuda.max_memory_allocated(),
        after=study.file_hash(path) if path else None,
    )
    d["verified"] = ev.fingerprint(d)
    r.save(tmp, d)
    result = check.audit(d, a.inputs, p, True)
    tmp.rename(dst)
    print("completed", p, result["rate"], result["pct"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "prompts", "draft", "folder"):
        parser.add_argument(k, type=Path)
    parser.add_argument("profile", choices=duo.PROFILES)
    run(parser.parse_args())
