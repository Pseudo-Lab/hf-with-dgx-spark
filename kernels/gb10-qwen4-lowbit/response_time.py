"""Measure a single warm, natural greedy pass without collecting full logits."""

import argparse
import gc
import subprocess
from contextlib import nullcontext
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import evidence as ev
import final_summary
import holdout
import paired
import public_original
import record as r
import response_check as check
import study
import summarize


def one(runner, x, n, depth, head):
    timer = r.b.TokenTimer()
    before = head.projected if head else 0
    start = r.clock()
    ids, _ = runner.generate(x, n, streamer=timer)
    end = r.clock()
    ev.check(
        len(timer.times) == len(ids) + 1 and 0 < len(ids) <= n, "Unexpected clock count"
    )
    return {
        "output_sha256": accuracy.digest(ids),
        "eos": ids[-1] in accuracy.EOS,
        "output_tokens": len(ids),
        "first_ns": timer.times[1] - start,
        "last_ns": timer.times[-1] - start,
        "total_ns": end - start,
        "projected": head.projected - before if head else 0,
        **accelerated.coverage(runner, depth, len(ids)),
    }


def measure(a):
    r.setup()
    name = a.profile
    native = name == "reference"
    screen = name == "lossless-plus"
    file = name + ".json"
    labels = ev.read(a.holdout / file)
    base = ev.read(a.holdout / "reference.json")
    previous = ev.read(a.records / file)
    final_summary.audit(labels, base, previous, True)
    ev.validate(previous, ev.read(a.records / "reference.json"))
    dst = a.out / file
    ev.check(not dst.exists(), "Choose a new output directory")
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ev.ROOT, text=True
    ).strip()
    files = [summarize.SOURCES.get(k, ev.HERE) / k for k in sorted(check.SOURCES)]
    meta = r.environment(files)
    for path in files:
        ev.check(
            meta["sources"][path.name] == summarize.historical(rev, path),
            "Commit timing sources first",
        )
    meta.update(
        measured_at=rev,
        profile=name,
        draft=None if native else "mtp2",
        screen_head=screen,
        control=labels["verified"],
        traces=ev.fingerprint(previous["traces"]),
        input_ids=holdout.INPUT_SHA,
        build={},
        requests=[],
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    cases = list(holdout.questions(r.q))
    if native:
        model = r.b.load_model(a.root)
        study.equal(r.native_stamp(model, tok), previous["traces"], "native traces")
        active = nullcontext(public_original.Original(model))
    else:
        meta["build"] = {
            p.name: study.experiment.check_build(p)
            for p in (ev.HERE, summarize.ATTN, summarize.RMS)
        }
        api = kernels.get_local_kernel(ev.HERE / "build")
        att = study.experiment.kernel()
        rms = kernels.get_local_kernel(summarize.RMS / "build")
        model = (
            api.load_lossless(a.root, dense="extended")
            if screen
            else api.load_cache(a.root, a.private / (name + ".safetensors"))
        )
        study.equal(
            sum(p.nbytes for p in model.state_dict().values()),
            previous["model_bytes"],
            "weight storage",
        )
        api.prepare_(model)
        draft = api.load_mtp(a.root, depth=2)
        active = api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            draft=draft,
            screen_head=screen,
        )
    with torch.inference_mode(), active as runner:
        if not native:
            study.equal(
                r.runner_stamp(runner, tok), previous["traces"], "kernel traces"
            )
        depth = 0 if native else 2
        head = runner.head if screen else None
        for x in r.inputs(tok).values():
            one(runner, x.input_ids, 32, depth, head)
        begin = r.clock()
        for i, (case, label) in enumerate(zip(cases, labels["results"], strict=True)):
            task, subject, index, prompt, _ = case
            x = r.q.encode(tok, prompt).input_ids
            digest = accuracy.digest(x[0].tolist())
            ev.check(
                (task, subject, index, digest)
                == tuple(label[k] for k in ("task", "subject", "row", "ids_sha256")),
                "Wrong prompt",
            )
            row = one(runner, x, holdout.LIMITS[task], depth, head)
            row.update(ids_sha256=digest)
            check.match([row], [label])
            meta["requests"].append(row)
            if (i + 1) % 25 == 0:
                print(name, i + 1, round((r.clock() - begin) / 1e9, 2), flush=True)
    del runner, model, active
    gc.collect()
    torch.cuda.empty_cache()
    meta["verified"] = ev.fingerprint(meta)
    check.audit(meta, labels, previous, True)
    r.save(dst, meta)
    print(name, "verified", len(cases), "timed responses")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("profile", choices=paired.INTERNAL)
    for key in ("records", "private", "holdout", "out"):
        p.add_argument(key, type=Path)
    measure(p.parse_args())
