"""Use greedy native Qwen 4 and compressed serial and queued alternatives."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, BatchEncoding

import accuracy
import evidence as ev
import generate
import gpuwerk32_run as replay
import queue_arithmetic_check as check
import record as r
import retrieval_check
import search_check
import spark_local_run as serial
import study


def answer(i, tok, model, runner, x, *, expected=None):
    if runner is None:
        source = BatchEncoding({"input_ids": x, "attention_mask": torch.ones_like(x)})
        ids, z, scores, cache = r.native(
            model, source, check.example.LIMIT, inspect=True
        )
        ev.check(
            torch.equal(z.view(torch.int32), scores.view(torch.int32)),
            "Changed native scores",
        )
        state = r.cached(cache)
    else:
        ids, tensors = runner.generate(x, check.example.LIMIT, output_logits=True)
        z = torch.cat(tensors).view(len(ids), ev.V).float()
        state = r.from_runner(runner, x.size(1) + len(ids) - 1)
    ev.check(
        z.shape == (len(ids), ev.V)
        and torch.isfinite(z).all()
        and z.argmax(-1).tolist() == ids,
        "Wrong greedy output",
    )
    row = {
        "ids": ids,
        "text": tok.decode(ids, skip_special_tokens=True),
        "first": z[0, ids[0]].item(),
        "digits": z[0, 15:25].tolist(),
        "proof": {
            "tokens": len(ids),
            "output": accuracy.digest(ids),
            "eos": ids[-1] in ev.EOS,
            "logits": accuracy.checksum(z),
            "cache": r.cache_stamp(state, x.size(1) + len(ids) - 1),
        },
    }
    if expected is not None:
        check.check_sum(expected, row, length=x.size(1))
    elif not check.answer(i, row):
        print("miss", i + 10, row["text"], row["digits"], flush=True)
    return row


def queues(runner, prompts, records):
    d = {}
    gold = [v["proof"] for v in records]
    for name, variant in check.VARIANTS.items():
        panels, state, wide = variant
        worker = generate.prepare_queue32(runner, panels, state, rust_vocab32=wide)
        for suffix, work in (("", prompts), ("-reverse", prompts[::-1])):
            key = name + suffix
            rows, timeline = replay.proof(worker, work, check.example.LIMIT)
            if state:
                plan = worker._state_plan
                ev.check(
                    plan.depth == 0 and plan.mode == plan.command.item() == plan.limit,
                    "Uncommitted DeltaNet state",
                )
            d[key] = {"results": rows, "schedule": timeline, "variant": list(variant)}
            check.queue(key, d[key], gold)
            print("proved", key, len(rows), flush=True)
        del worker
    return d


@torch.inference_mode()
def run(a):
    r.setup()
    name = a.profile
    native = name == check.REF
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / (name + ".json")
    ev.check(not dest.exists(), "Choose a new path")
    refs = check.code.fidelity.reference(a, name)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts = [generate.encode(tok, text, False) for text in check.example.QUESTIONS]
    tokens = [x[0].tolist() for x in prompts]
    check.validate_prompts(tokens)
    ev.check(
        all(
            tok.encode(str(j), add_special_tokens=False) == check.digits(str(j))
            for j in range(10)
        ),
        "Different digits",
    )
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    ctrl = refs[0 if native else 1]["traces"]
    d.update(
        inputs=tokens,
        profile=name,
        settings=check.code.settings(name),
        checkpoint=None if native else refs[3],
        control=ev.fingerprint(ctrl),
        queue={},
        limit=check.example.LIMIT,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    model, decoder = serial.prepare(a, refs)
    with decoder as runner:
        if not native:
            ev.check(
                runner.head is None and runner.predictor is None,
                "Need all scores without a draft",
            )
        stamp = r.native_stamp(model, tok) if native else r.runner_stamp(runner, tok)
        study.equal(stamp, ctrl, "Wrong serial replay")
        d["serial"] = [answer(i, tok, model, runner, x) for i, x in enumerate(prompts)]
        if name == check.W3:
            d["queue"] = queues(runner, prompts, d["serial"])
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    print(check.cases(d, name, refs, True), flush=True)
    r.save(dest, d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.code.queue.args(p)
    for k in ("root", "private", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.set_defaults(git=True)
    run(p.parse_args())
