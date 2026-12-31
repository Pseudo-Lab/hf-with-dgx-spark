"""Run the predeclared panel on all four complete targets, in separate processes."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

import addition_check as check
import dash_run
import evidence as ev
import generate
import gpuwerk32_run as replay
import queue_arithmetic_run as first
import record as r
import retrieval_check
import search_check
import spark_local_run as serial
import study


def queues(api, runner, prompts, serial_rows, *, suite=check):
    result = {}
    gold = [x["proof"] for x in serial_rows]
    for tag in suite.TRIALS:
        spec = suite.config(tag)
        with api.front.observe(graph_only=True) as hits:
            worker = generate.prepare_queue32(
                runner,
                spec["panels"],
                spec["state"],
                rust_vocab32=spec["rust_vocab32"],
                vector_state=spec["vector_state"],
                vector_tiles=spec["vector_tiles"],
                mixed_panel=spec.get("mixed_panel", False),
            )
        name = "gather_tile_vectors_live"
        plan = worker._state_plan
        desc = {
            "calls": [k for k in hits if k.startswith("w3_") and "_tiles_" in k],
            "route": hits.count(name),
            "name": name,
            "vocab": hits.count("vocab4_d32"),
            "state": dict(plan.calls),
            "panels": [k for k in hits if "panel_i8_" in k],
        }
        print(
            "capture",
            tag,
            desc["calls"][:2],
            desc["vocab"],
            desc["route"],
            desc["state"],
            flush=True,
        )
        for suffix, work in (("", prompts), ("-reverse", prompts[::-1])):
            key = tag + suffix
            outputs, schedule = replay.proof(worker, work, suite.prior.example.LIMIT)
            clean = (
                plan.depth == 0
                and not plan.packed
                and plan.mode == plan.command.item() == plan.limit
            )
            result[key] = {
                "variant": spec,
                "capture": desc | {"released": clean},
                "schedule": schedule,
                "results": outputs,
            }
            suite.queue(key, result[key], gold)
            print("proved", key, len(outputs), flush=True)
        del worker
    return result


@torch.inference_mode()
def run(a, *, suite=check):
    r.setup()
    name = a.profile
    path = a.folder / (name + ".json")
    a.folder.mkdir(parents=True, exist_ok=True)
    ev.check(not path.exists(), "Use a fresh path")
    refs = suite.prior.code.fidelity.reference(a, name)
    native = name == suite.prior.REF
    ctrl = refs[0 if native else 1]["traces"]
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    pairs = suite.questions()
    prompts = [generate.encode(tok, suite.prompt(values), False) for values in pairs]
    ids = [x[0].tolist() for x in prompts]
    suite.validate_inputs(pairs, ids)
    d = r.environment([retrieval_check.source(n) for n in sorted(suite.SOURCES)])
    d.update(
        inputs=ids,
        profile=name,
        panel=suite.PLAN,
        preregistered=suite.REVISION,
        settings=suite.prior.code.settings(name),
        checkpoint=None if native else refs[3],
        control=ev.fingerprint(ctrl),
        queue={},
        limit=suite.prior.example.LIMIT,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    model, decoder = serial.prepare(a, refs)
    with decoder as runner:
        if native:
            stamp = r.native_stamp(model, tok)
        else:
            ev.check(
                runner.head is None and runner.predictor is None,
                "Full vocabulary without draft",
            )
            stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, ctrl, "Wrong serial replay")
        d["serial"] = []
        for i, (values, prompt) in enumerate(zip(pairs, prompts, strict=True)):
            d["serial"].append(
                first.answer(
                    i, tok, model, runner, prompt, expected=suite.expected(values)
                )
            )
            if not (i + 1) % 32:
                print("checked", name, i + 1, flush=True)
        if name == suite.prior.W3:
            api, _, _, _ = dash_run.modules()
            d["queue"] = queues(api, runner, prompts, d["serial"], suite=suite)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    print(suite.audit_one(d, name, refs, True)[0], flush=True)
    r.save(path, d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.OPTIONS(p)
    for k in ("root", "private", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("profile", choices=check.prior.PROFILES)
    p.set_defaults(git=True)
    run(p.parse_args())
