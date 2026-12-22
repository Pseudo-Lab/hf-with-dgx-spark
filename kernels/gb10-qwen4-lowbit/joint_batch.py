"""Replay twelve- and sixteen-request groups before and after exact Rust projections."""

import argparse
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import batch_check as batch
import batch_run as client
import evidence as ev
import expert_run as layouts
import joint_check as check
import record as r
import study
import summarize
import verify_weights


def measure(api, att, rms, model, step, work, proof):
    active = check.ORDER[step] == "B"
    row = {
        "method": check.ORDER[step],
        "run": step,
        "storage": layouts.sizes(model),
        "qkv": layouts.qkv_size(model),
        "results": {},
    }
    torch.cuda.reset_peak_memory_stats()
    start = r.clock()
    with (
        torch.inference_mode(),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            screen_head=True,
            screen_bits=4,
            rust_gate_kv=active,
            retain_prefill=True,
            capacity=2048,
        ) as runner,
    ):
        row.update(
            capture_s=(r.clock() - start) / 1e9,
            prefill_bytes=runner.prefill_bytes,
            head_bytes=runner.head.index.nbytes,
            gate_kv=layouts.gate_layout(runner),
            draft=runner.predictor is not None,
            capacity=runner.capacity,
        )
        for width in check.WIDTHS if step < 2 else tuple(reversed(check.WIDTHS)):
            start = r.clock()
            group = runner.batch(width)
            setup = (r.clock() - start) / 1e9
            guards = client.guards(group, [v.input_ids for v in work[:width]])
            trace = client.prove(group, width, work, *proof, schedule=check.groups)
            before = runner.head.projected
            times = [
                client.timed(group, indices, work, proof[-2])
                for indices in check.groups(step // 2, width)
            ]
            row["results"][str(width)] = {
                **trace,
                "guards": guards,
                "setup_s": setup,
                "timed": times,
                "screened": runner.head.projected - before,
            }
            print(
                "completed",
                step,
                check.ORDER[step],
                width,
                batch.rates(times, width, requests=check.PER_PASS),
                flush=True,
            )
            del group
        row["peak_bytes"] = torch.cuda.max_memory_allocated()
    return row


def run(a):
    path = a.out / "runs.json"
    ev.check(not path.exists(), "Use a new result directory")
    r.setup()
    previous = check.references(a.records, a.reference, git=True)
    native, baseline, prior, questions, answers = previous
    result = r.environment(
        [summarize.SOURCES.get(k, ev.HERE) / k for k in sorted(check.SOURCES)]
    )
    result.update(
        profile=prior["profile"],
        traces_sha256=ev.fingerprint(prior["traces"]),
        build={
            p.name: study.experiment.check_build(p)
            for p in (ev.HERE, summarize.ATTN, summarize.RMS)
        },
        reference_sha256=native["verified"],
        runs=[],
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    att = study.experiment.kernel()
    rms = kernels.get_local_kernel(summarize.RMS / "build")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    work = client.workload(tok, a.public, questions)
    items = list(r.q.questions())
    xs = [r.q.encode(tok, items[i][2]).input_ids for i in batch.NATURAL]
    first = [baseline["quality"]["kmmlu"][i] for i in batch.NATURAL]
    gold = ev.read(a.records / "lossless-plus-answers.json")["answers"]
    proof = xs, first, [gold[i] for i in batch.NATURAL], native["fixed"], answers
    for x, f in zip(xs, first, strict=True):
        study.equal(
            accuracy.digest(x[0].tolist()), f["ids_sha256"], "natural prompt IDs"
        )
    model = api.load_lossless(a.root, dense="extended")
    api.prepare_(model, rust_experts=True)
    active = False
    for i, key in enumerate(check.ORDER):
        if (key == "B") != active:
            active = key == "B"
            layouts.switch_qkv(api, model, active)
        accelerated.release()
        result["runs"].append(measure(api, att, rms, model, i, work, proof))
    accelerated.release()
    result["weights"] = verify_weights.verify(
        api, model, a.root, a.private, lossless=True
    )
    result["verified"] = ev.fingerprint(result)
    print(check.validate(result, *previous, git=True))
    r.save(path, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "public", "records", "private", "reference", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
