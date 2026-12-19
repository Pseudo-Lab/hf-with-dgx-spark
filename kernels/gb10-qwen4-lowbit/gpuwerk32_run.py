"""Check a FIFO replay of two published GB10 workloads against single-stream W3."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import evidence as ev
import gpuwerk32_check as study32
import packed_queue_check as queue
import public_suite
import record as r
import retrieval_check
import search_check
import study


def render(tok, path, *, cuda):
    prompts = []
    meta = []
    for run, index, kind, text in study32.requests(path):
        x = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            return_dict=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        row = x.input_ids[0].tolist()
        ev.check(
            x.input_ids.shape == (1, len(row)) and bool((x.attention_mask == 1).all()),
            "Padding changed public input",
        )
        meta.append(
            {
                "run": run,
                "index": index,
                "kind": kind,
                "length": len(row),
                "ids": accuracy.digest(row),
            }
        )
        if cuda:
            prompts.append(x.to("cuda"))
    return prompts, meta


def proof(worker, prompts, limit):
    final = {}

    def observe(index, slot):
        ev.check(
            index not in final and slot.length == int(slot.position.item()),
            "Invalid cache boundary",
        )
        final[index] = (
            slot.length,
            r.cache_stamp(r.from_runner(slot, slot.length), slot.length),
        )

    ids, logits = worker.generate_queue(
        prompts, limit, output_logits=True, inspect_final=observe
    )
    ev.check(
        set(final) == set(range(len(prompts))), "Slot released without cache validation"
    )
    results = []
    for j, (x, tokens, parts) in enumerate(zip(prompts, ids, logits, strict=True)):
        z = torch.cat(parts).view(len(tokens), ev.V).float()
        length, cache = final[j]
        ev.check(
            torch.isfinite(z).all()
            and z.argmax(-1).tolist() == tokens
            and x.size(1) + len(tokens) - 1 == length,
            "Wrong greedy row, token count or cache",
        )
        results.append(
            {
                "tokens": len(tokens),
                "output": accuracy.digest(tokens),
                "eos": tokens[-1] in accuracy.EOS,
                "logits": accuracy.checksum(z),
                "cache": cache,
            }
        )
        del z
        parts.clear()
    return results, [
        [row[k] for k in ("slot", "first_step", "last_step")] for row in worker.events
    ]


def timed(worker, prompts, limit, *, sync=False):
    if sync:
        torch.cuda.synchronize()
    start = r.clock()
    ids, _ = worker.generate_queue(prompts, limit)
    if sync:
        torch.cuda.synchronize()
    elapsed = r.clock() - start
    data = []
    for event, tokens in zip(worker.events, ids, strict=True):
        row = dict(event)
        for k in ("start_ns", "first_ns", "last_ns"):
            row[k] -= start
        row.update(tokens=len(tokens), output=accuracy.digest(tokens))
        data.append(row)
    return {"events": data, "ns": elapsed, "steps": worker.queue_steps}


def reference(model, runner, work, meta, folder, signature):
    # Checkpoint only untimed, local proof hashes. On an interrupted run
    # never splice together the timed portion of two different sessions.
    partial = folder / "serial.pending"
    rows = []
    if partial.exists():
        d = ev.read(partial)
        ev.check(
            d["key"] == signature
            and d["sha"] == ev.fingerprint(d["rows"])
            and len(d["rows"]) <= len(work),
            "Incompatible single-request proofs",
        )
        rows = d["rows"]
        for i, row in enumerate(rows):
            study32.audit_proof(meta[i], row)
    for i in range(len(rows), len(work)):
        row = dash.proof(model, runner, work[i], study32.LIMIT, False)
        study32.audit_proof(meta[i], row)
        rows.append(row)
        if (i + 1) % 4 == 0:
            temp = folder / "serial.writing"
            r.save(temp, {"key": signature, "rows": rows, "sha": ev.fingerprint(rows)})
            temp.replace(partial)
            print("serial", len(rows), sum(x["tokens"] for x in rows), flush=True)
    return rows


@torch.inference_mode()
def run(a):
    r.setup()
    ev.check(not (a.folder / "w3.json").exists(), "Use a new output directory")
    refs = queue.references(a, study32.PROFILE)
    _, ctrl, _, sha = refs
    path = a.private / (study32.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == sha, "Different W3 cache")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    work, meta = render(tok, a.suite, cuda=True)
    study32.inputs(meta)
    d = r.environment([retrieval_check.source(n) for n in sorted(study32.SOURCES)])
    d.update(
        profile=study32.PROFILE,
        control=ctrl["verified"],
        cache=sha,
        inputs=meta,
        capacity=2048,
        bench=public_suite.BENCH_SHA,
        label=study32.LABEL,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    api, _, att, rms = dash.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        capacity=2048,
        accelerated=True,
        retain_prefill=True,
        rust_gate_kv=True,
        rust_delta=True,
    ) as runner:
        ev.check(
            runner.predictor is None and runner.head is None, "Require full vocabulary"
        )
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, ctrl["traces"], "Serial target")
        d["traces"] = ev.fingerprint(stamp)
        start = r.clock()
        with api.front.observe(graph_only=True) as names:
            worker = runner.batch(study32.WIDTH, skip_idle=True, **queue.PANELS)
        worker.set_prefill_group(queue.GROUP)
        calls = [
            n
            for n in names
            if "panel_i8_" in n or n.startswith(("mixer_", "w3_", "p4_", "w2_"))
        ]
        d.update(
            setup_ns=r.clock() - start,
            width=worker.width,
            group=worker.prefill_group,
            tile=queue.PANELS,
            calls=calls,
            prefill_bytes=runner.prefill_bytes,
            gate_kv_bytes=runner.gate_kv_bytes,
            delta_bytes=runner.delta_bytes,
        )
        print("ready", len(calls), calls[:8], d["setup_ns"], flush=True)
        study.equal(calls, study32.launches(), "All 40 layers")
        # Exercise release and compare two requests before the long run.
        probe = [dash.proof(model, runner, x, 4, False) for x in work[:2]]
        prompts = [x.input_ids for x in work]
        quick, _ = proof(worker, prompts[:64], 4)
        study.equal(probe, quick[:2], "Quick verification")
        print("probe", len(quick), flush=True)
        if a.probe:
            return
        single = reference(
            model, runner, work, meta, a.folder, ev.fingerprint(d["build"])
        )
        d["runs"] = []
        for i in (0, 64):
            torch.cuda.reset_peak_memory_stats()
            with api.front.observe() as observed:
                traces, schedule = proof(worker, prompts[i : i + 64], study32.LIMIT)
            study.equal(
                traces,
                single[i : i + 64],
                "Every generated ID, full FP32 logits and final cache",
            )
            d["peak"] = max(d.get("peak", 0), torch.cuda.max_memory_allocated())
            d["runs"].append(
                {
                    "serial": single[i : i + 64],
                    "verified": traces,
                    "schedule": schedule,
                    "heads": observed.count("shared_prompt_head"),
                    "plans": observed.count("prompt_plan"),
                }
            )
            print("matched", i, len(traces), d["peak"], flush=True)
        torch.cuda.reset_peak_memory_stats()
        for i, trial in enumerate(d["runs"]):
            trial.update(timed(worker, prompts[i * 64 : (i + 1) * 64], study32.LIMIT))
            print(
                "timed",
                i,
                study32.audit_run(trial, meta[i * 64 : (i + 1) * 64]),
                flush=True,
            )
        d["timing_peak"] = torch.cuda.max_memory_allocated()
        d["peak"] = max(d["peak"], d["timing_peak"])
    d["verified"] = ev.fingerprint(d)
    temp = a.folder / "w3.pending"
    r.save(temp, d)
    print(study32.audit(d, refs, True), flush=True)
    temp.rename(a.folder / "w3.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    study32.options(p)
    for name in ("root", "private", "suite", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--probe", action="store_true")
    p.set_defaults(git=True)
    run(p.parse_args())
