"""Run matched MTP3 code rounds on one GB10 after independent output checks."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import torch
from transformers import AutoTokenizer

import accuracy
import cohort_run
import evidence as ev
import gpuwerk32_run
import raw_http_run as raw
import record as r
import retrieval_check
import search_check
import spark_cohort_check as check
import study


def measure(worker, front, work, control, d):
    prompts = {t: [x.input_ids for x in work[i]] for t, i in check.ROUNDS}
    plans = {}
    for g in check.GROUPS:
        worker.set_prefill_group(g, max_length=256 if g == 8 else 128)
        plans[g] = worker._prompt_plan
        for t, index in check.ROUNDS:
            x = prompts[t]
            with front.observe() as calls:
                rows = list(worker._prefill(x))
            count = Counter(calls)["prompt_plan"]
            print("plans", t, g, count, flush=True)
            ev.check(count == check.calls(g), "Missing prompt plan")
            worker._check_inputs(x, rows)
            del rows
            proof, slots = gpuwerk32_run.proof(worker, x, check.LIMIT)
            item = {
                "round": t,
                "group": g,
                "plans": count,
                "slots": slots,
                "proof": proof,
                "commits": cohort_run.encode(worker),
            }
            metrics = check.proof(item, control["serial"][index], t, g)
            d["verified_runs"].append(item)
            print("verified", t, g, metrics, flush=True)
    gold = {(v["round"], v["group"]): v for v in d["verified_runs"]}
    for t, _ in check.ROUNDS:
        ev.check(
            gold[t, 4]["commits"] == gold[t, 8]["commits"],
            "Grouping changed the schedule",
        )

    # Bind only qualified plans from this worker. Preserve its decoder,
    # draft, resident projections and graph across all paired samples.
    for t, g in check.sequence():
        worker._prompt_plan = plans[g]
        x = prompts[t]
        torch.cuda.synchronize()
        start = perf_counter_ns()
        rows = list(worker._prefill(x))
        torch.cuda.synchronize()
        ns = perf_counter_ns() - start
        d["prompt"].append({"round": t, "group": g, "ns": ns, "slots": len(rows)})
        del rows
    check.check_clocks(d["prompt"], gold, False)
    print("start full", flush=True)
    for t, g in check.sequence():
        worker._prompt_plan = plans[g]
        x = prompts[t]
        torch.cuda.synchronize()
        start = perf_counter_ns()
        ids, scores = worker.generate_queue(x, check.LIMIT)
        torch.cuda.synchronize()
        ns = perf_counter_ns() - start
        hashes = [{"tokens": len(y), "output": accuracy.digest(y)} for y in ids]
        commits = cohort_run.encode(worker)
        ev.check(
            not any(scores)
            and hashes == check.output(gold[t, g]["proof"])
            and commits == gold[t, g]["commits"],
            "Timing replay differs from proof",
        )
        d["complete"].append(
            {"round": t, "group": g, "ns": ns, "ids": hashes, "commits": commits}
        )
        print("timed", t, g, ns, flush=True)
    worker._prompt_plan = None


@torch.inference_mode()
def run(a):
    r.setup()
    name = a.profile
    dst = a.folder / (name + ".json")
    pending = dst.with_suffix(".pending")
    a.folder.mkdir(parents=True, exist_ok=True)
    ev.check(not dst.exists() and not pending.exists(), "Choose a new folder")
    control, refs = check.baseline(a, name)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    meta, inputs = check.ctrl.encode(tok, a.repo)
    check.ctrl.manifest(meta)
    ev.check(meta == control["inputs"], "Different prompts")
    work = [x.to("cuda") for x in inputs]
    d = r.named_environment(
        {n: retrieval_check.source(n) for n in sorted(check.SOURCES)}
    )
    cfg = check.config(name)
    d.update(
        profile=name,
        config=cfg,
        reference=control["verified"],
        checkpoint=refs[3],
        rig=check.ctrl.s.RIG,
        inputs=meta,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        verified_runs=[],
        complete=[],
        prompt=[],
    )
    torch.cuda.reset_peak_memory_stats()
    api, binary, att, rms = raw.bench.modules()
    if name == check.cohort.base.DENSE:
        model = raw.context_run.staged_model(api, a.root)
        api.prepare_(model, rust_vector_experts=True, rust_vector_attn=True)
    else:
        path = a.private / (name + ".safetensors")
        study.equal(study.file_hash(path), refs[3], "Wrong packed model")
        model = api.load_cache(a.root, path)
        api.prepare_(model, rust_w3=True)
    proposal = api.load_mtp(
        a.root,
        depth=cfg["deep"],
        adaptive=False,
        binary=binary,
        projection_bits=tuple(cfg["bits"]),
    )
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        accelerated=True,
        capacity=cfg["capacity"],
        draft=proposal,
        retain_prefill=True,
        **cfg["settings"],
    ) as runner:
        ev.check(runner.head is None, "Expected the complete vocabulary")
        with api.front.observe(graph_only=True) as hits:
            worker = runner.concurrent_mtp(
                check.WIDTH,
                shared_qo=cfg["shared_qo"],
                shared_routes=cfg["shared_routes"],
                bf16_tiles=cfg["bf16_tiles"],
                window_limit=cfg["limit"],
            )
        graph = {
            "windows": worker.windows,
            "calls": dict(Counter(hits)),
            "resident": runner.prefill_bytes,
            "limit": worker.window_limit,
        }
        d["graph"] = graph
        check.cohort.capture(graph, name, check.WIDTH, "deep", pending=True)
        if cfg["bf16_tiles"]:
            check.cohort.vector_calls(graph["calls"], "tiles32")
        print("captured", name, torch.cuda.memory_allocated(), flush=True)
        measure(worker, api.front, work, control, d)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(
        "summary",
        name,
        check.audit(d, name, control, refs, True)["complete"],
        flush=True,
    )
    pending.replace(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("private", type=Path)
    parser.add_argument("repo", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("profile", choices=check.PROFILES)
    check.ctrl.queue.args(parser)
    parser.set_defaults(git=True)
    run(parser.parse_args())
