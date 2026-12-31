"""Measure two-token service and cold grouped-prefill preparation on GB10.

One private decoder, same prompts and 32-slot graph. No timed call invokes
the single-stream oracle. All first tokens go to a local SimpleQueue.
"""

import argparse
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from queue import SimpleQueue
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import evidence as ev
import gpuwerk32_run as replay
import group_prefill_check as check
import packed_queue_check as queue
import record as r
import retrieval_check
import search_check
import study


def measure(worker, prompts, stream, inspect):
    channel = SimpleQueue()
    states = {}

    def observe(i, slot):
        n = slot.length
        ev.check(i not in states and n == int(slot.position.item()), "Stale slot")
        states[i] = (n, r.cache_stamp(r.from_runner(slot, n), n))

    start = r.clock()
    answers, logits = worker.generate_queue(
        prompts,
        check.LIMIT if inspect else 2,
        first_tokens=channel,
        emit_groups=stream,
        output_logits=inspect,
        inspect_final=observe if inspect else None,
    )
    end = r.clock()
    ev.check(
        [channel.get_nowait() for _ in answers]
        == [(i, x[0]) for i, x in enumerate(answers)]
        and channel.empty(),
        "First token was not announced in order",
    )
    events = [
        [event[k] - start for k in ("first_ns", "second_ns")] for event in worker.events
    ]
    row = {
        "elapsed": end - start,
        "events": events,
        "tokens": ev.fingerprint([xs[:2] for xs in answers]),
    }
    if inspect:
        rows = []
        for i, (ids, parts) in enumerate(zip(answers, logits, strict=True)):
            raw = torch.cat(parts).view(len(ids), ev.V).float()
            n, state = states[i]
            ev.check(
                len(ids) == check.LIMIT
                and n == prompts[i].size(1) + len(ids) - 1
                and torch.isfinite(raw).all()
                and raw.argmax(-1).tolist() == ids,
                "Wrong final greedy output",
            )
            rows.append(
                {
                    "tokens": len(ids),
                    "eos": ids[-1] in accuracy.EOS,
                    "output": accuracy.digest(ids),
                    "logits": accuracy.checksum(raw),
                    "cache": state,
                }
            )
        row["proof"] = rows
    return row


def use(mode, api, worker, waves, inspect=False):
    group_graph = import_module(api.__name__ + ".group_graph")
    with ExitStack() as stack:
        # The same decoder graph and preloaded weights serve all four arms.
        # Temporarily hide only this worker's optional prefill graphs.
        if mode in ("ordinary", "padded"):
            stack.enter_context(patch.dict(worker._prefill_groups, clear=True))
        if mode == "padded":
            stack.enter_context(group_graph.pending())
        hits = stack.enter_context(api.front.observe()) if inspect else None
        results = [measure(worker, w, mode == "emit", inspect) for w in waves]
        out = {"mode": mode, "waves": results}
        if inspect:
            out["calls"] = {k: hits.count(k) for k in check.CALLS}
        return out


def available():
    free = (
        int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
        * 1024
    )
    ev.check(
        free > (30 << 30) and torch.cuda.memory_reserved() < (74 << 30),
        "Insufficient graph headroom",
    )


def graph_setup(worker, shapes):
    steps = []
    for shape in shapes:
        available()
        before = torch.cuda.memory_allocated()
        start = r.clock()
        worker.prepare_prefill_group(tuple(shape))
        elapsed = r.clock() - start
        steps.append(
            {
                "lengths": shape,
                "ns": elapsed,
                "increase": torch.cuda.memory_allocated() - before,
            }
        )
        print("prepared", len(steps), steps[-1], flush=True)
    return steps


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / "result.json"
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Use a fresh directory")
    refs = queue.references(a, check.wide.PROFILE)
    path = a.private / (check.wide.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == refs[3], "Unexpected W3 cache")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    work, meta = replay.render(tok, a.suite, cuda=True)
    check.wide.inputs(meta)
    shapes = check.shapes(meta)
    waves = [[x.input_ids for x in work[j : j + 32]] for j in range(0, 128, 32)]
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    settings = check.ab.local.settings(check.wide.PROFILE)
    d.update(
        source=refs[3],
        settings=settings,
        inputs=meta,
        group=8,
        limit=check.LIMIT,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        proofs=[],
        runs=[],
    )
    api, _, att, rms = dash.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    with api.decoder(model, att, rms=rms, **settings) as runner:
        ev.check(
            runner.predictor is None and runner.head is None, "Use all target scores"
        )
        with api.front.observe(graph_only=True) as names:
            worker = runner.batch(32, skip_idle=True, **queue.PANELS).set_prefill_group(
                8
            )
        d["calls"] = [
            k
            for k in names
            if "panel_i8_" in k or k.startswith(("w3_", "mixer_", "w2_", "p4_"))
        ]
        study.equal(d["calls"], check.wide.launches(), "Different decode graph")
        torch.cuda.reset_peak_memory_stats()
        d["setup"] = graph_setup(worker, shapes)
        d["peak_setup"] = torch.cuda.max_memory_allocated()
        if a.probe:
            available()
            plain = use("ordinary", api, worker, waves[:1], True)
            graph = use("emit", api, worker, waves[:1], True)
            study.equal(
                plain["waves"][0]["proof"], graph["waves"][0]["proof"], "Probe mismatch"
            )
            print("probe ok", graph["calls"], flush=True)
            return
        d["serial"] = []
        for i, x in enumerate(work):
            d["serial"].append(dash.proof(model, runner, x, check.LIMIT, False))
            if (i + 1) % 32 == 0:
                print("serial", i + 1, flush=True)
        for mode in check.MODES:
            available()
            val = use(mode, api, worker, waves, True)
            check.proof(val, mode, d["serial"])
            d["proofs"].append(val)
            print("matched", mode, val["calls"], flush=True)
        torch.cuda.reset_peak_memory_stats()
        for mode in check.ORDER:
            value = use(mode, api, worker, waves)
            check.trial(value, mode, d["proofs"][0])
            d["runs"].append(value)
            print(
                "measured",
                mode,
                sum(x["elapsed"] for x in value["waves"]) / 1e9,
                flush=True,
            )
        d["peak_timing"] = torch.cuda.max_memory_allocated()
        worker.clear_prefill_groups()
        ev.check(not worker._prefill_groups, "Did not release groups")
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(check.audit(d, refs, True), flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.wide.options(p)
    for name in ("root", "private", "suite", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--probe", action="store_true")
    p.set_defaults(git=True)
    run(p.parse_args())
