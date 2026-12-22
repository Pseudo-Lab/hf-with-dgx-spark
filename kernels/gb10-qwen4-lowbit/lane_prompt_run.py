"""Full-model GB10 comparison of the prompt and single-step expert schedules."""

import argparse
import gc
from pathlib import Path

import torch

import evidence as ev
import holdout
import lane_model_run as model
import lane_prompt_check as check
import many_run
import nested_run as bench
import record as r
import study


def one(api, worker, tok, baseline, mode, bits):
    fixed = r.inputs(tok)
    item = {
        "mode": mode,
        "inputs": {
            k: ev.fingerprint(v.input_ids[0].tolist()) for k, v in fixed.items()
        },
        "prefill": {},
        "runs": [],
        "answers": None,
    }
    traces = {}
    for name, source in fixed.items():
        with api.front.observe() as events:
            traces[name] = r.trace_runner(worker, source)
        launches = [k for k in events if k.startswith("lane")]
        study.equal(
            launches, check.sequence(bits, mode, name), "Unexpected prompt kernels"
        )
        item["prefill"][name] = check.stamp(launches)
    study.equal(traces, baseline["traces"], "Different logits, scores or state")
    item["traces"] = ev.fingerprint(traces)
    return item, fixed


@torch.inference_mode()
def run(a):
    r.setup()
    bits = a.bits
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / f"prompt{bits}.json"
    pending = dest.with_suffix(".pending")
    ev.check(not dest.exists() and not pending.exists(), "Choose a new directory")
    refs, packages, nested, network, d = model.setup(a, check, bits)
    old = check.anchor(a.inputs, refs, True, bits)
    baseline = old["passes"][1]
    api, _, att, rms = packages
    tok, work = many_run.inputs(a.root, refs[1], check.model.INDICES)
    cases = list(holdout.questions(r.q))
    d.update(anchor=old["verified"], passes=[])
    start = r.clock()
    bank = model.prepare(
        a.root, nested.lane_tables, refs[4], bits, d, compact_only=True
    )
    d["prepare_ns"] = r.clock() - start
    check.model.matrices(d, refs[-1], compact_only=True)
    check.payload(d, old, bits)
    for ix, mode in enumerate(check.STREAM if a.stream else check.ORDER):
        gc.collect()
        torch.cuda.empty_cache()
        with (
            nested.activate(
                network,
                bank[f"packed{bits}"],
                grouped=mode != "direct",
                stream=mode == "stream",
            ),
            api.front.observe(graph_only=True) as capture,
            api.decoder(
                network,
                att,
                rms=rms,
                router=True,
                capacity=2048,
                accelerated=True,
                retain_prefill=True,
                rust_gate_kv=True,
                rust_delta=True,
            ) as worker,
        ):
            ev.check(
                worker.predictor is None and worker.head is None,
                "Expected full vocabulary",
            )
            item, fixed = one(api, worker, tok, baseline, mode, bits)
            item["target_bytes"] = sum(x.nbytes for x in network.state_dict().values())
            item["decode"] = check.stamp([k for k in capture if k.startswith("lane")])
            if ix < 2:
                answers = bench.proof(worker, tok, work, cases, check.model.INDICES)
                study.equal(answers, baseline["answers"], "Changed prompt answers")
                item["answers"] = ev.fingerprint(answers)
            worker.generate(fixed["short"].input_ids, 4, fixed=True)
            for _ in range(check.REPS):
                for order in (("short", "code"), ("code", "short")):
                    item["runs"].append(
                        {
                            k: bench.time_one(worker, fixed[k], baseline["traces"][k])
                            for k in order
                        }
                    )
            d["passes"].append(item)
            print(ix, mode, check.metrics(item["runs"]), flush=True)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    result = check.audit(d, refs, old, True, bits, stream=a.stream)
    print(bits, result["speedup"], flush=True)
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("--bits", type=int, required=True, choices=(2, 3))
    p.add_argument(
        "--stream",
        action="store_true",
        help="Compare grouped prefill with and without compact streaming at decode.",
    )
    run(p.parse_args())
