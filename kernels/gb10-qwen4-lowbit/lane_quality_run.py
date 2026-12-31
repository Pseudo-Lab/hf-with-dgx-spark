"""Generate the complete paired holdout with both signed expert projections."""

import argparse
import gc
from pathlib import Path

import torch

import evidence as ev
import holdout
import lane_model_run as build
import lane_quality_check as check
import many_run
import nested_run
import record as r
import study


@torch.inference_mode()
def run(a):
    r.setup()
    bits = a.bits
    dest = a.folder / f"panel{bits}.json"
    pending = dest.with_suffix(".pending")
    a.folder.mkdir(exist_ok=True, parents=True)
    ev.check(not dest.exists() and not pending.exists(), "Choose a new directory")
    refs, packages, nested, model, d = build.setup(a, check, bits)
    inputs = check.references(a.inputs, True, bits, refs)
    _, anchor, labels = inputs
    d.update(
        trial=anchor["verified"],
        controls={k: v["verified"] for k, v in labels.items()},
        passes=[],
    )
    tok, work = many_run.inputs(a.root, refs[1], check.INDICES)
    cases = list(holdout.questions(r.q))
    start = r.clock()
    banks = build.prepare(a.root, nested.lane_tables, refs[4], bits, d)
    d["prepare_ns"] = r.clock() - start
    check.lane.matrices(d, refs[-1])
    check.identities(d, anchor, labels)
    api, _, att, rms = packages
    for name in check.lane.modes(bits)[::-1]:
        gc.collect()
        torch.cuda.empty_cache()
        entry = {"mode": name, "answers": []}
        with (
            nested.activate(model, banks[name]),
            api.front.observe(graph_only=True) as launches,
            api.decoder(
                model,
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
            entry["bytes"] = sum(t.nbytes for t in model.state_dict().values())
            entry["traces"] = r.runner_stamp(worker, tok)
            entry["calls"] = [
                k
                for k in launches
                if k.startswith(
                    ("prefix2_", "prefix3_", "p4_", "lane25_", "lane35_", "lane40_")
                )
            ]
            ev.check(
                entry["calls"] == check.lane.calls(name)
                and entry["bytes"] == check.lane.size(name),
                "Wrong captured graph",
            )
            study.equal(
                entry["traces"],
                anchor["passes"][0]["traces"],
                "Changed full-vocabulary trace",
            )
            start = r.clock()
            for j in range(0, len(work), 25):
                batch = slice(j, j + 25)
                rows = nested_run.proof(
                    worker, tok, work[batch], cases, check.INDICES[batch]
                )
                if d["passes"]:
                    study.equal(
                        rows,
                        d["passes"][0]["answers"][batch],
                        "Changed scores, IDs or cache",
                    )
                entry["answers"].extend(rows)
                print(
                    "checked",
                    name,
                    len(entry["answers"]),
                    sum(r["result"]["correct"] for r in entry["answers"]),
                    (r.clock() - start) / 1e9,
                    flush=True,
                )
            entry["validation_ns"] = r.clock() - start
        d["passes"].append(entry)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print("quality", check.audit(d, inputs, True, bits)["quality"]["bf16"], flush=True)
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "inputs", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("--bits", type=int, choices=(2, 3), required=True)
    run(p.parse_args())
