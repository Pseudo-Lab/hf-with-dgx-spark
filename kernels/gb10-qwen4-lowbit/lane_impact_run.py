"""Replay the eight combinations of the three changed 2.5-bit words on the lost answers."""

import argparse
import gc
import json
from pathlib import Path

import evidence as ev
import holdout
import lane_impact_check as audit
import lane_model_run as build
import lane_order_run as prior
import many_run
import nested_run
import record as r
import torch

check = prior.check


def alternate(root, mod, fit, witnesses, tree):
    """Only re-read three source matrices. Verify all packed bytes against the full tree run."""
    shards = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    enc = prior.Balanced(mod, build.signed(mod, fit, 2).levels, fit, witnesses)
    buffer = torch.empty(16 * 2**20, dtype=torch.uint8)
    changed = {}
    for case in witnesses:
        j = case["matrix"]
        m, k = build.check.SHAPES[case["side"]]
        host, source = nested_run.read(root, shards, case["layer"], case["side"], m, k)
        enc.i = j
        raw = enc.encode(host.cuda())
        del host
        alt = enc.pack(raw, padded=False)
        build.complete(enc.levels, raw, alt)
        old = tree["matrices"][j]
        ev.check(
            [
                source,
                build.wiki_trace.digest(raw, buffer),
                build.wiki_trace.digest(alt.low, buffer),
            ]
            == [old["input"], old["canonical"], old["stores"]["packed2"]["sha256"]],
            "Different re-encoding",
        )
        changed[j] = alt
        del raw
    return changed


def divergence(x, y):
    ids, ref = x
    got, other = y
    n = min(len(ids), len(got))
    common = next((i for i in range(n) if ids[i] != got[i]), n)
    equal = common == n
    ev.check(not equal or ids == got, "Unexpected stop")
    end = common + (not equal)
    diff = ref[:end].view(torch.int32) != other[:end].view(torch.int32)
    counts = diff.sum(1).tolist()
    start = next((i for i, v in enumerate(counts) if v), None)
    gap = None
    if not equal:
        a = ref[common]
        b = other[common]
        i, j = ids[common], got[common]
        gap = {
            "former_first": i < j,
            "before": [a[i].item(), a[j].item()],
            "after": [b[i].item(), b[j].item()],
            "linf": (a - b).abs().max().item(),
            "changed": counts[common],
        }
    return {
        "common": common,
        "first_logits": start,
        "changed": sum(counts),
        "step": gap,
    }


def answer(worker, tok, case, idx, ids, slab):
    tokens, scores = worker.generate(ids, holdout.LIMITS[case[0]], output_logits=True)
    length = ids.size(1) + len(tokens) - 1
    ev.check(length == worker.length == worker.position.item(), "Wrong cache")
    result = nested_run.grading.grade(case, tok, tokens, ids, scores, slab)
    state = r.cache_stamp(r.from_runner(worker, length), length)
    row = {"index": idx, "prompt": ids.size(1), "result": result, "cache": state}
    return row, (tokens, torch.cat(scores).view(-1, ev.V).float().cpu())


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    path = a.folder / "measure.json"
    ev.check(not path.exists(), "Use a new output")
    inputs, tree, indices = audit.references(a.inputs, True)
    refs, base, cpu = inputs
    _, packages, nested, model, d = build.setup(a, audit, 2)
    tok, work = many_run.inputs(a.root, refs[1], indices)
    cases = list(holdout.questions(r.q))
    api, _, att, rms = packages
    d.update(control=base["verified"], tree=tree["verified"], passes=[])
    began = r.clock()
    bank = build.prepare(a.root, nested.lane_tables, refs[4], 2, d, compact_only=True)[
        "packed2"
    ]
    d["prepare_ns"] = r.clock() - began
    check.compare_weights(d, base, cpu, 2, False)
    other = alternate(a.root, nested.lane_tables, refs[4], tree["witnesses"], tree)
    matrix = [w for pair in bank for w in pair]
    slab = torch.empty(16 * 2**20, dtype=torch.uint8)
    original = {}
    for mask in audit.ORDER:
        gc.collect()
        torch.cuda.empty_cache()
        swap = audit.changes(mask, tree)
        chosen = [other[j] if j in swap else w for j, w in enumerate(matrix)]
        layers = list(zip(chosen[::2], chosen[1::2], strict=True))
        entries = []
        with (
            nested.activate(model, layers),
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
                worker.head is None and worker.predictor is None, "Expected all logits"
            )
            trace = {
                "mask": mask,
                "calls": [
                    k
                    for k in launches
                    if k.startswith(
                        ("prefix2_", "prefix3_", "p4_", "lane25_", "lane35_", "lane40_")
                    )
                ],
                "bytes": sum(t.nbytes for t in model.state_dict().values()),
                "bank": audit.signature(d, tree, mask),
                "answers": entries,
            }
            for i, x in zip(indices, work, strict=True):
                row, data = answer(worker, tok, cases[i], i, x.input_ids, slab)
                if not d["passes"]:
                    original[i] = data
                details = divergence(original[i], data)
                entries.append({"answer": row, "divergence": details})
                print(
                    mask,
                    i,
                    row["result"]["correct"],
                    details["first_logits"],
                    details["common"],
                    flush=True,
                )
                del data
        del worker
        d["passes"].append(trace)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    stats = audit.audit(d, (inputs, tree, indices), True)
    r.save(path, d)
    r.save(a.folder / "summary.json", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "private", "inputs", "folder"):
        p.add_argument(arg, type=Path)
    run(p.parse_args())
