"""Encode all experts once, compare identical books, then measure fixed traces."""

import argparse
import gc
from importlib import import_module
from pathlib import Path

import evidence as ev
import holdout
import lane_model_run as build
import many_run
import nested_run
import pair_model_check as check
import record as r
import study
import torch


def unpack(fit, bits):
    data = bytearray.fromhex(fit["sets"][str(bits)]["book_le"])
    return (
        torch.frombuffer(data, dtype=torch.bfloat16)
        .reshape(16, 16 if bits == 2 else 64, 2)
        .cuda()
    )


def stamp(events):
    return check.prompt.stamp(
        [
            k
            for k in events
            if k.startswith(
                (
                    "pair",
                    "lane",
                    "walsh",
                    "sign128_",
                    "radix84_",
                    "stripe84_",
                    "dual84_",
                    "quint84_",
                    "p4_",
                    "prefix2_",
                    "prefix3_",
                )
            )
        ]
    )


def evaluate(worker, api, tok, work, cases, tag, passes, scheme, *, prefill=None):
    if prefill is None:
        prefill = check.calls(tag, grouped=True, scheme=scheme)
    fixed = r.inputs(tok)
    entry = {
        "mode": tag,
        "inputs": {
            k: ev.fingerprint(v.input_ids[0].tolist()) for k, v in fixed.items()
        },
        "prefill": {},
        "runs": [],
        "traces": {},
    }
    for name, source in fixed.items():
        with api.front.observe() as launches:
            entry["traces"][name] = r.trace_runner(worker, source)
        entry["prefill"][name] = stamp(launches)
        study.equal(
            entry["prefill"][name],
            check.prompt.stamp(prefill),
            "Wrong prefill kernels",
        )
    if passes:
        study.equal(entry["traces"], passes[0]["traces"], "Different fixed outputs")
    if len(passes) < 2:
        start = r.clock()
        answers = []
        for j in range(0, 450, 25):
            section = slice(j, j + 25)
            rows = nested_run.proof(
                worker, tok, work[section], cases, check.panel.INDICES[section]
            )
            if passes:
                study.equal(rows, passes[0]["answers"][section], "Changed generation")
            answers.extend(rows)
            print(
                "checked",
                tag,
                len(answers),
                sum(x["result"]["correct"] for x in answers),
                (r.clock() - start) / 1e9,
                flush=True,
            )
        entry["answers"] = answers
        entry["validation_ns"] = r.clock() - start

    worker.generate(fixed["short"].input_ids, 4, fixed=True)
    for _ in range(check.prompt.REPS):
        for order in (("short", "code"), ("code", "short")):
            entry["runs"].append(
                {
                    k: nested_run.time_one(worker, fixed[k], entry["traces"][k])
                    for k in order
                }
            )
    return entry


@torch.inference_mode()
def run(a):
    r.setup()
    bits = a.bits
    dest = a.folder / f"model{bits}.json"
    pending = dest.with_suffix(".pending")
    a.folder.mkdir(exist_ok=True, parents=True)
    ev.check(not dest.exists() and not pending.exists(), "Choose a new folder")
    inputs = check.references(a.inputs, True, bits, scheme=a.scheme)
    refs, controls = inputs
    _, packages, nested, model, d = build.setup(
        a, check, bits, refs=refs, extra_sources=check.extra(a.scheme)
    )
    tok, work = many_run.inputs(a.root, refs[1], check.panel.INDICES)
    cases = list(holdout.questions(r.q))
    d.update(controls={k: v["verified"] for k, v in controls.items()}, passes=[])
    api, _, att, rms = packages
    row = check.item(refs[4], bits, a.scheme)
    start = r.clock()
    if a.scheme == "pair":
        mod = import_module(api.__name__ + ".pair_tables")
        banks = build.prepare(
            a.root, mod, refs[4], bits, d, pairs=unpack(refs[4], bits)
        )
    else:
        d["scheme"] = a.scheme
        book = {"grids": {str(bits): row["levels"]}, "words": {str(bits): row["words"]}}
        banks = build.prepare(
            a.root,
            nested.lane_tables,
            book,
            bits,
            d,
            walsh=a.scheme in ("walsh", "walsh128", "cross128"),
            sign128=a.scheme in check.EXPANDED,
        )
    d["prepare_ns"] = r.clock() - start
    check.lane.matrices(
        d, refs[-1], expected_sample=row["words"], sign128=a.scheme in check.EXPANDED
    )

    def measure(tag, route):
        # Set the launch policy before capturing. A replay never reselects
        # kernels and does not invoke a comparison or a reference decoder.
        gc.collect()
        torch.cuda.empty_cache()
        with (
            nested.lane_tables.single_route_tables(
                route != "canonical", down_only=route == "down"
            ),
            nested.activate(model, banks[tag], grouped=True),
            api.front.observe(graph_only=True) as calls,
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
            width = sum(t.nbytes for t in model.state_dict().values())
            ev.check(width == check.size(tag, scheme=a.scheme), "Unexpected model size")
            study.equal(
                stamp(calls),
                check.prompt.stamp(
                    check.calls(tag, grouped=False, scheme=a.scheme, route=route)
                ),
                "Wrong decode kernels",
            )
            entry = evaluate(worker, api, tok, work, cases, tag, d["passes"], a.scheme)
            entry.update(bytes=width, decode=stamp(calls))
            print("pass", tag, route, check.prompt.metrics(entry["runs"]), flush=True)
            return entry

    for tag in check.lane.order(bits):
        d["passes"].append(measure(tag, check.route_policy(tag, a.scheme)))
    if a.scheme == "cross128":
        # Reuse the same compact tensors for forward and reverse orders.
        # Hold the up path fixed in the 31-bit down-only comparison.
        d["single_route"] = []
        for variant in check.route_order(bits):
            entry = measure(f"packed{bits}", variant)
            entry["mode"] = variant
            d["single_route"].append(entry)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(
        "quality",
        check.audit(d, inputs, True, bits, scheme=a.scheme)["quality"]["bf16"],
        flush=True,
    )
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "inputs", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("--bits", type=int, choices=(2, 3), required=True)
    p.add_argument("--scheme", choices=check.SCHEMES, default="pair")
    run(p.parse_args())
