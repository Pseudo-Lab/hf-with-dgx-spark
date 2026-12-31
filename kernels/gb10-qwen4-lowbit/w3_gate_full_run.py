"""Compare one fixed W3 gate with split SiLU on two prose prompts and held-out JSON."""

import argparse
from collections import Counter
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path

import basalt_speed_run as common
import evidence as ev
import narrow_experts_check as narrow
import study
import vector_draft_run as vectors
import w3_gate_full_check as check
import w3_gate_trace_run as replay


def capture(api, runner, mode):
    target = import_module(api.__name__ + ".target")
    f = api.front
    table = dict(runner.blocks)
    trace = {}
    policy = check.trace.MODES[mode]
    with (
        f.narrow_experts(),
        f._gated_experts(policy[0], warps=policy[1]) if policy else nullcontext(),
    ):
        for n in narrow.WIDTHS:
            with f.observe(graph_only=True) as hits:
                block = target.Block(runner, n, runner.predictor.taps)
            trace[str(n)] = dict(Counter(vectors.hits(hits)))
            study.equal(trace[str(n)], check.trace.expected(mode), "Wrong W3 graph")
            runner._preflight(block)
            table[n] = block
    return table, trace


def compare(api, att, runner, tensors, tok, d, mtp):
    plan = runner.w3_prefill_plan()
    graphs = {}
    candidate = d["config"]["gate"]
    reference = mtp["proof"]
    events = mtp["verified_cases"][narrow.REPLAY]
    for mode in ("split", candidate):
        graphs[mode], log = capture(api, runner, mode)
        proofs = {}
        seen = {}
        with vectors.select(runner, graphs[mode]):
            for key, inputs in tensors.items():
                with common.session(api, att, runner, plan, narrow.REPLAY) as calls:
                    proof = common.proof(runner, inputs, key, tok)
                study.equal(proof, reference[key], "Changed logits, tokens or cache")
                proofs[key] = proof
                seen[key] = common.history(runner, narrow.REPLAY, proof["tokens"]) | {
                    "proof": ev.fingerprint(proof),
                    "mixer": dict(calls),
                }
                study.equal(seen[key], events[key], "Changed verification trace")
                print("exact", mode, key, proof["tokens"], flush=True)
        d["checks"][mode] = {"capture": log, "events": seen, "proof": proofs}
    for pair, mode, key in check.schedule(candidate):
        with (
            vectors.select(runner, graphs[mode]),
            common.session(api, att, runner, plan, narrow.REPLAY) as calls,
        ):
            row = common.timed(runner, tensors[key], reference[key], key)
        row.update(
            mode=mode,
            case=key,
            pair=pair,
            mixer=dict(calls),
            **common.history(runner, narrow.REPLAY, reference[key]["tokens"]),
        )
        rates = narrow.equal(row, key, reference[key], events[key])
        d["runs"].append(row)
        print("sample", pair, mode, key, rates["wall_tps"], flush=True)


def run(a):
    config = check.selection(a.inputs, True)
    print("policy", config["gate"], flush=True)

    def evaluate(api, att, runner, tensors, tok, d, mtp):
        d.update(config=config, checks={}, runs=[])
        compare(api, att, runner, tensors, tok, d, mtp)

    pending, target, _ = replay.evaluate(a, check.CASES, check.SOURCE, evaluate)
    info = check.audit(ev.read(pending), a.inputs, True)
    print(info["times"]["all"], flush=True)
    pending.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "private", "inputs", "fixtures", "folder"):
        p.add_argument(arg, type=Path)
    run(p.parse_args())
