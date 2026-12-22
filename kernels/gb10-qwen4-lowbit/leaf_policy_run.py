"""Time verified siblings on one stream after checking each complete answer."""

import argparse
import io
import sys
from contextlib import contextmanager, redirect_stdout
from importlib import import_module
from pathlib import Path

import torch

import basalt_speed_run as base
import cycle_width_run as cycle
import evidence as ev
import generate
import leaf_policy_check as check
import record as r
import retrieval_check
import search_check
import study


@contextmanager
def original(predictor, saved):
    # Disable the second-shortlist choice and switch the draft back to its
    # original captured graphs. Buffers for both graph families stay live.
    names = ("graphs", "predictions", "probability", "alternate", "secondary")
    before = tuple(getattr(predictor, k) for k in names)
    try:
        for name, value in zip(names, saved, strict=True):
            setattr(predictor, name, value)
        yield
    finally:
        for name, value in zip(names, before, strict=True):
            setattr(predictor, name, value)


def experiment(runner, tok, raw, gold, d):
    api = import_module(type(runner).__module__.rsplit(".", 1)[0])
    leaves = import_module(api.__name__ + ".leaves")
    p = runner.predictor
    ev.check(
        runner.head is None
        and p.width == 1024
        and p.compact_graphs
        and len(p.graphs) == 23
        and getattr(p, "alternate", None) is None,
        "Wrong target or draft",
    )
    saved = (p.graphs, p.predictions, p.probability, None, None)
    items = {k: torch.tensor([raw[k]], device=runner.device) for k in check.CASES}

    def capture(name, blocks, hits):
        d["capture"][name] = {
            "joint_ple": hits.count("sibling_ple"),
            "early_grams": hits.count("early_grams"),
            "stream_retries": [v._retried_ple_stream for v in blocks.values()],
            "widths": [v.width for v in blocks.values()],
            "buffered": [bool(v.buffered) for v in blocks.values()],
            "draft_graphs": len(p.graphs),
        }

    def path():
        return {
            "trace": cycle.trace(runner),
            "events": [list(e) for e in runner.branch_events],
        }

    # Each prepare call preflights all rejection depths, both leaves and
    # their complete live state. Preserve only the first target blocks.
    with (
        api.front.observe(graph_only=True) as hits,
        leaves.prepare(runner, check.STEMS["snapshot"], joint_ple=True) as materialized,
    ):
        capture("snapshot", materialized, hits)
    with (
        api.front.observe(graph_only=True) as hits,
        leaves.prepare(
            runner, check.STEMS["bank"], joint_ple=True, deferred=True
        ) as buffered,
    ):
        capture("bank", buffered, hits)
        check.verify_capture(d["capture"], d["mode"])

        def policy(k):
            if k == "chain":
                return original(p, saved)
            return leaves.activate(
                runner,
                materialized if k == "snapshot" else buffered,
                check.STEMS[k],
                minimum=check.MINIMUM,
            )

        for arm in check.ARMS:
            with policy(arm):
                for k, ids in items.items():
                    proof = base.proof(runner, ids, k, tok)
                    study.equal(proof, gold["proof"][k], "Full greedy proof changed")
                    d["proof"].setdefault(arm, {})[k] = proof
                    traced = path()
                    d["paths"].setdefault(k, {})[arm] = traced
                    stats = check.plan(traced, proof["tokens"], arm, k)
                    print("exact", k, arm, stats, file=sys.stderr, flush=True)

        for k, arm in check.order():
            with policy(arm):
                row = base.timed(runner, items[k], gold["proof"][k], k)
                trace = path()
                study.equal(trace, d["paths"][k][arm], "Different branch choices")
                d["timings"].append(
                    row | {"arm": arm, "key": k, "route": ev.fingerprint(trace)}
                )
                print(
                    k,
                    arm,
                    round(gold["proof"][k]["tokens"] * 1e9 / row["total_ns"], 3),
                    file=sys.stderr,
                    flush=True,
                )
    ev.check(
        p.graphs is saved[0] and p.alternate is None and runner._branches is None,
        "Draft not restored",
    )


def run(a):
    r.setup()
    a.folder.mkdir(parents=True, exist_ok=True)
    dst = a.folder / (a.mode + ".json")
    pending = dst.with_suffix(".pending")
    ev.check(
        not dst.exists()
        and not pending.exists()
        and (a.mode == "bf16") == (a.cached is None),
        "Use an empty path and the matching profile",
    )
    raw = check.data.tokens(a.fixtures)
    anchor = check.wide.anchor(a.inputs, a.mode)
    args = check.wide.command(a.mode, "wide")
    data = r.named_environment(
        {k: retrieval_check.source(k) for k in sorted(check.SOURCES)}
    )
    data.update(
        mode=a.mode,
        source=study.file_hash(a.cached) if a.cached else None,
        fixtures=check.data.manifest(raw),
        reference=anchor["verified"],
        command=args,
        minimum=check.MINIMUM,
        stems={k: list(v) for k, v in check.STEMS.items()},
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        modules={f: study.file_hash(ev.ROOT / f) for f in check.FILES},
        capture={},
        proof={},
        paths={},
        timings=[],
    )
    ev.check(
        data["fixtures"] == anchor["fixtures"]
        and data["source"] == anchor.get("source"),
        "Different fixture",
    )

    def after(runner, tok, inputs):
        ev.check(
            len(inputs) == 1 and inputs[0].flatten().tolist() == raw["conv"],
            "Unexpected CLI input",
        )
        experiment(runner, tok, raw, anchor, data)

    sys.argv = [
        "generate.py",
        str(a.root),
        *args,
        *(["--cached", str(a.cached)] if a.cached else []),
        "--prompt-ids",
        "--max-new-tokens",
        "32",
        ",".join(map(str, raw["conv"])),
    ]
    torch.cuda.reset_peak_memory_stats()
    with redirect_stdout(io.StringIO()):
        generate.main(after_requests=after)
    data.update(
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )
    data["verified"] = ev.fingerprint(data)
    r.save(pending, data)
    print(check.audit(ev.read(pending), a.inputs, a.mode, True)["rates"]["all"])
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cached", "inputs", "fixtures", "folder"):
        p.add_argument("--" + key, type=Path, required=key != "cached")
    p.add_argument("mode", choices=check.MODES)
    run(p.parse_args())
