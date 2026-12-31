"""Alternate the prefill implementation before the identical W3 MTP7 verifier."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import cohort_run
import context_run as context
import dash_run as bench
import evidence as ev
import logit_stream
import record as r
import retrieval_check
import search_check
import staged_context_check as check
import study

ctx, peer = check.ctx, check.peer


def four(worker, lanes, i, ref):
    first = None
    replay = worker.proposer.replay

    def start_decode(take):
        nonlocal first
        if first is None:
            first = r.clock()
        return replay(take)

    with patch.object(worker.proposer, "replay", start_decode):
        torch.cuda.synchronize()
        begin = r.clock()
        ids, empty = worker.generate_queue(lanes, peer.LIMIT)
        torch.cuda.synchronize()
        end = r.clock()
    ev.check(
        empty == [[] for _ in lanes]
        and len(ids) == 4
        and first is not None
        and all(len(row) == ref["tokens"] for row in ids),
        "Missing timed generations",
    )
    stamps = [
        ev.fingerprint(context.checked_cache(s, peer.LENGTHS[i] + ref["tokens"] - 1))
        for s in worker.slots
    ]
    return {
        "first_ns": first - begin,
        "total_ns": end - begin,
        "outputs": [accuracy.digest(x) for x in ids],
        "caches": stamps,
        "commits": cohort_run.encode(worker),
        "index": i,
        "width": 4,
        "tokens": ref["tokens"],
    }


def trial(d, model, api, runner, prompts, width):
    worker = (
        runner
        if width == 1
        else runner.concurrent_mtp(width, shared_qo=True, shared_routes=True)
    )
    cases = tuple(prompts)
    lanes = {i: [p.input_ids.clone() for _ in range(width)] for i, p in prompts.items()}
    gold = dict(zip(cases, d["proof"], strict=True))
    group = {"width": width, "rounds": []}
    plan = runner.w3_prefill_plan()
    ev.check(plan.nbytes == check.packed.COLUMN_BYTES, "Changed column storage")
    for k, mode in enumerate(check.ORDER):
        runs = []
        arm = {"mode": mode, "runs": runs, "verified": None}
        with api.front._staged_prefill(plan if mode == "staged" else None):
            if k < 2:
                arm["verified"] = []
                for i in cases:
                    with api.front.observe() as hits:
                        if width == 1:
                            rows = [
                                bench.proof(
                                    model, worker, prompts[i], peer.LIMIT, False
                                )
                            ]
                        else:
                            rows, _ = logit_stream.proof(worker, lanes[i], peer.LIMIT)
                    study.equal(rows, [gold[i]] * width, "Changed W3 proof")
                    names = (
                        {"routed", "extended_w3"}
                        | check.packed.OPS[check.base.W3]
                        | check.packed.STAGED_OPS
                    )
                    counts = dict(Counter(z for z in hits if z in names))
                    check.paths(counts, i, width, mode)
                    arm["verified"].append(
                        {
                            "index": i,
                            "proof": [ev.fingerprint(y) for y in rows],
                            "calls": counts,
                        }
                    )
                    print("exact", i, width, mode, counts, flush=True)
            for i in cases if k < 2 else cases[::-1]:
                if width == 1:
                    row = bench.timed(worker, prompts[i], peer.LIMIT, "series", gold[i])
                    row.update(index=i, width=1)
                else:
                    row = four(worker, lanes[i], i, gold[i])
                rates = check.timing(row, i, gold[i], width)
                runs.append(row)
                print(
                    "sample",
                    i,
                    width,
                    mode,
                    round(rates["ttft_s"], 4),
                    round(rates["wall_tps"], 2),
                    flush=True,
                )
        group["rounds"].append(arm)
    return group


@torch.inference_mode()
def run(a):
    r.setup()
    a.git = True
    a.profile = check.base.W3
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / (a.band + ".json")
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Use fresh results")
    _, ctrl, sha = check.base.identity(a, a.profile)
    path = a.private / (a.profile + ".safetensors")
    study.equal(study.file_hash(path), sha, "Unexpected W3 cache")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts, meta = context.render(a, tok)
    stock = peer.audit(ev.read(a.peer))
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    cfg = check.config(a.band)
    d.update(
        config=cfg,
        prompts=meta,
        groups={},
        stock=peer.digest(stock),
        capacity=cfg["capacity"],
        target=ev.fingerprint(ctrl["traces"]),
        cache=sha,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    torch.cuda.reset_peak_memory_stats()
    packages = bench.modules()
    api, binary, att, rms = packages
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    d["proof"] = context.direct(a, d, model, packages, prompts, tok)
    accelerated.release()
    for width in check.WIDTHS[a.band]:
        proposal = api.load_mtp(
            a.root,
            depth=7,
            adaptive=True,
            binary=binary,
            projection_bits=tuple(cfg["bits"]),
            **(cfg["draft"] if width == 1 else {}),
        )
        with api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=cfg["capacity"],
            retain_prefill=True,
            draft=proposal,
            **cfg["settings"],
        ) as runner:
            if width == 1:
                runner.enable_suffix(wide=True, series=True)
            study.equal(
                ev.fingerprint(r.runner_stamp(runner, tok)),
                d["target"],
                "Different startup",
            )
            group = trial(d, model, api, runner, prompts, width)
            check.contrast(group, a.band, width, d["proof"], stock)
            d["groups"][str(width)] = group
        del runner, proposal
        accelerated.release()
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    summary = check.audit(ev.read(pending), a, a.band)
    print(a.band, summary["verified"], flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--band", choices=ctx.BANDS, required=True)
    check.options(p)
    run(p.parse_args())
