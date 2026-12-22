"""Run one frozen Qwen4 arm per fresh process on a new KMMLU subject split."""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import accuracy
import compact_mtp_run
import dash_run
import evidence as ev
import grading
import lane_model_run as build
import mix23_model_run
import new_subjects as sample
import public_original
import record as r
import retrieval_check
import search_check
import study
import subject_check as check
import torch
from transformers import AutoTokenizer


def inputs(root, plan):
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    ev.check(sample.select(tok) == plan, "Different inputs before loading")
    ev.check(
        [tok.encode(c, add_special_tokens=False) for c in "ABCD"]
        == [[i] for i in range(32, 36)],
        "Different choice tokens",
    )
    work = []
    for (_, s, i, text, gold), expected in zip(
        sample.cases(), plan["items"], strict=True
    ):
        x = r.q.encode(tok, text)
        stamp = [s, i, x.input_ids.size(1), accuracy.digest(x.input_ids[0].tolist())]
        study.equal(stamp, expected, "Different chat template or order")
        work.append((x, gold))
    return tok, work


def proof(tok, model, worker, x, gold, *, native):
    count = x.input_ids.size(1)
    if native:
        ids, raw, scores, cache = r.native(model, x, sample.LIMIT, inspect=True)
        ev.check(
            torch.equal(raw.view(torch.int32), scores.view(torch.int32)),
            "Unexpected logits processor",
        )
        state = r.cached(cache)
    else:
        ids, logits = worker.generate(x.input_ids, sample.LIMIT, output_logits=True)
        n = count + len(ids) - 1
        ev.check(
            n == worker.length == int(worker.position.item()), "Incorrect commit length"
        )
        raw = torch.cat(logits).view(len(ids), ev.V).float()
        state = r.from_runner(worker, n)
    ev.check(
        raw.shape == (len(ids), ev.V)
        and torch.isfinite(raw).all()
        and raw.argmax(-1).tolist() == ids,
        "Invalid greedy result",
    )
    scores = raw[0, 32:36].tolist()
    choice = r.q.grade_choices(scores, ids[0], list(range(32, 36)), gold)
    letter = grading.leading(tok.decode(ids, skip_special_tokens=True))
    return {
        "input": accuracy.digest(x.input_ids[0].tolist()),
        "output": accuracy.digest(ids),
        "logits": accuracy.checksum(raw),
        "cache": r.cache_stamp(state, count + len(ids) - 1),
        "tokens": len(ids),
        "eos": ids[-1] in accuracy.EOS,
        "letters": scores,
        "letter": letter,
        "correct": letter == gold,
        "first": choice["token"],
        "first_correct": choice["correct"],
        "choice": choice["choice"],
        "choice_correct": choice["choice_correct"],
    }


def timed(worker, x, native):
    timer = r.b.TokenTimer()
    stamp = accuracy.digest(x.input_ids[0].tolist())
    start = r.clock()
    ids, scores = worker.generate(x.input_ids, sample.LIMIT, streamer=timer)
    stop = r.clock()
    ev.check(
        not scores and len(timer.times) == len(ids) + 1,
        "Expected streamed token IDs only",
    )
    if not native:
        ev.check(
            worker.length == x.input_ids.size(1) + len(ids) - 1, "Wrong final length"
        )
    return {
        "input": stamp,
        "output": accuracy.digest(ids),
        "tokens": len(ids),
        "eos": ids[-1] in accuracy.EOS,
        "first": timer.times[1] - start,
        "last": timer.times[-1] - start,
        "total": stop - start,
    }


def target(a, stack, cfg):
    arm = a.arm
    if arm in ("reference", "lossless"):
        d = r.named_environment(
            {n: retrieval_check.source(n) for n in sorted(check.SOURCES)}
        )
        d.update(
            build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS}
        )
        d.update(anchor=None, model_bytes=None, decode={})
        if arm == "reference":
            model = r.b.load_model(a.root)
            return d, model, public_original.Original(model)
        packages = dash_run.modules()
        api = packages[0]
        model = api.load_lossless(
            a.root, dense="extended", rust_pack=True, mapped_grams=True
        )
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        prior = check.anchor(a.inputs, arm)
        if arm == "parity":
            refs, _ = check.parity.references(a.inputs, True, 3, scheme="sign128")
            _, packages, nested, model, d = build.setup(a, check, 3, refs=refs)
            row = check.parity.item(refs[4], 3, "sign128")
            levels = {"grids": {"3": row["levels"]}, "words": {"3": row["words"]}}
            start = r.clock()
            banks = build.prepare(
                a.root,
                nested.lane_tables,
                levels,
                3,
                d,
                compact_only=True,
                sign128=True,
            )
            d["prepare_ns"] = r.clock() - start
        else:
            context = check.packet.references(a.inputs, True)
            _, packages, nested, model, d = build.setup(a, check, 2, refs=context[0])
            mix23_model_run.embedding(packages[0], model, a.root, context[5], 2, d)
            banks = mix23_model_run.encode(
                a.root, nested, context, "packet2", d, spec=check.packet
            )
        tag = check.tag(arm)
        study.equal(
            check.payload(d, arm), check.payload(prior, arm), "Expert encoding changed"
        )
        stack.enter_context(nested.lane_tables.single_route_tables(cfg["single_table"]))
        stack.enter_context(nested.activate(model, banks[tag], grouped=True))
        d.update(
            anchor=prior["verified"],
            model_bytes=sum(x.nbytes for x in model.state_dict().values()),
        )
        del banks

    api, binary, att, rms = packages
    draft = api.load_mtp(
        a.root,
        depth=cfg["depth"],
        adaptive=True,
        binary=binary,
        projection_bits=tuple(cfg["projection"]),
        **cfg["draft"],
    )
    layout = compact_mtp_run.projection(draft, cfg["draft"]["ko_prefix"])
    study.equal(layout, cfg["layout"], "Wrong draft or vocabulary layout")
    observed = {
        "wide_suffix": draft.wide_suffix,
        "rust_shortlist": draft.rust_shortlist,
        "ko_prefix": layout["prefix"],
        "thresholds": list(draft.thresholds) if draft.thresholds is not None else None,
    }
    study.equal(observed, cfg["draft"], "Different proposal policy")
    with api.front.observe(graph_only=True) as hits:
        worker = stack.enter_context(
            api.decoder(
                model,
                att,
                rms=rms,
                router=True,
                accelerated=True,
                capacity=sample.CAPACITY,
                draft=draft,
                retain_prefill=True,
                **cfg["settings"],
            )
        )
    worker.enable_suffix(**cfg["suffix"])
    ev.check(worker.head is None, "Expected full vocabulary")
    d["decode"] = dict(
        Counter(k for k in hits if k.startswith(("sign128_", "radix84_")))
    )
    print("graphs", d["decode"], flush=True)
    study.equal(d["decode"], check.expected_graphs(arm), "Wrong capture calls")
    return d, model, worker


@torch.inference_mode()
def run(a):
    r.setup()
    arm = a.arm
    native = arm == "reference"
    cfg = check.policy(arm)
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / (arm + ".json")
    pending = dest.with_suffix(".pending")
    ev.check(not dest.exists() and not pending.exists(), "Choose a fresh output")
    plan = ev.read(sample.PLAN)
    items = sample.validate(plan)
    tok, work = inputs(a.root, plan)
    reference = None if native else ev.read(a.folder / "reference.json")
    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        d, model, worker = target(a, stack, cfg)
        d.update(route=arm, selection=sample.DIGEST, settings=cfg, proof=[], timed=[])
        print("prepared", arm, torch.cuda.memory_allocated(), flush=True)
        for i, (x, gold) in enumerate(work):
            row = proof(tok, model, worker, x, gold, native=native)
            if reference is not None:
                check.paired([reference["proof"][i]], [row], lossless=arm == "lossless")
            d["proof"].append(row)
            if (i + 1) % 100 == 0:
                print("proof", arm, i + 1, flush=True)
        for x in r.inputs(tok).values():
            worker.generate(x.input_ids, sample.LIMIT, streamer=r.b.TokenTimer())
        for i, (x, gold) in enumerate(work):
            t = timed(worker, x, native)
            check.validate_row(d["proof"][i], t, items[i], gold)
            d["timed"].append(t)
            if (i + 1) % 100 == 0:
                print(
                    "timed",
                    arm,
                    i + 1,
                    round(sum(z["total"] for z in d["timed"]) / 1e9, 2),
                    flush=True,
                )
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    check.audit(ev.read(pending), a.inputs, arm, items, True, gold=[z[1] for z in work])
    pending.rename(dest)
    print("validated", arm, len(work), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("--arm", required=True, choices=sample.ARMS)
    run(p.parse_args())
