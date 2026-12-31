"""Check full serial BF16 traces and equal-work throughput of independent requests."""

import argparse
import gc
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accuracy
import answer_trace
import batch_check as check
import boundary
import evidence as ev
import public_suite
import record as r
import study
import summarize
import verify_weights


def workload(tok, path, native_cases):
    prompts = []
    for (tag, kind, text), prior in zip(
        public_suite.standard_inputs(path, 2), native_cases, strict=True
    ):
        x = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            return_dict=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda")
        ev.check(
            (tag, kind) == (prior["tag"], prior["kind"])
            and x.input_ids.size(1) == prior["prompt_tokens"]
            and accuracy.digest(x.input_ids[0].tolist()) == prior["ids_sha256"]
            and bool((x.attention_mask == 1).all()),
            "Public tokenization changed",
        )
        prompts.append(x)
    return prompts


def query(worker, tensors, limit, *, full, fixed):
    if len(tensors) == 1:
        timer = r.b.TokenTimer()
        tokens, saved = worker.generate(
            tensors[0], limit, fixed=fixed, output_logits=full, streamer=timer
        )
        return [tokens], [saved], [worker], timer.times[1:]
    tokens, saved = worker.generate(tensors, limit, fixed=fixed, output_logits=full)
    return tokens, saved, worker.slots, worker.arrivals


def prove(
    worker,
    width,
    inputs,
    questions,
    first,
    natural,
    traces,
    answers,
    *,
    schedule=check.groups,
):
    records = []
    expected = []
    for indices in schedule(0, width):
        expected.extend(traces[j] for j in indices)
        xs = [inputs[j].input_ids for j in indices]
        ids, mats, slots, _ = query(worker, xs, check.COUNT, full=True, fixed=True)
        for x, tokens, logits, slot in zip(xs, ids, mats, slots, strict=True):
            n = x.size(1) + check.COUNT - 1
            ev.check(
                slot.length == n == int(slot.position.item()), "Wrong request length"
            )
            state = r.cache_stamp(r.from_runner(slot, n), n)
            raw = torch.cat(logits).view(check.COUNT, ev.V).float()
            scores = raw.clone()
            scores[:, list(ev.EOS)] = -torch.inf
            trace = boundary.stats(tokens, raw, scores, x, state)
            trace["ids_sha256"] = accuracy.digest(x[0].tolist())
            records.append(trace)
    study.equal(records, expected, "fixed logits, scores, outputs and private state")
    quizzes = [None] * check.N
    for indices in schedule(1, width):
        xs = [questions[j] for j in indices]
        ids, mats, _, _ = query(worker, xs, 32, full=True, fixed=False)
        for j, tokens, logits in zip(indices, ids, mats, strict=True):
            raw = torch.cat(logits).view(len(tokens), ev.V).float()
            quizzes[j] = answer_trace.row(raw, tokens, first[j], natural[j])
            study.equal(quizzes[j], answers[j], "natural output at this slot")
        # Also test different stop lengths through ID-only screening.
        fast, _, _, _ = query(worker, xs, 32, full=False, fixed=False)
        study.equal(fast, ids, "early EOS on the greedy head")
    study.equal(quizzes, answers, "natural answers and raw logits")
    return {"full": ev.fingerprint(records), "natural": ev.fingerprint(quizzes)}


def guards(worker, xs):
    if len(xs) == 1:
        return 0
    for wrong, n in (
        (xs[:1], 7),
        (xs, True),
        (xs, 0),
        (xs, 2049),
        ([xs[0].int(), *xs[1:]], 7),
        ([torch.full_like(xs[0], ev.V), *xs[1:]], 7),
    ):
        boundary.reject(lambda wrong=wrong, n=n: worker.generate(wrong, n), ValueError)
    return 6


def timed(worker, indices, xs, expected):
    prompts = [xs[i].input_ids for i in indices]
    start = r.clock()
    ids, _, _, events = query(worker, prompts, check.COUNT, full=False, fixed=True)
    end = r.clock()
    ev.check(
        len(events) == check.COUNT and all(len(v) == check.COUNT for v in ids),
        "Unexpected generation length",
    )
    digests = [accuracy.digest(z) for z in ids]
    study.equal(
        digests, [expected[i]["output_sha256"] for i in indices], "timed outputs"
    )
    return {
        "requests": indices,
        "count": check.COUNT,
        "output_sha256": digests,
        "ttft_ms": (events[0] - start) / 1e6,
        "total_ms": (end - start) / 1e6,
        "decode_ms": (events[-1] - events[0]) / 1e6,
    }


def candidate(args, tok, result, original, prior, work, answers):
    api = kernels.get_local_kernel(ev.HERE / "build")
    att = study.experiment.kernel()
    rms = kernels.get_local_kernel(summarize.RMS / "build")
    ref = ev.read(args.out / "reference.json")
    check.audit_native(
        ref, original, check.controls(args.records, args.lowbit)[1], True
    )
    result["reference_sha256"] = ref["verified"]
    fixed = ref["fixed"]
    items = list(r.q.questions())
    xs = [r.q.encode(tok, items[i][2]).input_ids for i in check.NATURAL]
    first = [original["quality"]["kmmlu"][i] for i in check.NATURAL]
    stock = ev.read(
        args.records / ((args.lowbit or "lossless-plus") + "-answers.json")
    )["answers"]
    natural = [stock[i] for i in check.NATURAL]
    for x, f in zip(xs, first, strict=True):
        study.equal(
            accuracy.digest(x[0].tolist()), f["ids_sha256"], "natural prompt IDs"
        )
    model = (
        api.load_cache(args.root, args.private / (args.lowbit + ".safetensors"))
        if args.lowbit
        else api.load_lossless(args.root, dense="extended")
    )
    api.prepare_(model)
    result["widths"] = {}
    torch.cuda.reset_peak_memory_stats()
    with (
        torch.inference_mode(),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            screen_head=not bool(args.lowbit),
        ) as runner,
    ):
        result["head_bytes"] = (
            runner.head.index.nbytes if runner.head is not None else 0
        )
        workers = {}
        for width in check.WIDTHS:
            print("preparing", width, flush=True)
            start = r.clock()
            worker = runner if width == 1 else runner.batch(width)
            workers[width] = worker
            setup = (r.clock() - start) / 1e9
            rejected = guards(worker, [v.input_ids for v in work[:width]])
            proofs = prove(worker, width, work, xs, first, natural, fixed, answers)
            result["widths"][str(width)] = {
                **proofs,
                "setup_s": setup,
                "guards": rejected,
                "timed": [],
                "head_positions": 0,
            }
        result["peak_bytes"] = torch.cuda.max_memory_allocated()
        for i in range(check.REPS):
            # Rotate the width order across passes and vary prompt groupings.
            for width in check.WIDTHS[2 * i :] + check.WIDTHS[: 2 * i]:
                row = result["widths"][str(width)]
                prior_count = getattr(runner.head, "projected", 0)
                obs = [
                    timed(workers[width], idx, work, fixed)
                    for idx in check.groups(i, width)
                ]
                row["head_positions"] += (
                    getattr(runner.head, "projected", 0) - prior_count
                )
                row["timed"].append(obs)
                print(
                    "pass",
                    i,
                    "width",
                    width,
                    {k: round(v, 3) for k, v in check.rates(obs, width).items()},
                    flush=True,
                )
    for w in check.WIDTHS:
        if w != 1:
            boundary.reject(
                lambda w=w, item=workers[w]: item.generate(xs[:w], 1), RuntimeError
            )
    del workers, worker, runner
    gc.collect()
    torch.cuda.empty_cache()
    result["weights"] = verify_weights.verify(
        api, model, args.root, args.private, lossless=not bool(args.lowbit)
    )
    study.equal(result["weights"], prior["weights"], "verifier weights")


def run(a):
    r.setup()
    original, questions, answers = check.controls(a.records, a.lowbit)
    native = a.mode == "reference"
    dest = a.out / (a.mode + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    profile = a.lowbit or ("reference" if native else "lossless-plus")
    prior = ev.read(a.records / (profile + ".json"))
    ev.validate(prior, ev.read(a.records / "reference.json"))
    result = r.environment(
        [summarize.SOURCES.get(f, ev.HERE) / f for f in sorted(check.SOURCES)]
    )
    result.update(
        profile=profile,
        traces_sha256=ev.fingerprint(prior["traces"]),
        build={
            p.name: study.experiment.check_build(p)
            for p in (ev.HERE, summarize.ATTN, summarize.RMS)
        },
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    inputs = workload(tok, a.public, questions)
    if native:
        if a.lowbit:
            api = kernels.get_local_kernel(ev.HERE / "build")
            model = api.load_cache(a.root, a.private / (a.lowbit + ".safetensors"))
            api.prepare_(model)
            result["restored"] = verify_weights.verify(
                api, model, a.root, a.private, lossless=False
            )
            study.equal(result["restored"], prior["weights"], "restoration")
        else:
            model = r.b.load_model(a.root)
        study.equal(r.native_stamp(model, tok), prior["traces"], "serial output")
        result["fixed"] = []
        with torch.inference_mode():
            for j, x in enumerate(inputs):
                row = boundary.native(model, x, check.COUNT)
                row["ids_sha256"] = accuracy.digest(x.input_ids[0].tolist())
                result["fixed"].append(row)
                print("native", j, x.input_ids.size(1), flush=True)
    else:
        candidate(a, tok, result, original, prior, inputs, answers)
    result["verified"] = ev.fingerprint(result)
    if native:
        check.audit_native(result, original, questions, True)
    else:
        check.audit(
            result,
            ev.read(a.out / "reference.json"),
            original,
            prior,
            questions,
            answers,
            True,
        )
    r.save(dest, result)
    print("verified", a.mode)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("reference", "batch"))
    for name in ("root", "public", "records", "private", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--lowbit", choices=check.LOWBIT)
    run(cli.parse_args())
