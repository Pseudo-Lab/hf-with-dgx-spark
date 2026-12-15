"""Measure a single full-model GB10 stream. Keep oracle work out of inference.

Run 'plain' first. On the same weights, any draft must reproduce the plain
output IDs, unprocessed and processed logits, and every live cache element.
Hashes include signed zero. No tolerance, string similarity or overlap test.
"""

import argparse
import gc
import hashlib
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accuracy
import answer_trace
import boundary
import evidence as ev
import grading
import limits_check
import public_local
import public_suite
import quick_suite
import record as r
import study
import verify_weights
import wiki_trace


def release():
    gc.collect()
    torch.cuda.empty_cache()


def declare(api):
    data = study.environment(api)
    rms = study.experiment.RMS
    data["build"][rms.name] = study.experiment.check_build(rms)
    for module in (
        answer_trace,
        boundary,
        ev,
        grading,
        limits_check,
        public_local,
        public_suite,
        quick_suite,
        wiki_trace,
    ):
        file = Path(module.__file__)
        data["sources"][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    data["sources"]["accelerated.py"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    return data


def coverage(runner, depth, count):
    # 'accepted' counts only matched proposals. Every block also emits a
    # correction, a bonus token or a terminal EOS, selected by the target.
    a = runner.accepted
    histogram = [a.count(i) for i in range(depth + 1)]
    singles = count - 1 - len(a) - sum(a)
    if sum(histogram) != len(a) or not (
        0 <= singles and (not depth or singles <= depth)
    ):
        raise ValueError("Unaccounted decoded tokens")
    result = {"matched": histogram, "single_steps": singles}
    if depth:
        # Number of proposals actually sent to the target crossed with
        # the number accepted before the first correction or bonus.
        checked = runner.checked
        pairs = list(zip(checked, a, strict=True))
        if any(not 0 <= hit <= k <= depth or k < 1 for k, hit in pairs):
            raise ValueError("Unaccounted proposal width")
        result["checked"] = [
            [k, hit, pairs.count((k, hit))] for k, hit in sorted(set(pairs))
        ]
        drafted = getattr(runner, "drafted", None)
        if drafted is not None:
            cost = list(zip(checked, drafted, strict=True))
            result["drafted"] = [
                [k, n, cost.count((k, n))] for k, n in sorted(set(cost))
            ]
    return result


def generate(runner, x):
    ids, values = runner.generate(x.input_ids, 32, output_logits=True)
    return ids, torch.cat(values).reshape(len(ids), -1).float()


def audit_cases(call, expected):
    rows = []
    for i, (size, count) in enumerate(limits_check.CASES):
        row = call(boundary.inputs(size, i), count)
        if expected is not None:
            study.equal(row, expected[i], f"limits {size}/{count}")
        rows.append(row)
    study.equal(rows[0], rows[-1], "reset")
    print("limits", len(rows), flush=True)
    return rows


def public(runner, depth, tok, source, expected):
    for i in (1, 2):
        public_local.measure(
            runner, tok, f"[request krew-w{i}]\nCount from one to fifty.", 128
        )
    results = []
    for tag, kind, text in public_suite.standard_inputs(source, 2):
        sample = public_local.measure(runner, tok, text, 512)
        sample.update(tag=tag, kind=kind)
        if expected is not None:
            reference = expected[len(results)]
            for key in (
                "ids_sha256",
                "input_sha256",
                "tag",
                "kind",
                "prompt_tokens",
                "output_tokens",
                "output_sha256",
                "stop",
            ):
                study.equal(sample[key], reference[key], f"public {tag} {key}")
        sample.update(coverage(runner, depth, sample["output_tokens"]))
        results.append(sample)
        print(
            tag,
            kind,
            sample["output_tokens"],
            round(sample["decode_tok_s"], 2),
            flush=True,
        )
    return {
        "source": public_suite.SOURCE,
        "sha256": public_suite.BENCH_SHA,
        "samples": results,
    }


def new_model(api, a, control, data):
    t = r.clock()
    if a.profile == "lossless-plus":
        model = api.load_lossless(a.root, dense="extended")
    elif a.cache:
        model = api.load_cache(a.root, a.private / (a.profile + ".safetensors"))
    else:
        model = api.load_quantized(a.root, **control["options"])
    data["load_s"] = (r.clock() - t) / 1e9
    t = r.clock()
    api.prepare_(model)
    data["prepare_s"] = (r.clock() - t) / 1e9
    data["load_peak"] = torch.cuda.max_memory_allocated()
    data["model_bytes"] = sum(x.nbytes for x in model.state_dict().values())
    study.equal(data["model_bytes"], control["model_bytes"], "weight storage")
    print("loaded", a.profile, data["model_bytes"], flush=True)
    return model


def verify_replay(runner, tok, expected):
    # Force an early EOS followed by unrelated tokens. Replay must return
    # exactly these IDs, computing logits at the corresponding prefixes.
    forced = [
        248044,
        235,
        1000,
        1,
        123,
        125,
        241,
        10,
        248046,
        232,
        244,
        1,
        0,
        301,
        43,
        2,
    ]
    x = r.inputs(tok)["short"]
    ids, values = runner.generate(
        x.input_ids, len(forced), fixed=True, output_logits=True, replay=forced
    )
    study.equal(ids, forced, "teacher-forced tokens")
    n = x.input_ids.size(1) + len(ids) - 1
    row = {
        "output": ids,
        "logits_sha256": accuracy.checksum(torch.cat(values)),
        "cache": r.cache_stamp(r.from_runner(runner, n), n),
    }
    if expected is not None:
        study.equal(row, expected, "forced EOS / rollback")
    return row


@torch.inference_mode()
def execute(api, model, tok, a, data, control, natural, expected, pub, corpus):
    depth = data["depth"]
    t = r.clock()
    if a.mode.startswith("df"):
        draft = api.load_dflash(
            a.root, a.dflash_root, depth=depth, adaptive=a.mode == "dfauto"
        )
        data["draft_sha256"] = api.parallel.DIGEST
        data["draft_revision"] = api.parallel.REVISION
    else:
        draft = api.load_mtp(a.root, depth=depth) if depth else None
    data["draft_s"] = (r.clock() - t) / 1e9
    data["draft_bytes"] = 0 if draft is None else draft.nbytes
    print("proposal", data["mode"], data["draft_bytes"], flush=True)
    t = r.clock()
    with api.decoder(
        model,
        study.experiment.kernel(),
        rms=kernels.get_local_kernel(study.experiment.RMS / "build"),
        router=True,
        accelerated=True,
        draft=draft,
    ) as runner:
        data["capture_s"] = (r.clock() - t) / 1e9
        print("captured", data["capture_s"], flush=True)
        traces = r.runner_stamp(runner, tok)
        study.equal(traces, control["traces"], "128-step traces")
        data["traces_sha256"] = ev.fingerprint(traces)

        def timed(x, n, replay):
            ids, sample = r.stream_runner(runner, x, n, replay)
            sample.update(coverage(runner, depth, len(ids)))
            return ids, sample

        data["timing"] = r.timings(tok, timed, traces)
        data["forced"] = verify_replay(runner, tok, expected.get("forced"))
        data["rejected"] = boundary.guards(runner)
        scores = r.runner_quality(runner, tok)
        study.equal(scores, control["quality"], "greedy logits")
        data["quality_sha256"] = ev.fingerprint(scores)
        answers = answer_trace.measure(
            tok, lambda x: generate(runner, x), control, natural
        )
        if "answers" in expected:
            study.equal(answers, expected["answers"], "full KMMLU generations")
        data["answers"] = answers
        data["cases"] = audit_cases(
            lambda x, n: boundary.candidate(runner, x, n), expected.get("cases")
        )
        data["public"] = public(runner, depth, tok, a.public, pub)
        data["quick"] = quick_suite.run(runner, tok, a.quick, depth, coverage)
        quick_suite.compare(data["quick"], expected.get("quick", data["quick"]))
        if depth == 0:
            torch.cuda.empty_cache()
            data["wiki"] = wiki_trace.measure(model, tok, control, a.private, corpus)
            print("corpus", len(data["wiki"]), flush=True)
    boundary.reject(
        lambda: runner.generate(boundary.inputs(1, 1)["input_ids"], 1), RuntimeError
    )
    data["rejected"] += 1


def confirm(api, model, tok, a, data, control, natural):
    # The independent restoration destroys the packed network at this point.
    # No native or reference forward call is part of a timed measurement.
    exact = a.profile == "lossless-plus"
    data["weights"] = verify_weights.verify(
        api, model, a.root, a.private, lossless=exact
    )
    study.equal(data["weights"], control["weights"], "packed payload")
    print("weights", data["weights"], flush=True)
    if not exact:
        with torch.inference_mode():
            actual = answer_trace.measure(
                tok, lambda x: r.native(model, x, 32), control, natural
            )
            study.equal(actual, data["answers"], "eager KMMLU generations")
            audit_cases(lambda x, n: boundary.native(model, x, n), data["cases"])
            torch.cuda.empty_cache()
            wiki_trace.measure(model, tok, control, a.private, data["wiki"])
    data["wiki_sha256"] = ev.fingerprint(data["wiki"])


def run(a):
    r.setup()
    exact = a.profile == "lossless-plus"
    if exact and a.cache:
        raise ValueError("Use the original checkpoint for lossless measurements")
    folder = a.out / a.profile
    destination = folder / (a.mode + ".json")
    if destination.exists():
        raise ValueError(f"Existing result {destination}. Use a new output directory.")
    baseline = ev.read(a.records / "reference.json")
    control = ev.read(a.records / (a.profile + ".json"))
    natural = ev.read(a.records / (a.profile + "-answers.json"))
    ev.validate(control, baseline)
    ev.continuations(
        natural, control, ev.read(a.records / "lossless-plus-answers.json")
    )
    study.equal(control["profile"], a.profile, "selected target")
    api = kernels.get_local_kernel(r.HERE / "build")
    data = declare(api)
    for k in data.keys() & control.keys() - {"sources", "build"}:
        study.equal(data[k], control[k], k)
    data.update(
        profile=a.profile,
        mode=a.mode,
        depth=0 if a.mode == "plain" else 7 if a.mode == "dfauto" else int(a.mode[-1]),
        cache=a.cache,
        reference="original" if exact else "eager-restored",
        control_sha256=ev.fingerprint(control),
        natural_sha256=ev.fingerprint(natural),
    )
    expected = {}
    pub = corpus = None
    if a.mode != "plain":
        ref = ev.read(folder / "plain.json")
        study.equal(
            ref["verified"],
            ev.fingerprint({k: v for k, v in ref.items() if k != "verified"}),
            "plain",
        )
        for k in ("profile", "control_sha256", "natural_sha256", "build", "sources"):
            study.equal(data[k], ref[k], k)
        data.update(plain_sha256=ref["verified"], wiki_sha256=ref["wiki_sha256"])
        expected = ref
        pub = ref["public"]["samples"]
    else:
        if exact:
            expected["answers"] = ev.read(a.audit / "answer-traces/reference.json")[
                "traces"
            ]
            expected["cases"] = ev.read(a.audit / "boundary/reference.json")["cases"]
            corpus = ev.read(a.audit / "wiki-traces/reference.json")["blocks"]
        earlier = a.audit / ("public-" + a.profile + ".json")
        if earlier.exists():
            old = ev.read(earlier)
            study.equal(old["profile"], a.profile, "public baseline")
            pub = old["public"]["samples"]
            data["earlier_public_sha256"] = ev.fingerprint(old["public"])
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    stage = destination.with_suffix(".candidate")
    if a.resume and a.mode != "plain":
        raise ValueError("Only the offline plain-weight audit can be resumed")
    if stage.exists() and not a.resume:
        raise ValueError("Use --resume for the interrupted weight audit")
    if a.resume:
        candidate = ev.read(stage)
        study.equal(
            candidate.pop("pending"), ev.fingerprint(candidate), "candidate digest"
        )
        for key, value in data.items():
            study.equal(value, candidate[key], key)
        model = new_model(api, a, control, {})
        data = candidate
    else:
        model = new_model(api, a, control, data)
        release()
        execute(api, model, tok, a, data, control, natural, expected, pub, corpus)
        if a.mode == "plain":
            r.save(stage, dict(data, pending=ev.fingerprint(data)))
    release()
    if a.mode == "plain":
        confirm(api, model, tok, a, data, control, natural)
    data["verified"] = ev.fingerprint(data)
    r.save(destination, data)
    if stage.exists():
        stage.unlink()
    print("verified", a.profile, a.mode, data["verified"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("profile", choices=["lossless-plus", *study.MIXED])
    cli.add_argument(
        "mode",
        choices=[
            "plain",
            "dfauto",
            "mtp1",
            "mtp2",
            "mtp3",
            *[f"df{n}" for n in range(1, 8)],
        ],
    )
    cli.add_argument("--quick", required=True, type=Path)
    cli.add_argument("--dflash-root", type=Path)
    for name in ("records", "private", "audit", "public", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--cache", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if args.mode.startswith("df") != (args.dflash_root is not None):
        cli.error("--dflash-root PATH is required only in parallel draft mode")
    run(args)
