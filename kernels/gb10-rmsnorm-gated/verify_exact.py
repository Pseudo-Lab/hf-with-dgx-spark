"""Compare the ordered and checked GB10 layers with the Qwen4 eager reference."""

import argparse
import hashlib
import itertools
import json
import statistics
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import kernels
import torch

import benchmark_model as b
import quality as q

LAYERS = {"ordered": "RMSNormGatedOrdered", "checked": "RMSNormGatedExact"}


def bind(model, old, layers=LAYERS):
    old("baseline")
    norms = [
        block.linear_attn.norm
        for block in model.model.language_model.layers
        if hasattr(block, "linear_attn")
    ]
    forwards = {"baseline": [n.forward for n in norms]}
    package = kernels.get_local_kernel(b.ROOT / "build")
    for name, layer in layers.items():
        repo = kernels.LocalLayerRepository(b.ROOT / "build", layer_name=layer)
        with kernels.use_kernel_mapping({"RMSNormGated": {"cuda": repo}}):
            for norm in norms:
                kernels.kernelize(norm, mode=kernels.Mode.INFERENCE, use_fallback=False)
                if norm.forward.__func__ is not getattr(package.layers, layer).forward:
                    raise RuntimeError(f"Expected {layer}")
        forwards[name] = [n.forward for n in norms]

    def select(mode):
        for norm, fn in zip(norms, forwards[mode], strict=True):
            norm.forward = fn

    return select


class Audit:
    """Count pre-correction differences on device outside timed runs."""

    def __init__(self):
        self.module = kernels.get_local_kernel(b.ROOT / "build").exact
        self.original = self.module._checked
        self.calls = self.elements = 0
        self.mismatches = torch.zeros((), device="cuda", dtype=torch.int64)

    def observe(self, candidate, expected):
        self.calls += 1
        self.elements += candidate.numel()
        delta = candidate.view(torch.int16) != expected.view(torch.int16)
        self.mismatches.add_(torch.count_nonzero(delta))
        return self.original(candidate, expected)

    def watch(self):
        return patch.object(self.module, "_checked", self.observe)

    def results(self):
        if self.calls == 0:
            raise RuntimeError("No ordered kernel invocations detected")
        return {
            "calls": self.calls,
            "elements": self.elements,
            "different_bits_before_correction": self.mismatches.item(),
        }


def read(path):
    return json.loads(path.read_bytes())


@torch.inference_mode()
def regressions(model, tok, select, base, out):
    """First rerun the 17 MCQs and the JSON task that changed a grade."""
    data = base / "quality"
    changed = {(r["subject"], r["row"]) for r in read(data / "exam_changes.json")}
    cases = [r for r in q.questions() if r[:2] in changed]
    ids = [tok.encode(c, add_special_tokens=False)[0] for c in q.LETTERS]
    config = q.greedy(model, 1)
    config.output_scores = config.return_dict_in_generate = True
    report = {}
    for mode in ("baseline", "ordered", "checked"):
        select(mode)
        rows = []
        for subject, index, prompt, gold in cases:
            result = model.generate(**q.encode(tok, prompt), generation_config=config)
            scores = result.scores[0][0, ids].tolist()
            token = result.sequences[0, -1].item()
            rows.append(
                {
                    "subject": subject,
                    "row": index,
                    "token_id": token,
                    **q.grade_choices(scores, token, ids, gold),
                }
            )
        structured = []
        for item in read(data / "check_changes.json"):
            task, prompt, expected = list(q.exercises())[item["case"] - 1]
            ans = q.answer(model, tok, q.encode(tok, prompt), 48)
            structured.append(
                {
                    "case": item["case"],
                    "task": task,
                    "expected": expected,
                    "text": ans["text"],
                    "hash": ans["ids_sha256"],
                }
            )
        report[mode] = {"exam": rows, "json": structured}
        print(mode, "vs baseline", report[mode] == report["baseline"], file=sys.stderr)
    q.save(out / "regressions.json", report)


@torch.inference_mode()
def long_answers(
    model, tok, select, base, out, *, candidate="checked", audit_type=Audit
):
    select(candidate)
    ref = read(base / "quality/answers.json")
    report = {}
    for name, prompt in b.PROMPTS.items():
        audit = audit_type()
        with audit.watch():
            result = q.answer(model, tok, q.encode(tok, prompt), ref["limit"])
        row = {
            "matches_baseline": result == ref["cases"][name]["baseline"],
            "length_with_eos": result["length_with_eos"],
            "eos": result["eos"],
            "ids_sha256": result["ids_sha256"],
            "audit": audit.results(),
        }
        if audit.calls != 30 * result["length_with_eos"]:
            raise RuntimeError("Some gated norms did not run the candidate kernel")
        report[name] = row
        print(name, row, file=sys.stderr)
        q.save(out / "long.json", report)


def rows_from(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def score_bits(scores):
    if scores.dtype != torch.float32:
        raise RuntimeError("Expected FP32 generation scores")
    return scores.view(torch.int32)


@torch.inference_mode()
def quality(model, tok, select, base, out, *, candidate="checked", audit_type=Audit):
    """Re-score the entire previous test panel with a fresh eager pass."""
    info = base / "quality"
    letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in q.LETTERS]
    cfg = q.greedy(model, 1)
    cfg.return_dict_in_generate = cfg.output_scores = True
    audit = audit_type()
    with audit.watch(), (out / "exam.jsonl").open("w") as log:
        for i, (case, prior) in enumerate(
            zip(q.questions(), rows_from(info / "kmmlu.jsonl"), strict=True)
        ):
            subject, index, prompt, gold = case
            if (prior["subject"], prior["row"]) != (subject, index):
                raise ValueError("KMMLU sampling changed")
            inputs = q.encode(tok, prompt)
            row = {"subject": subject, "row": index}
            scores = {}
            for mode in ("baseline", candidate):
                select(mode)
                ans = model.generate(**inputs, generation_config=cfg)
                scores[mode] = ans.scores[0]
                token = ans.sequences[0, -1].item()
                options = scores[mode][0, letter_ids].tolist()
                grade = q.grade_choices(options, token, letter_ids, gold)
                row[mode] = {
                    "id": token,
                    "correct": grade["correct"],
                    "choice_correct": grade["choice_correct"],
                    "matches_prior_baseline": grade == prior["baseline"],
                }
            row["all_scores_equal"] = torch.equal(*map(score_bits, scores.values()))
            print(json.dumps(row), file=log, flush=True)
            if (i + 1) % 50 == 0:
                print("KMMLU", i + 1, file=sys.stderr)
    exam = rows_from(out / "exam.jsonl")
    if audit.calls != len(exam) * 30:
        raise RuntimeError("Unexpected number of candidate prefill layers")
    qa = {
        "audit": audit.results(),
        "cases": len(exam),
        "identical_tokens": sum(
            r["baseline"]["id"] == r[candidate]["id"] for r in exam
        ),
        "identical_vocab_scores": sum(r["all_scores_equal"] for r in exam),
    }
    for mode in ("baseline", candidate):
        qa[mode] = {
            k: sum(r[mode][k] for r in exam)
            for k in ("correct", "choice_correct", "matches_prior_baseline")
        }
    print("KMMLU summary", qa, file=sys.stderr)
    audit = audit_type()
    items = []
    tokens = 0
    with audit.watch():
        for i, (case, prior) in enumerate(
            zip(q.exercises(), rows_from(info / "checks.jsonl"), strict=True), 1
        ):
            task, prompt, expected = case
            if (task, prompt, expected) != (
                prior["task"],
                prior["prompt"],
                prior["expected"],
            ):
                raise ValueError("JSON exercise changed")
            inputs = q.encode(tok, prompt)
            row = {"case": i, "task": task}
            for mode in ("baseline", candidate):
                select(mode)
                ans = q.answer(model, tok, inputs, 48)
                if mode == candidate:
                    tokens += ans["length_with_eos"]
                grade = {
                    "text": ans["text"],
                    "eos": ans["eos"],
                    "correct": ans["eos"] and q.exact_array(ans["text"], expected),
                }
                row[mode] = {
                    **grade,
                    "matches_prior_baseline": grade == prior["baseline"],
                    "ids_sha256": ans["ids_sha256"],
                }
            items.append(row)
    if audit.calls != tokens * 30:
        raise RuntimeError("Unexpected number of candidate JSON layers")
    summary = {
        "audit": audit.results(),
        "cases": len(items),
        "tokens": tokens,
        "identical_sequences": sum(
            r["baseline"]["ids_sha256"] == r[candidate]["ids_sha256"] for r in items
        ),
    }
    for mode in ("baseline", candidate):
        summary[mode] = {
            k: sum(r[mode][k] for r in items)
            for k in ("correct", "matches_prior_baseline")
        }
    q.save(out / "structured.json", items)
    q.save(out / "quality.json", {"exam": qa, "structured": summary})
    print("JSON summary", summary, file=sys.stderr)


@torch.inference_mode()
def logits(model, tok, select, base, out):
    history = read(base / "generation.json")["cases"]
    results = {}
    package = kernels.get_local_kernel(b.ROOT / "build")
    for name, prompt in b.PROMPTS.items():
        inputs = q.encode(tok, prompt)
        config = q.greedy(model, 32)
        config.min_new_tokens = 32
        config.return_dict_in_generate = config.output_scores = True
        sample = history[name]
        ref = sample["output_token_ids"][sample["pairs"][0]["baseline"]["output"]]
        results[name] = {}
        jit = package.exact._exact_rms
        for mode in ("baseline", "ordered", "checked"):
            select(mode)
            with patch.object(jit, "run", wraps=jit.run) as launch:
                seq = model.generate(**inputs, generation_config=config)
            if launch.call_count != (0 if mode == "baseline" else 960):
                raise RuntimeError(f"Unexpected {mode} kernel launch count")
            scores = score_bits(torch.cat(seq.scores))
            if mode == "baseline":
                expected = scores
            ids = seq.sequences[0, -32:].tolist()
            results[name][mode] = {
                "launches": launch.call_count,
                "ids": ids,
                "matches_prior_baseline": ids == ref,
                "scores": scores.numel(),
                "different_scores": torch.count_nonzero(scores != expected).item(),
            }
            print(
                name,
                mode,
                launch.call_count,
                ids == ref,
                results[name][mode]["different_scores"],
                file=sys.stderr,
            )
    q.save(out / "scores.json", results)


def timing_summary(runs, modes=("baseline", "ordered", "checked")):
    result = {}
    for mode in modes:
        row = {
            k: statistics.median(r[mode][k] for r in runs)
            for k in ("ttft_ms", "decode_tok_s", "total_ms")
        }
        if mode != "baseline":
            reductions = [
                100 * (1 - r[mode]["total_ms"] / r["baseline"]["total_ms"])
                for r in runs
            ]
            row["paired_total_reduction_pct"] = statistics.median(reductions)
            row["paired_quartiles_pct"] = statistics.quantiles(
                reductions, method="inclusive"
            )
            row["faster"] = sum(x > 0 for x in reductions)
        result[mode] = row
    return result


@torch.inference_mode()
def speed(model, tok, select, base, out, *, orders=None):
    reference = read(base / "generation.json")["cases"]
    if orders is None:
        orders = list(itertools.permutations(("baseline", "ordered", "checked"))) * 2
    results = {}
    for name, prompt in b.PROMPTS.items():
        inputs = q.encode(tok, prompt)
        row = reference[name]
        expected = row["output_token_ids"][row["pairs"][0]["baseline"]["output"]]
        for mode in orders[0]:
            select(mode)
            b.generate(model, inputs, 32)
        runs = []
        for order in orders:
            sample = {"order": order}
            for mode in order:
                select(mode)
                ids, latency = b.generate(model, inputs, 32)
                sample[mode] = {**latency, "matches_prior_baseline": ids == expected}
            runs.append(sample)
            print(name, len(runs), file=sys.stderr)
        results[name] = {
            "input_tokens": inputs["input_ids"].shape[-1],
            "new_tokens": 32,
            "warmup": 1,
            "summary": timing_summary(runs, orders[0]),
            "runs": runs,
        }
        q.save(out / "timings.json", results)
        print(name, results[name]["summary"], file=sys.stderr)
    select("baseline")


def finalize(base, out):
    """Write a manifest only after all checks have run, retaining raw failures."""
    reg = read(out / "regressions.json")
    long = read(out / "long.json")
    qa = read(out / "quality.json")
    scores = read(out / "scores.json")
    timings = read(out / "timings.json")
    audits = [row["audit"] for row in (*long.values(), *qa.values())]
    checked = {k: sum(row[k] for row in audits) for k in audits[0]}
    checks = {
        "regressions": all(r == reg["baseline"] for r in reg.values()),
        "long_answers": all(
            long[n]["matches_baseline"] and long[n]["eos"] for n in b.PROMPTS
        ),
        "no_corrections": checked["different_bits_before_correction"] == 0,
        "scores": all(
            r["matches_prior_baseline"] and r["different_scores"] == 0
            for n in b.PROMPTS
            for r in scores[n].values()
        ),
        "exam": qa["exam"]["identical_vocab_scores"]
        == qa["exam"]["identical_tokens"]
        == 250,
        "structured": qa["structured"]["identical_sequences"] == 32,
        "prior_results": all(
            r[m]["matches_prior_baseline"] == r["cases"]
            for r in qa.values()
            for m in ("baseline", "checked")
        ),
        "timed_outputs": all(
            r[m]["matches_prior_baseline"]
            for n in b.PROMPTS
            for r in timings[n]["runs"]
            for m in r["order"]
        ),
    }
    meta = read(b.ROOT / "build/torch-cuda/metadata.json")
    files = [
        "generation.json",
        "quality/answers.json",
        "quality/summary.json",
        "quality/kmmlu.jsonl",
        "quality/checks.jsonl",
        "quality/exam_changes.json",
        "quality/check_changes.json",
    ]
    data = {
        "model": b.MODEL,
        "revision": b.REVISION,
        "provenance": meta["provenance"],
        "git": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=b.ROOT, text=True
        ).strip(),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": b.transformers.__version__,
        "kernels": kernels.__version__,
        "triton": b.triton.__version__,
        "batch": 1,
        "dtype": "bf16",
        "cpu_threads": torch.get_num_threads(),
        "input_hashes": {
            f: hashlib.sha256((base / f).read_bytes()).hexdigest() for f in files
        },
        "audit": checked,
        "checks": checks,
    }
    q.save(out / "summary.json", data)
    if not all(checks.values()):
        raise RuntimeError(f"Equivalence checks failed: {checks}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", type=Path, default=b.ROOT.parents[1] / "reports/qwen4-gb10/gb10-01"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base, out = args.base, args.out
    b.replay_sequences(base / "generation.json", 32)
    for name in ("layers.py", "exact.py"):
        if (b.ROOT / "torch-ext/gb10_rmsnorm_gated" / name).read_bytes() != (
            b.ROOT / "build/torch-cuda" / name
        ).read_bytes():
            raise RuntimeError(f"Rebuild the kernel after editing {name}")
    out.mkdir(parents=True, exist_ok=False)
    model, tok, old, _ = b.load_runtime()
    select = bind(model, old)
    for run in (regressions, long_answers, logits, quality, speed):
        run(model, tok, select, base, out)
    finalize(base, out)


if __name__ == "__main__":
    main()
