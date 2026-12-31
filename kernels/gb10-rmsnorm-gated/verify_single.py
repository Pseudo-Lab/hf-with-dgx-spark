"""Compare one-pass gated RMSNorm with unmodified Qwen4 and the two earlier modes."""

import argparse
import hashlib
import statistics
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import kernels
import torch

import benchmark_model as b
import quality as q
import verify_exact as v

LAYERS = {**v.LAYERS, "single": "RMSNormGatedGB10"}
MODES = ("baseline", *LAYERS)


class SingleAudit:
    """Count optimized launches without retaining tensors or recomputing outputs."""

    def __init__(self):
        self.api = kernels.get_local_kernel(b.ROOT / "build").single
        self.calls = self.elements = 0

    @contextmanager
    def watch(self):
        launch = self.api._launch

        def observe(plan, x, gate, weight):
            result = launch(plan, x, gate, weight)
            self.calls += 1
            self.elements += result.numel()
            return result

        def reject(*args):
            raise RuntimeError("Unexpected reference call after initialization")

        with (
            patch.object(self.api, "_reference", reject),
            patch.object(self.api, "_launch", observe),
        ):
            yield

    def results(self):
        return {"calls": self.calls, "elements": self.elements, "reference_calls": 0}


@torch.inference_mode()
def prepare(model, old):
    select = v.bind(model, old, LAYERS)
    api = kernels.get_local_kernel(b.ROOT / "build").single
    if api._plan(torch.device("cuda", 0)) is None:
        raise RuntimeError("GB10 specialization unavailable")
    return select


class LayerTrace:
    """Compare two independent generations without feeding recorded data to either."""

    def __init__(self):
        self.records = []
        self.differences = torch.zeros((), device="cuda", dtype=torch.int64)
        self.calls = 0

    def record(self, layer, args, output):
        if output.dtype != torch.bfloat16:
            raise RuntimeError("Expected BF16 norm output")
        self.records.append((layer, output.view(torch.int16).clone()))

    def compare(self, layer, args, output):
        original_layer, ref = self.records[self.calls]
        if (
            layer is not original_layer
            or output.shape != ref.shape
            or output.dtype != torch.bfloat16
        ):
            raise RuntimeError("Gated norm order, shape or dtype changed")
        self.differences.add_(torch.count_nonzero(output.view(torch.int16) != ref))
        self.calls += 1


@torch.inference_mode()
def scores(model, tok, select, base, out):
    history = v.read(base / "generation.json")["cases"]
    results = {}
    for name, prompt in b.PROMPTS.items():
        inputs = q.encode(tok, prompt)
        cfg = q.greedy(model, 32)
        cfg.min_new_tokens = 32
        cfg.return_dict_in_generate = cfg.output_scores = True
        row = history[name]
        prior = row["output_token_ids"][row["pairs"][0]["baseline"]["output"]]
        results[name] = {}
        trace = LayerTrace()
        for mode in ("baseline", "single"):
            audit = SingleAudit()
            select(mode)
            with audit.watch(), ExitStack() as stack:
                for block in model.model.language_model.layers:
                    if hasattr(block, "linear_attn"):
                        hook = trace.record if mode == "baseline" else trace.compare
                        handle = block.linear_attn.norm.register_forward_hook(hook)
                        stack.callback(handle.remove)
                seq = model.generate(**inputs, generation_config=cfg)
            if audit.calls != (0 if mode == "baseline" else 960):
                raise RuntimeError(f"Unexpected {mode} invocation count")
            bits = v.score_bits(torch.cat(seq.scores))
            if mode == "baseline":
                expected = bits
            ids = seq.sequences[0, -32:].tolist()
            results[name][mode] = {
                "audit": audit.results(),
                "ids": ids,
                "matches_prior_baseline": ids == prior,
                "scores": bits.numel(),
                "different_scores": torch.count_nonzero(bits != expected).item(),
            }
            print(
                name,
                mode,
                audit.calls,
                ids == prior,
                results[name][mode]["different_scores"],
                file=sys.stderr,
            )
        elements = sum(ref.numel() for _, ref in trace.records)
        if (
            len(trace.records) != trace.calls
            or trace.calls != 960
            or results[name]["single"]["audit"]["elements"] != elements
        ):
            raise RuntimeError("Incomplete paired layer trace")
        results[name]["single"].update(
            compared_elements=elements, different_elements=trace.differences.item()
        )
        q.save(out / "scores.json", results)


def orders():
    # Four-period Williams design. Every mode occupies each position three
    # times and immediately follows each other mode three times per prompt.
    return [tuple(MODES[(j + i) % 4] for j in (0, 1, 3, 2)) for i in range(4)] * 3


def paired(runs, mode):
    changes = [100 * (1 - r["single"]["total_ms"] / r[mode]["total_ms"]) for r in runs]
    return {
        "median_reduction_pct": statistics.median(changes),
        "quartiles_pct": statistics.quantiles(changes, method="inclusive"),
        "faster": sum(x > 0 for x in changes),
        "pairs": len(changes),
    }


def finalize(base, out):
    qa = v.read(out / "quality.json")
    scores_by_prompt = v.read(out / "scores.json")
    long = v.read(out / "long.json")
    timings = v.read(out / "timings.json")
    audits = [r["audit"] for r in (*long.values(), *qa.values())]
    audits.extend(r["single"]["audit"] for r in scores_by_prompt.values())
    audit = {k: sum(d[k] for d in audits) for k in audits[0]}
    checks = {
        "no_warm_reference": audit["reference_calls"] == 0,
        "long_answers": all(
            long[n]["matches_baseline"] and long[n]["eos"] for n in b.PROMPTS
        ),
        "layer_bits": all(
            scores_by_prompt[n]["single"]["different_elements"] == 0 for n in b.PROMPTS
        ),
        "scores": all(
            r["matches_prior_baseline"] and r["different_scores"] == 0
            for n in b.PROMPTS
            for r in scores_by_prompt[n].values()
        ),
        "exam": qa["exam"]["identical_vocab_scores"]
        == qa["exam"]["identical_tokens"]
        == 250,
        "structured": qa["structured"]["identical_sequences"] == 32,
        "prior_results": all(
            r[m]["matches_prior_baseline"] == r["cases"]
            for r in qa.values()
            for m in ("baseline", "single")
        ),
        "timed_outputs": all(
            r[m]["matches_prior_baseline"]
            for n in b.PROMPTS
            for r in timings[n]["runs"]
            for m in MODES
        ),
        "order": all(
            [tuple(r["order"]) for r in timings[n]["runs"]] == orders()
            for n in b.PROMPTS
        ),
    }
    files = [
        "generation.json",
        "quality/answers.json",
        "quality/kmmlu.jsonl",
        "quality/checks.jsonl",
    ]
    meta = v.read(b.ROOT / "build/torch-cuda/metadata.json")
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
        "single_vs": {
            n: {m: paired(timings[n]["runs"], m) for m in MODES if m != "single"}
            for n in b.PROMPTS
        },
        "audit": audit,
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
    opts = parser.parse_args()
    base, out = opts.base, opts.out
    b.replay_sequences(base / "generation.json", 32)
    for name in ("layers.py", "single.py", "exact.py"):
        if (b.ROOT / "torch-ext/gb10_rmsnorm_gated" / name).read_bytes() != (
            b.ROOT / "build/torch-cuda" / name
        ).read_bytes():
            raise RuntimeError(f"Rebuild the kernel after editing {name}")
    out.mkdir(parents=True, exist_ok=False)
    model, tok, old, _ = b.load_runtime()
    args = (model, tok, prepare(model, old), base, out)
    v.speed(*args, orders=orders())
    scores(*args)
    for run in (v.quality, v.long_answers):
        run(*args, candidate="single", audit_type=SingleAudit)
    finalize(base, out)


if __name__ == "__main__":
    main()
