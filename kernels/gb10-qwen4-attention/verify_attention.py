"""Full Qwen4 comparisons. All timing runs are free of inspection hooks."""

import argparse
import hashlib
import itertools
import json
import statistics
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from experiment import BASE, RMS, as_bits, check_build, environment, kernel, save, setup

# isort: split
# experiment adds the sibling with the existing loader and scoring code.
import benchmark_model as b
import quality as q
import verify_exact as previous
import verify_single as single

LINEAR = frozenset(("conv", "prefill", "recurrent"))
INDEXED = frozenset(("qsa", "rope", "sdpa"))
ATTENTION = LINEAR | INDEXED
MODES = {
    "baseline": frozenset(),
    "single": frozenset(),
    "linear": LINEAR,
    "indexed": INDEXED,
    "attention": ATTENTION,
    "mix": ATTENTION | {"residual", "gates"},
    "suite": ATTENTION | {"residual", "gates", "experts"},
}
MODES["graph"] = MODES["suite"]


def balanced_orders():
    """Even Williams design, twice. Each treatment follows every other equally."""
    names = tuple(MODES)
    row = (0, 1, 7, 2, 6, 3, 5, 4)
    orders = [
        tuple(names[(i + j) % len(names)] for i in row) for j in range(len(names))
    ]
    return orders + [order[::-1] for order in orders]


class Select:
    def __init__(self, model, old):
        self.stack = ExitStack()
        self.model = model
        self.norm = single.prepare(model, old)
        self.mode = None
        self("baseline")

    def __call__(self, mode):
        if self.mode == mode:
            return
        self.stack.close()
        self.norm("baseline" if mode == "baseline" else "single")
        if MODES[mode]:
            self.stack.enter_context(
                kernel().optimize(self.model, MODES[mode], graphs=mode == "graph")
            )
        self.mode = mode


class Audit(single.SingleAudit):
    """Count actual launches and prohibit further synthetic checks after setup."""

    def __init__(self):
        super().__init__()
        self.counts = Counter()

    def counter(self, fn, label):
        def observe(*args, **kwargs):
            self.counts[label] += 1
            if label == "recurrent" and kwargs.get("coefficients") is not None:
                self.counts["verified_decay"] += 1
            return fn(*args, **kwargs)

        return observe

    @contextmanager
    def watch(self):
        from importlib import import_module

        api = kernel().integration
        checks = import_module(api.__package__ + ".checks")
        targets = (
            (api.conv, "_run", "causal_prefill"),
            (api.conv, "_update", "causal_step"),
            (api.delta, "_recurrent", "recurrent"),
            (api.prefill, "_chunk", "chunk"),
            (api.norm, "_rotary", "norm_rope"),
            (api.norm, "_norm", "group_norm"),
            (api.qsa, "_compress", "compress"),
            (api.qsa, "_select", "select"),
            (api.qsa, "_selection_mask", "mask"),
            (api.gates, "_combine", "mix"),
            (api.gates._gate, "run", "attention_gate"),
            (api.sdpa, "_decode", "sdpa"),
            (api.experts, "_project", "expert_projection"),
            (torch.cuda.CUDAGraph, "replay", "replay"),
        )
        with super().watch(), ExitStack() as stack:
            stack.enter_context(
                patch.object(
                    checks,
                    "_check",
                    side_effect=AssertionError("unexpected calibration"),
                )
            )
            stack.enter_context(
                patch.object(
                    api.step.decay,
                    "_make",
                    side_effect=AssertionError("unexpected coefficient rebuild"),
                )
            )
            for module, name, label in targets:
                stack.enter_context(
                    patch.object(
                        module, name, self.counter(getattr(module, name), label)
                    )
                )
            yield

    def results(self):
        return {**super().results(), "optimized_calls": dict(self.counts)}


class Trace:
    """Save raw reference tensors. No recorded value enters candidate inference."""

    def __init__(self):
        self.records = {}
        self.deltas = defaultdict(
            lambda: torch.zeros((), device="cuda", dtype=torch.int64)
        )
        self.calls = Counter()
        self.elements = Counter()
        self.dtypes = {}

    def observe(self, mode, i, key, t):
        idx = (i, key, self.calls[i, key])
        self.calls[i, key] += 1
        bits = as_bits(t)
        if mode == "baseline":
            # Offload large prefill snapshots so the reference does not
            # compete with the model's temporary CUDA allocations.
            self.records[idx] = bits.cpu() if bits.numel() >= 1 << 21 else bits.clone()
            self.dtypes[key] = str(t.dtype)
        else:
            ref = self.records[idx].to(bits.device)
            if (
                bits.shape != ref.shape
                or bits.dtype != ref.dtype
                or self.dtypes[key] != str(t.dtype)
            ):
                raise RuntimeError(f"Shape or dtype drift at {idx}")
            self.deltas[key].add_(torch.count_nonzero(bits != ref))
        self.elements[key] += t.numel()

    def hook(self, mode, i, kind):
        def observe(layer, args, kwargs, output):
            def record(key, value):
                self.observe(mode, i, key, value)

            if kind == "linear":
                cache = kwargs["cache"]
                record("linear_out", output)
                record("conv_state", cache.get_conv_state(i))
                record("recurrent_state", cache.get_recurrent_state(i))
            elif kind == "full":
                cache = kwargs["cache"]
                kv = cache.layers[i]
                record("full_out", output[0])
                record("key", kv.keys)
                record("value", kv.values)
                record("compressed_key", kv.compressed_states["indexer"])
                record("tail", cache.get_compression_tail(i))
            elif kind == "router":
                record("expert_weight", output[1])
                record("expert_id", output[2])
            elif kind == "mix":
                record("mixed_hidden", output[0])
                record("injection_weight", output[2])
            else:
                record(kind, output)

        return observe

    @contextmanager
    def watch(self, model, mode):
        self.calls.clear()
        self.elements.clear()
        self.deltas.clear()
        with ExitStack() as stack:

            def install(module, index, name):
                handle = module.register_forward_hook(
                    self.hook(mode, index, name), with_kwargs=True
                )
                stack.callback(handle.remove)

            for i, block in enumerate(model.model.language_model.layers):
                if hasattr(block, "linear_attn"):
                    install(block.linear_attn, i, "linear")
                    install(block.linear_attn.norm, i, "rms_gated")
                else:
                    install(block.self_attn, i, "full")
                    install(block.self_attn.indexer, i, "selected_position")
                for mix in (block.attn_hyper_connection, block.mlp_hyper_connection):
                    install(mix, i, "mix")
                if block.ple is not None:
                    install(block.ple, i, "ple")
                if mode != "graph":
                    # Inner hooks would intentionally disable graph replay.
                    install(block.mlp.gate, i, "router")
                install(block.mlp, i, "mlp")
                install(block, i, "decoder")
            yield

    def results(self, mode, steps):
        expected = {
            "linear_out": 30,
            "conv_state": 30,
            "recurrent_state": 30,
            "full_out": 10,
            "key": 10,
            "value": 10,
            "compressed_key": 10,
            "tail": 10,
            "selected_position": 10,
            "mixed_hidden": 80,
            "injection_weight": 80,
            "rms_gated": 30,
            "ple": 1,
            "mlp": 40,
            "decoder": 40,
        }
        if mode != "graph":
            expected.update(expert_weight=40, expert_id=40)
        count = Counter()
        for (_, key), n in self.calls.items():
            count[key] += n
        if count != {k: steps * v for k, v in expected.items()}:
            raise RuntimeError(f"Incomplete trace {count}")
        return {
            key: {
                "dtype": self.dtypes[key],
                "tensors": count[key],
                "elements": self.elements[key],
                "different_elements": self.deltas[key].item(),
            }
            for key in expected
        }


def traced_generation(model, select, inputs, steps, expected, name):
    cfg = q.greedy(model, steps)
    cfg.min_new_tokens = steps
    cfg.return_dict_in_generate = cfg.output_scores = cfg.output_logits = True
    trace = Trace()
    results = {}
    for mode in ("baseline", "attention", "suite", "graph"):
        select(mode)
        audit = Audit()
        with trace.watch(model, mode), audit.watch():
            ans = model.generate(**inputs, generation_config=cfg)
        scores = previous.score_bits(torch.cat(ans.scores))
        logits = previous.score_bits(torch.cat(ans.logits))
        ids = ans.sequences[0, -steps:].tolist()
        if mode == "baseline":
            if expected is not None and ids != expected:
                raise RuntimeError("Historical baseline changed")
            ref_scores, ref_logits, ref_ids = scores, logits, ids
        tensors = trace.results(mode, steps)
        row = {
            "ids": ids,
            "matches_baseline": ids == ref_ids,
            "fp32_scores": scores.numel(),
            "different_scores": torch.count_nonzero(scores != ref_scores).item(),
            "fp32_logits": logits.numel(),
            "different_logits": torch.count_nonzero(logits != ref_logits).item(),
            "trace": tensors,
            "audit": audit.results(),
        }
        if mode != "baseline":
            counts = audit.counts
            needed = {
                "chunk": 30,
                "causal_prefill": 30,
                "causal_step": 30 * (steps - 1),
                "recurrent": 30 * (steps - 1),
                "verified_decay": 30 * (steps - 1),
                "norm_rope": 40 * steps,
                "select": 10 * steps,
                "mask": 10 * steps,
                "compress": 10 * steps,
                "sdpa": 10 * (steps - 1),
            }
            if mode == "suite":
                needed.update(
                    expert_projection=80 * (steps - 1),
                    mix=81 * steps,
                    attention_gate=10 * steps,
                    group_norm=84 * steps,
                )
            if mode == "graph":
                needed.update(replay=120 * (steps - 1))
            if audit.calls != 30 * steps or any(
                counts[k] != n for k, n in needed.items()
            ):
                raise RuntimeError(
                    f"{name} {mode} missing launches {audit.results()} expected {needed}"
                )
        elif audit.calls or audit.counts:
            raise RuntimeError("Optimized operator present in baseline")
        print(
            name,
            mode,
            "scores",
            row["different_scores"],
            "logits",
            row["different_logits"],
            "trace",
            {
                k: v["different_elements"]
                for k, v in tensors.items()
                if v["different_elements"]
            },
            flush=True,
        )
        if (
            not row["matches_baseline"]
            or row["different_logits"]
            or row["different_scores"]
            or any(x["different_elements"] for x in tensors.values())
        ):
            raise RuntimeError(f"Different output in {name} {mode}")
        results[mode] = row
        del ans
    select("baseline")
    return {
        "input_tokens": inputs["input_ids"].size(-1),
        "new_tokens": steps,
        "compared_to_historical_ids": expected is not None,
        "runs": results,
    }


def traces(model, tok, select, out):
    report = {}
    prior = previous.read(BASE / "generation.json")["cases"]
    for name, prompt in b.PROMPTS.items():
        row = prior[name]
        ids = row["output_token_ids"][row["pairs"][0]["baseline"]["output"]]
        report[name] = traced_generation(
            model, select, q.encode(tok, prompt), 32, ids, name
        )
        save(out / "trace.json", report)
        torch.cuda.empty_cache()
    # Query 2052 is the first position with more than 512 complete groups.
    inputs = q.encode(tok, b.PROMPTS["code"] * 3)
    inputs = {k: t[:, :2047].contiguous() for k, t in inputs.items()}
    report["boundary"] = traced_generation(model, select, inputs, 9, None, "boundary")
    save(out / "trace.json", report)


def wide(model, tok, select, out):
    # Exercise the tiled SDPA path after a real 8K prefill.
    inputs = q.encode(tok, b.PROMPTS["code"] * 12)
    inputs = {k: t[:, :8192].contiguous() for k, t in inputs.items()}
    if inputs["input_ids"].size(-1) != 8192:
        raise RuntimeError("Short long-context probe")
    result = traced_generation(model, select, inputs, 9, None, "wide")
    save(out / "wide.json", result)


def sampled(model, tok, select, out):
    prompts = (
        ("제주에서 비가 오는 날에 어울리는 반나절 일정을 두 가지 제안해 줘.", 0, 741),
        (
            "Write a Python generator that returns every third Fibonacci number.",
            7,
            2026,
        ),
        ("7, 13, 23, 37 다음 수를 구하고 그 규칙을 한국어로 설명해 줘.", 11, 1907),
    )
    rows = []
    for prompt, padding, seed in prompts:
        inputs = q.encode(tok, prompt)
        if padding:
            inputs = {
                k: torch.nn.functional.pad(
                    t, (padding, 0), value=tok.pad_token_id if k == "input_ids" else 0
                )
                for k, t in inputs.items()
            }
        cfg = q.greedy(model, 32)
        cfg.min_new_tokens = 32
        cfg.do_sample = True
        cfg.temperature = 0.7
        cfg.top_p = 0.9
        cfg.top_k = 40
        cfg.return_dict_in_generate = cfg.output_scores = cfg.output_logits = True
        row = {
            "prompt": prompt,
            "input_tokens": inputs["input_ids"].size(1),
            "left_padding": padding,
            "seed": seed,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "top_k": cfg.top_k,
            "runs": {},
        }
        for mode in ("baseline", "suite", "graph"):
            select(mode)
            audit = Audit()
            with torch.random.fork_rng(devices=[0]), audit.watch():
                torch.manual_seed(seed)
                seq = model.generate(**inputs, generation_config=cfg)
                rng = torch.cuda.get_rng_state()
            ids = seq.sequences[0, -32:].tolist()
            scores = previous.score_bits(torch.cat(seq.scores))
            logits = previous.score_bits(torch.cat(seq.logits))
            if mode == "baseline":
                ref_ids, ref_scores, ref_logits, ref_rng = ids, scores, logits, rng
            result = {
                "ids": ids,
                "matches_baseline": ids == ref_ids,
                "matches_rng": torch.equal(rng, ref_rng),
                "fp32_scores": scores.numel(),
                "fp32_logits": logits.numel(),
                "different_scores": torch.count_nonzero(scores != ref_scores).item(),
                "different_logits": torch.count_nonzero(logits != ref_logits).item(),
                "audit": audit.results(),
            }
            if (
                not result["matches_baseline"]
                or not result["matches_rng"]
                or result["different_logits"]
                or result["different_scores"]
            ):
                raise RuntimeError(f"Sampled output changed for {seed} in {mode}")
            row["runs"][mode] = result
            print("sample", seed, mode, "ok", flush=True)
        rows.append(row)
        save(out / "samples.json", rows)
    select("baseline")


def sustained(model, tok, select, out):
    count = 128
    result = {}
    orders = list(itertools.permutations(("baseline", "suite", "graph")))
    for name, prompt in b.PROMPTS.items():
        inputs = q.encode(tok, prompt)
        runs = []
        for mode in orders[0]:
            select(mode)
            ids, _ = b.generate(model, inputs, count)
            if mode == "baseline":
                expected = ids
            if ids != expected:
                raise RuntimeError("Sustained warmup changed output")
        for order in orders:
            row = {"order": order}
            for mode in order:
                select(mode)
                ids, t = b.generate(model, inputs, count)
                row[mode] = {**t, "matches_baseline": ids == expected}
                if ids != expected:
                    raise RuntimeError("Sustained timing changed output")
            runs.append(row)
            print("sustained", name, len(runs), flush=True)
        result[name] = {
            "input_tokens": inputs["input_ids"].size(1),
            "new_tokens": count,
            "warmup": 1,
            "ids": expected,
            "runs": runs,
            "summary": previous.timing_summary(runs, orders[0]),
        }
        save(out / "sustained.json", result)
    select("baseline")


def long_scores(model, tok, select, out):
    history = previous.read(BASE / "quality/answers.json")
    report = {}
    for name, prompt in b.PROMPTS.items():
        inputs = q.encode(tok, prompt)
        cfg = q.greedy(model, history["limit"])
        cfg.return_dict_in_generate = cfg.output_logits = True
        report[name] = {}
        for mode in ("baseline", "suite", "graph"):
            select(mode)
            audit = Audit()
            with audit.watch():
                ans = model.generate(**inputs, generation_config=cfg)
            ids = ans.sequences[0, inputs["input_ids"].size(-1) :].tolist()
            answer = {
                "length_with_eos": len(ids),
                "eos": ids[-1] in cfg.eos_token_id,
                "prefix_ids": ids[:32],
                "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                "text": tok.decode(ids, skip_special_tokens=True),
            }
            if answer != history["cases"][name]["baseline"] or len(ans.logits) != len(
                ids
            ):
                raise RuntimeError(f"Long answer changed {mode} {name}")
            if mode == "baseline":
                reference = []
                expected = ids
            if ids != expected:
                raise RuntimeError("Long answer token mismatch")
            # Retain the baseline in bounded host chunks, never pass it to generate.
            different = 0
            total = 0
            digest = hashlib.sha256()
            for j in range(0, len(ids), 32):
                bits = previous.score_bits(torch.cat(ans.logits[j : j + 32])).cpu()
                digest.update(bits.numpy().data)
                total += bits.numel()
                if mode == "baseline":
                    reference.append(bits)
                else:
                    different += torch.count_nonzero(bits != reference[j // 32]).item()
            report[name][mode] = {
                "length_with_eos": len(ids),
                "eos": answer["eos"],
                "ids_sha256": answer["ids_sha256"],
                "matches_historical_answer": True,
                "fp32_logits": total,
                "different_logits": different,
                "logits_sha256": digest.hexdigest(),
                "audit": audit.results(),
            }
            del ans
            save(out / "long.json", report)
            print("long", name, mode, len(ids), different, audit.results(), flush=True)
            if different or audit.calls != (0 if mode == "baseline" else 30 * len(ids)):
                raise RuntimeError("Long answer logit or layer mismatch")
        del reference
        torch.cuda.empty_cache()
    select("baseline")


def measure_setup(model, tok, select, out):
    inp = q.encode(tok, b.PROMPTS["short"])
    report = {}
    for mode in ("suite", "graph"):
        samples = []
        for _ in range(6):
            select("baseline")
            torch.cuda.synchronize()
            start = perf_counter()
            select(mode)
            torch.cuda.synchronize()
            samples.append((perf_counter() - start) * 1e3)
            b.generate(model, inp, 2)
        report[mode] = {
            "warm_median_ms": statistics.median(samples[1:]),
            "samples_ms": samples,
        }
    select("baseline")
    save(out / "setup.json", report)


def speed(model, tok, select, out):
    previous.speed(model, tok, select, BASE, out, orders=balanced_orders())


def quality(model, tok, select, out):
    previous.quality(model, tok, select, BASE, out, candidate="suite", audit_type=Audit)


STAGES = {
    "trace": traces,
    "wide": wide,
    "sample": sampled,
    "setup": measure_setup,
    "speed": speed,
    "sustained": sustained,
    "quality": quality,
    "long": long_scores,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stages", nargs="+", choices=list(STAGES), default=list(STAGES)
    )
    args = parser.parse_args()
    out = args.output
    with torch.inference_mode():
        setup(out)
    model, tok, original, count = b.load_runtime()
    with torch.inference_mode():
        select = Select(model, original)
        try:
            # Prepare fixed coefficients even for an isolated --stages quality run.
            # First-use latency is measured separately with a new model.
            decay = kernel().integration.step.decay
            prepared = sum(
                decay.coefficients(layer.linear_attn) is not None
                for layer in model.model.language_model.layers
                if hasattr(layer, "linear_attn")
            )
            if prepared != 30:
                raise RuntimeError("Expected 30 independently verified decay tables")
            config = environment()
            config.update(
                decay_layers=prepared,
                single=check_build(RMS),
                seed=42,
                norms=count,
                batch=1,
                dtype="bf16",
                attention="sdpa",
                cache="dynamic",
                modes={k: sorted(v) for k, v in MODES.items()},
                stages=args.stages,
                cpu_threads=torch.get_num_threads(),
            )
            save(out / "model.json", config)
            for stage in args.stages:
                print("Running", stage, flush=True)
                select("baseline")
                STAGES[stage](model, tok, select, out)
                select("baseline")
                torch.cuda.empty_cache()
        finally:
            select("baseline")


if __name__ == "__main__":
    main()
