"""Localize gated RMSNorm differences on fixed Qwen4 token histories."""

import json
import sys
from collections import Counter
from contextlib import ExitStack
from functools import partial

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

import benchmark_model as b
from quality import LETTERS, encode, greedy, questions, save

MODES = (
    "baseline",
    "repeat",
    "triton",
    "mean_only",
    "norm_only",
    "gate_only",
    "fixed_routers",
)


@triton.jit
def _parts(X, G, Mean, Inv, Sigmoid, rows, eps, BLOCK_M: tl.constexpr):
    # Mirror op.py and export the intermediate FP32 values for interventions.
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    col = tl.arange(0, 128)
    idx = row[:, None] * 128 + col[None, :]
    valid = row[:, None] < rows
    x = tl.load(X + idx, mask=valid, other=0.0).to(tl.float32)
    gate = tl.load(G + idx, mask=valid, other=0.0).to(tl.float32)
    mean = tl.sum(x * x, axis=1) * (1.0 / 128)
    tl.store(Mean + row, mean, mask=row < rows)
    tl.store(Inv + row, tl.rsqrt(mean + eps), mask=row < rows)
    tl.store(Sigmoid + idx, tl.sigmoid(gate), mask=valid)


def parts(x, gate, eps):
    if not (x.is_contiguous() and gate.is_contiguous() and x.shape[1:] == (128,)):
        raise ValueError("Expected contiguous 128-channel heads")
    rows = x.shape[0]
    block = 1 if rows < 256 else 8
    mean = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    inv = torch.empty_like(mean)
    sig = torch.empty_like(x, dtype=torch.float32)
    _parts[(triton.cdiv(rows, block),)](
        x, gate, mean, inv, sig, rows, eps, BLOCK_M=block, num_warps=block
    )
    return mean, inv, sig


def scale(x, inv, weight):
    return (x.float() * inv).to(x.dtype) * weight


def apply_gate(weighted, sig):
    return (weighted * sig).to(weighted.dtype)


def intervene(mode, layer, args, _output):
    x, gate = args
    eps = layer.variance_epsilon
    mean, inv, sig = parts(x, gate, eps)
    if mode == "gate_only":
        inv = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    else:
        sig = gate.float().sigmoid()
        if mode == "mean_only":
            inv = torch.rsqrt(mean + eps)
    return apply_gate(scale(x, inv, layer.weight), sig)


class LocalErrors:
    """Compare both implementations on each identical baseline activation."""

    def __init__(self):
        self.counts = Counter()
        self.by_layer = Counter()
        self.first = None
        self.maximum = 0.0
        self.fused = b.kernels.get_local_kernel(b.ROOT / "build").rms_norm_gated

    def observe(self, index, layer, args, expected):
        x, gate = args
        eps = layer.variance_epsilon
        actual = self.fused(x, gate, layer.weight, eps, layer.activation)
        tm, ti, ts = parts(x, gate, eps)
        pm = x.float().square().mean(-1, keepdim=True)
        pi = torch.rsqrt(pm + eps)
        ps = gate.float().sigmoid()
        pw, tw = (scale(x, inv, layer.weight) for inv in (pi, ti))
        if not torch.equal(apply_gate(pw, ps), expected):
            raise RuntimeError("PyTorch decomposition mismatch")
        if not torch.equal(apply_gate(tw, ts), actual):
            raise RuntimeError("Triton decomposition mismatch")
        different = actual != expected
        count = different.sum().item()
        self.counts.update(
            calls=1,
            rows=x.shape[0],
            elements=x.numel(),
            mean_rows=(tm != pm).sum().item(),
            inv_rows=(ti != pi).sum().item(),
            rsqrt_rows_same_mean=(ti != torch.rsqrt(tm + eps)).sum().item(),
            sigmoid_elements=(ts != ps).sum().item(),
            weighted_elements=(tw != pw).sum().item(),
            norm_only_elements=(apply_gate(tw, ps) != expected).sum().item(),
            gate_only_elements=(apply_gate(pw, ts) != expected).sum().item(),
            output_elements=count,
        )
        if count:
            self.by_layer[index] += count
            self.maximum = max(
                self.maximum, (actual.float() - expected.float()).abs().max().item()
            )
            if self.first is None:
                row, c = different.nonzero()[0].tolist()
                self.first = {
                    "layer": index,
                    "step": (self.counts["calls"] - 1) // 30 + 1,
                    "token_in_call": row // 32,
                    "head": row % 32,
                    "channel": c,
                    "x": x[row, c].item(),
                    "weight": layer.weight[c].item(),
                    "mean": [a[row].item() for a in (pm, tm)],
                    "inv": [a[row].item() for a in (pi, ti)],
                    "weighted": [a[row, c].item() for a in (pw, tw)],
                    "sigmoid": [a[row, c].item() for a in (ps, ts)],
                    "output": [a[row, c].item() for a in (expected, actual)],
                }

    def report(self):
        return {
            "counts": self.counts,
            "by_layer": self.by_layer,
            "first": self.first,
            "max_abs": self.maximum,
        }


class RouterTrace:
    def __init__(self):
        self.reference = {}
        self.by_layer = Counter()
        self.changed = Counter()
        self.total = Counter()

    def compare(self, mode, layer, module, args, output):
        logits, weights, ids = output
        step = self.steps[layer]
        self.steps[layer] += 1
        if mode == "baseline":
            self.reference[layer, step] = (weights.clone(), ids.clone())
            return
        ref_w, ref_ids = self.reference[layer, step]
        if mode == "fixed_routers":
            return logits, ref_w, ref_ids
        changed = (ids.sort(-1).values != ref_ids.sort(-1).values).any(-1)
        key = "prefill" if step == 0 else "decode"
        self.total[key] += changed.numel()
        count = changed.sum().item()
        self.changed[key] += count
        if count:
            self.by_layer[layer] += count

    def report(self):
        return {"changed": self.changed, "total": self.total, "by_layer": self.by_layer}


class RecordScores(b.ReplayTokens):
    def __init__(self, prompt_length, ids):
        super().__init__(prompt_length, ids)
        self.scores = []

    def __call__(self, input_ids, scores):
        self.scores.append(scores.clone())
        return super().__call__(input_ids, scores)


def run(mode, model, inputs, select, ids, errors, router):
    select("triton" if mode in ("triton", "fixed_routers") else "baseline")
    layers = model.model.language_model.layers
    router.steps = Counter()
    with ExitStack() as hooks:
        for i, block in enumerate(layers):
            if mode in ("baseline", "triton", "fixed_routers"):
                hook = partial(router.compare, mode, i)
                hooks.enter_context(block.mlp.gate.register_forward_hook(hook))
            if hasattr(block, "linear_attn"):
                norm = block.linear_attn.norm
                if mode == "baseline":
                    hooks.enter_context(
                        norm.register_forward_hook(partial(errors.observe, i))
                    )
                elif mode in ("norm_only", "mean_only", "gate_only"):
                    hooks.enter_context(
                        norm.register_forward_hook(partial(intervene, mode))
                    )
        config = greedy(model, len(ids))
        config.min_new_tokens = len(ids)
        length = inputs["input_ids"].shape[1]
        trace = RecordScores(length, ids)
        seq = model.generate(
            **inputs, generation_config=config, logits_processor=[trace]
        )
        if seq[0, length:].tolist() != ids or len(trace.scores) != len(ids):
            raise RuntimeError("Replay failed")
        if router.steps and [router.steps[i] for i in range(40)] != [len(ids)] * 40:
            raise RuntimeError("Router instrumentation incomplete")
        return torch.cat(trace.scores)


def score_report(scores, tokenizer):
    base, fused = scores["baseline"], scores["triton"]
    choices = {name: s.argmax(-1) for name, s in scores.items()}
    differences = {}
    for name, s in scores.items():
        if (
            not torch.equal(torch.isfinite(s), torch.isfinite(base))
            or not torch.isfinite(s.max(-1).values).all()
        ):
            raise RuntimeError("Non-finite scores or inconsistent token masks")
        delta = (s - base).masked_fill(~torch.isfinite(base), 0)
        differences[name] = {
            "flips": (choices[name] != choices["baseline"])
            .nonzero()
            .flatten()
            .add(1)
            .tolist(),
            "exact_scores_vs_baseline": torch.equal(s, base),
            "exact_scores_vs_triton": torch.equal(s, fused),
            "max_abs_vs_baseline": delta.abs().max().item(),
        }
    positions = []
    for step in differences["triton"]["flips"]:
        i = step - 1
        candidates = [choices[mode][i].item() for mode in b.MODES]
        positions.append(
            {
                "position": step,
                "ids": candidates,
                "pieces": [tokenizer.decode([t]) for t in candidates],
                "scores": {
                    name: s[i, candidates].tolist() for name, s in scores.items()
                },
                "top2_gaps": {
                    name: -s[i].topk(2).values.diff().item()
                    for name, s in scores.items()
                },
            }
        )
    return {
        "modes": differences,
        "changes": positions,
        "top1": {k: v.tolist() for k, v in choices.items()},
    }


@torch.inference_mode()
def diagnose(model, tokenizer, select, folder, reference):
    sequences = b.replay_sequences(reference, 32)
    results = {"sigmoid_sweep": sigmoid_sweep()}
    for name, prompt in b.PROMPTS.items():
        inputs = encode(tokenizer, prompt)
        errors, router = LocalErrors(), RouterTrace()
        scores = {}
        for mode in MODES:
            scores[mode] = run(
                mode, model, inputs, select, sequences[name], errors, router
            )
            print(name, mode, file=sys.stderr)
        result = score_report(scores, tokenizer)
        result.update(local=errors.report(), routers=router.report())
        results[name] = result
        save(folder / "diagnosis.json", results)
    select("baseline")


@triton.jit
def _sigmoids(G, Output, N: tl.constexpr):
    idx = tl.program_id(0) * 128 + tl.arange(0, 128)
    x = tl.load(G + idx).to(tl.float32)
    one = tl.full((128,), 1.0, tl.float32)
    tl.store(Output + idx, tl.sigmoid(x))
    tl.store(Output + N + idx, tl.div_rn(one, one + tl.exp(-x)))
    tl.store(Output + N * 2 + idx, one / (one + libdevice.exp(-x)))
    tl.store(Output + N * 3 + idx, tl.div_rn(one, one + libdevice.exp(-x)))


def sigmoid_sweep():
    # All BF16 bit patterns. Exclude NaNs and infinities before comparison.
    g = (
        torch.arange(65536, dtype=torch.int32, device="cuda")
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    z = torch.empty((4, 65536), dtype=torch.float32, device="cuda")
    _sigmoids[(512,)](g, z, 65536)
    mask = torch.isfinite(g)
    expected = g.float().sigmoid()[mask]
    result = {"finite": expected.numel()}
    variants = ("tl_sigmoid", "div_rn", "libdevice_exp", "libdevice_exp_and_div_rn")
    for name, values in zip(variants, z[:, mask]):
        result[name] = {
            "different_fp32": (values != expected).sum().item(),
            "max_abs": (values - expected).abs().max().item(),
            "different_bf16": (values.bfloat16() != expected.bfloat16()).sum().item(),
        }
    return result


@torch.inference_mode()
def exam_changes(model, tokenizer, select, folder):
    """Repeat discordant correctness cases with one change at a time."""

    ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in LETTERS]
    records = [
        json.loads(line) for line in (folder / "kmmlu.jsonl").read_text().splitlines()
    ]
    changes = []
    for record, (subject, idx, prompt, gold) in zip(records, questions(), strict=True):
        if all(
            record["baseline"][k] == record["triton"][k]
            for k in ("correct", "choice_correct")
        ):
            continue
        inputs = encode(tokenizer, prompt)
        errors, router = LocalErrors(), RouterTrace()
        row = {"subject": subject, "row": idx, "runs": {}}
        for mode in MODES:
            # Read the scores before forcing the only token. No subsequent decoding.
            scores = run(mode, model, inputs, select, [ids[0]], errors, router)[0]
            token = scores.argmax().item()
            emitted = LETTERS[ids.index(token)] if token in ids else "other"
            choices = scores[ids].tolist()
            if mode in b.MODES and (
                choices != record[mode]["scores"] or emitted != record[mode]["token"]
            ):
                raise RuntimeError(
                    "Exam rerun did not reproduce the original prediction"
                )
            row["runs"][mode] = {
                "token": emitted,
                "correct": emitted == gold,
                "choice": LETTERS[choices.index(max(choices))],
                "scores": choices,
            }
        row["local"] = errors.report()
        row["routers"] = router.report()
        changes.append(row)
        print(subject, idx, file=sys.stderr)
    select("baseline")
    save(folder / "exam_changes.json", changes)


@torch.inference_mode()
def check_changes(model, tokenizer, select, folder):
    """Locate the first different decision in each changed JSON grade."""
    rows = (folder / "checks.jsonl").read_text().splitlines()
    result = []
    for index, line in enumerate(rows, 1):
        row = json.loads(line)
        if row["baseline"]["correct"] == row["triton"]["correct"]:
            continue
        inputs = encode(tokenizer, row["prompt"])
        ids = {
            m: tokenizer.encode(row[m]["text"], add_special_tokens=False)
            for m in b.MODES
        }
        first = next(
            (i + 1 for i, (a, t) in enumerate(zip(*ids.values())) if a != t), None
        )
        if first is None:
            result.append({"case": index, "first": None})
            continue
        errors, router = LocalErrors(), RouterTrace()
        scores = {
            m: run(m, model, inputs, select, ids["baseline"][:first], errors, router)
            for m in MODES
        }
        report = score_report(scores, tokenizer)
        report.update(
            case=index,
            first=first,
            original_prefix_matches={
                m: report["top1"][m] == ids[m][:first] for m in b.MODES
            },
        )
        result.append(report)
    select("baseline")
    save(folder / "check_changes.json", result)
