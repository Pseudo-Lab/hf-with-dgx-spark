"""Separate stock Qwen4 batch-size effects from same-shape kernel fidelity."""

import argparse
import hashlib
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import torch

from experiment import as_bits, differences, environment, save, setup
from standalone import context, load
from verify_attention import q
from verify_batches import BATCHES, PROMPTS, STEPS, pack

# These submodules have batch-major data, even when B and T are flattened.
REPLAY = {
    "Linear",
    "Qwen4MoeTextTopKRouter",
    "Qwen4MoeTextExperts",
    "Qwen4MoeTextRMSNorm",
    "Qwen4MoeTextRMSNormGated",
}
OBSERVE = REPLAY | {
    "Qwen4MoeTextGatedResidual",
    "Qwen4MoeTextDecoderLayer",
    "Qwen4MoeTextSparseMoeBlock",
    "Qwen4MoeTextGatedDeltaNet",
    "Qwen4MoeTextAttention",
    "Qwen4MoeTextQSAIndexer",
    "Qwen4MoeTextMLP",
    "Qwen4MoeTextPLELayer",
}


def prompt_hash(x):
    return hashlib.sha256(memoryview(x.cpu().contiguous().numpy())).hexdigest()


def row(x, size):
    if x.ndim == 0 or x.size(0) % size:
        raise ValueError(f"Unknown batch layout {x.shape} for {size} rows")
    return x[: x.size(0) // size]


def replay(module, slot, args, batch, anchor, observed):
    """Change only the batch dimension. Keep the first row and weights fixed."""

    def run(xs):
        result = module(*xs)
        return result[slot] if isinstance(result, tuple) else result

    single = tuple(row(x, batch).contiguous() for x in args)
    copies = tuple(x.repeat(batch, *([1] * (x.ndim - 1))) for x in single)
    full = row(run(args), batch)
    one = run(single)
    repeated = row(run(copies), batch)
    return {
        "module": type(module).__name__,
        "weight_shape": list(module.weight.shape)
        if isinstance(module, torch.nn.Linear)
        else None,
        "first_input": list(single[0].shape),
        "batched_input": list(args[0].shape),
        "different_original_replay": differences(full, observed).item(),
        "different_single_replay": differences(one, anchor).item(),
        "different_repeated_replay": differences(repeated, observed).item(),
        "different_single_vs_repeated": differences(one, repeated).item(),
    }


class FirstDifference:
    """Trace the first row in stock prefill and the first cached forward only."""

    def __init__(self, size, reference):
        self.size = size
        self.reference = reference
        self.phase = -1
        self.events = [[], []]
        self.first = [None, None]
        self.controls = [None, None]

    def start(self, module, args, kwargs):
        self.phase += 1
        if self.phase < 2:
            self.observe("layers.0.input", args[0])
            for i, x in enumerate(kwargs["position_embeddings"]):
                self.observe(f"rotary_emb.{i}", x[:1], size=1)

    def observe(self, name, value, *, size=None):
        phase = self.phase
        x = row(value, self.size if size is None else size)
        if self.size == 1:
            self.reference[phase].append((name, x.clone()))
            return False
        index = len(self.events[phase])
        label, ref = self.reference[phase][index]
        if name != label:
            raise RuntimeError(f"Changed observation order {name}, {label}")
        self.events[phase].append(name)
        n = differences(ref, x).item()
        if not n:
            return False
        flat = (as_bits(ref) != as_bits(x)).flatten()
        offset = flat.nonzero()[0].item()
        self.first[phase] = {
            "name": label,
            "matched_before": index,
            "shape": list(x.shape),
            "dtype": str(x.dtype),
            "elements": x.numel(),
            "different_elements": n,
            "offset": offset,
            "single_value": ref.flatten()[offset].item(),
            "batch_value": x.flatten()[offset].item(),
        }
        return True

    def hook(self, path, can_replay):
        def record(module, args, output):
            if self.phase not in (0, 1) or self.first[self.phase] is not None:
                return
            # Capture the operands too. Only replay a module if these were equal.
            eligible = (
                can_replay
                and bool(args)
                and all(isinstance(a, torch.Tensor) for a in args)
            )
            if eligible:
                for i, arg in enumerate(args):
                    if self.observe(f"{path}.input.{i}", arg):
                        return
            outputs = output if isinstance(output, tuple) else (output,)
            for i, y in enumerate(outputs):
                if y is None:
                    continue
                if self.observe(f"{path}.output.{i}", y):
                    if eligible:
                        ref = self.reference[self.phase][
                            len(self.events[self.phase]) - 1
                        ][1]
                        self.controls[self.phase] = (
                            module,
                            i,
                            tuple(x.clone() for x in args),
                            self.size,
                            ref,
                            row(y, self.size).clone(),
                        )
                    return

        return record

    @contextmanager
    def watch(self, model):
        layers = model.model.language_model.layers
        with ExitStack() as stack:
            start = layers[0].register_forward_pre_hook(self.start, with_kwargs=True)
            stack.callback(start.remove)
            for name, module in layers.named_modules():
                kind = type(module).__name__
                if kind in OBSERVE:
                    handle = module.register_forward_hook(
                        self.hook("layers." + name, kind in REPLAY)
                    )
                    stack.callback(handle.remove)
            yield

    def report(self):
        for phase, args in enumerate(self.controls):
            if args is not None:
                self.first[phase]["replay"] = replay(*args)
        return dict(zip(("prefill", "first_decode"), self.first, strict=True))


def generate(model, inputs, trace=None):
    cfg = q.greedy(model, STEPS)
    cfg.min_new_tokens = STEPS
    cfg.return_dict_in_generate = cfg.output_logits = cfg.output_scores = True
    with trace.watch(model) if trace is not None else nullcontext():
        out = model.generate(**inputs, generation_config=cfg)
    logits, scores = (
        torch.stack(sequence, dim=1) for sequence in (out.logits, out.scores)
    )
    if scores.dtype != torch.float32 or logits.dtype != torch.float32:
        raise RuntimeError("Expected FP32 scores and logits")
    ids = out.sequences[:, -STEPS:]
    if (not torch.equal(ids, scores.argmax(-1))) or ids.size(1) != STEPS:
        raise RuntimeError("Expected greedy generation")
    return ids.tolist(), logits, scores


def contrast(single, batched):
    """Compare logits through the first divergent choice, never after histories split."""
    ids, logits, scores = single
    other, other_logits, other_scores = batched
    first = next(
        (i for i, (a, b) in enumerate(zip(ids[0], other[0], strict=True)) if a != b),
        None,
    )
    stop = STEPS if first is None else first + 1

    def counts(a, b):
        return (as_bits(a[0, :stop]) != as_bits(b[0, :stop])).sum(-1).tolist()

    choices = None
    if first is not None:
        pair = [ids[0][first], other[0][first]]
        choices = {
            "ids": pair,
            "single_scores": scores[0, first, pair].tolist(),
            "batch_scores": other_scores[0, first, pair].tolist(),
        }
    return {
        "first_changed_token": None if first is None else stop,
        "different_logits": counts(logits, other_logits),
        "different_scores": counts(scores, other_scores),
        "choices": choices,
    }


def check_default(model, inputs, original):
    """Check the supported contract independently of the cross-batch comparison."""
    with context(model, "default"):
        fast = generate(model, inputs)
    bad = [
        differences(a, b).item() for a, b in zip(original[1:], fast[1:], strict=True)
    ]
    if original[0] != fast[0] or any(bad):
        raise RuntimeError("Kernel changed the output of a fixed batch")
    return {
        "matched_ids": True,
        "fp32_logits": original[1].numel(),
        "fp32_scores": original[2].numel(),
        "different_logits": bad[0],
        "different_scores": bad[1],
    }


@torch.inference_mode()
def measure(model, tok, dest):
    stats = {"environment": environment(), "individual": [], "groups": {}}
    stats["environment"]["seed"] = 42
    stats["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    reference = [[], []]
    for i, prompt in enumerate(PROMPTS):
        inputs = q.encode(tok, prompt)
        trace = FirstDifference(1, reference) if i == 0 else None
        orig = generate(model, inputs, trace)
        if i == 0:
            single = orig
            stats["trace_points"] = [len(events) for events in reference]
        stats["individual"].append(
            {
                "input_tokens": inputs["input_ids"].size(1),
                "input_ids_sha256": prompt_hash(inputs["input_ids"]),
                "ids": orig[0][0],
                "default": check_default(model, inputs, orig),
            }
        )
        print("Single", i + 1, flush=True)
    save(dest / "batch_effect.json", stats)
    for size in BATCHES:
        group = {}
        for label, prompts in (
            ("mixed", PROMPTS[:size]),
            ("repeated", [PROMPTS[0]] * size),
        ):
            inputs = pack(tok, prompts)
            prompt_digest = prompt_hash(inputs["input_ids"][0:1])
            if (
                prompt_digest != stats["individual"][0]["input_ids_sha256"]
                or not inputs["attention_mask"][0].all()
            ):
                raise RuntimeError("The first prompt must have identical unpadded IDs")
            trace = FirstDifference(size, reference)
            result = generate(model, inputs, trace)
            record = {
                "first_input_ids_sha256": prompt_digest,
                "non_padding": inputs["attention_mask"].sum(-1).tolist(),
                "ids": result[0],
                "same_prefix": contrast(single, result),
                "first_difference": trace.report(),
                "default": check_default(model, inputs, result),
            }
            choice = record["same_prefix"]["choices"]
            if choice:
                choice["tokens"] = [tok.decode([idx]) for idx in choice["ids"]]
            print(
                "Group",
                size,
                label,
                record["same_prefix"]["first_changed_token"],
                record["first_difference"],
                flush=True,
            )
            group[label] = record
            stats["groups"][str(size)] = group
            save(dest / "batch_effect.json", stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with torch.inference_mode():
        setup(args.output)
    torch.manual_seed(42)
    measure(*load(), args.output)
