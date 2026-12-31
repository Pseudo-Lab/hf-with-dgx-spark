"""One process per path. Do not combine a trace and a timed forward pass."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import torch
from calls import (
    MODEL,
    NAME,
    bits,
    cache_lengths,
    configure,
    require,
    traced,
    verify_calls,
)
from hub_builds import verify as check_builds
from peft import PeftModel
from probes import CASES, format_prompt
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

RELEASE_FILES = {
    "transformers/integrations/hub_kernels.py": "17a15a6cede97e3189bdd5e1549b251c781decee",
    "transformers/models/qwen3_5/modeling_qwen3_5.py": "55a9db3ec23325e18ded5013f94321a41a627beb",
}


def code_receipt():
    """Pin the SM121 mapping and Qwen3.5 implementation to Transformers v5.27.1."""
    from importlib.metadata import distribution

    package = distribution("transformers")
    actual = {}
    for name, expected in RELEASE_FILES.items():
        file = Path(package.locate_file(name))
        data = file.read_bytes()
        got = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        require(got == expected, f"Changed Transformers source: {name}")
        actual[name] = got
    return actual


def read(path):
    return json.loads(path.read_bytes())


def random_ids(model, length, suffix=0):
    generator = torch.Generator().manual_seed(1 + length)
    high = min(model.config.get_text_config().vocab_size, 30000)
    return torch.randint(10, high, (1, length + suffix), generator=generator).to(
        model.device
    )


def keep(tensors, tag, tensor):
    cpu = tensor.detach().contiguous().cpu().clone()
    require(bool(torch.isfinite(cpu).all()), f"Nonfinite {tag}")
    tensors[tag] = cpu
    return {"sha256": bits(cpu), "top1": int(cpu.argmax()), "values": cpu.numel()}


@torch.inference_mode()
def measure(model, arm, length, tensors):
    ids = random_ids(model, length)
    device = model.device

    def forward():
        return model(input_ids=ids, use_cache=False, logits_to_keep=1)

    for _ in range(2):
        forward()
    ns, digests = [], []
    for _ in range(5):
        torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        result = forward()
        torch.cuda.synchronize(device)
        ns.append(time.perf_counter_ns() - start)
        digests.append(bits(result.logits[0, -1]))
    last = result.logits[0, -1]
    with traced() as trace:
        check = forward().logits[0, -1]
    verify_calls(arm, trace, 24)
    print("prefill", arm, length, ns, dict(trace), flush=True)
    return {
        "length": length,
        "input": bits(ids),
        "ns": ns,
        "hashes": digests,
        "last": keep(tensors, f"prefill-{length}", last),
        "trace_sha256": bits(check),
        "same_as_unmeasured_trace": bits(last) == bits(check),
        "trace": dict(trace),
    }


@torch.inference_mode()
def cache_test(model, arm, tensors):
    # The prefill IDs match the 512-token timed batch. Append a common suffix
    # so every logit comparison uses the same prefix even if an argmax changes.
    ids = random_ids(model, 512, suffix=4)
    require(torch.equal(ids[:, :512], random_ids(model, 512)), "Changed prompt")
    past = None
    rows = []
    for j in range(5):
        end = 512 + j
        chunk = ids[:, end - 1 : end] if j else ids[:, :end]
        with traced() as trace:
            out = model(input_ids=chunk, cache=past, use_cache=True, logits_to_keep=1)
        verify_calls(arm, trace, 24, step=bool(j))
        past = out.cache
        cached = keep(tensors, f"cache-{end}", out.logits[0, -1])
        full = model(input_ids=ids[:, :end], use_cache=False, logits_to_keep=1)
        rows.append(
            {
                "length": end,
                "layers": cache_lengths(model, past, end),
                "trace": dict(trace),
                "cached": cached,
                "recomputed": keep(tensors, f"full-{end}", full.logits[0, -1]),
            }
        )
    return rows


@torch.inference_mode()
def decode(model, arm, tensors):
    """Measure 16 common teacher-forced steps with a fresh 512-token cache."""
    ids = random_ids(model, 512, suffix=16)
    prompt, suffix = ids[:, :512], ids[:, 512:]
    require(
        torch.equal(ids[:, :516], random_ids(model, 512, suffix=4)), "Different prefix"
    )
    chunks = suffix.split(1, dim=1)
    device = model.device

    def prefill():
        return model(input_ids=prompt, use_cache=True, logits_to_keep=1).cache

    def advance(past):
        for token in chunks:
            out = model(input_ids=token, cache=past, use_cache=True, logits_to_keep=1)
            past = out.cache
        return out

    for _ in range(2):
        advance(prefill())
    ns, digests = [], []
    for _ in range(5):
        past = prefill()
        torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        result = advance(past)
        torch.cuda.synchronize(device)
        ns.append(time.perf_counter_ns() - start)
        cache_lengths(model, result.cache, 528)
        digests.append(bits(result.logits[0, -1]))
        del past, result

    past = prefill()
    with traced() as trace:
        output = advance(past)
    verify_calls(arm, trace, 24 * len(chunks), step=True)
    print("decode", arm, len(chunks), ns, dict(trace), flush=True)
    return {
        "input": bits(prompt),
        "suffix": bits(suffix),
        "steps": len(chunks),
        "ns": ns,
        "hashes": digests,
        "last": keep(tensors, "forced-528", output.logits[0, -1]),
        "layers": cache_lengths(model, output.cache, 528),
        "trace": dict(trace),
    }


@torch.inference_mode()
def greedy(model):
    ids = random_ids(model, 512)
    past = None
    tokens = []
    for j in range(8):
        out = model(input_ids=ids, cache=past, use_cache=True, logits_to_keep=1)
        past = out.cache
        cache_lengths(model, past, 512 + j)
        ids = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        tokens.append(ids.item())
    return tokens


@torch.inference_mode()
def decisions(model, folder, arm):
    # Use the model card's bare-v1 protocol. Reuse its temperatures as-is.
    head = load_file(str(folder / "head.safetensors"), device=str(model.device))
    weight, bias = head["proj.weight"], head["proj.bias"]
    require(weight.dtype == bias.dtype == torch.float32, "Unexpected head precision")
    slots = read(folder / "judge_config.json")["slots"]
    require(slots["template_version"] == "bare-v1", "Changed prompt format")
    temp = read(folder / "calibration.json")["per_kind"]
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    result = []
    for kind, state, question, options, expected in CASES:
        prompt = format_prompt(kind, state, question, options)
        batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(
            model.device
        )
        with traced() as trace, torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model.model(**batch).last_hidden_state[0, -1].float()
        verify_calls(arm, trace, 24)
        start, stop = slots["ranges"][kind]
        require(start + len(options) <= stop, "Out of bounds slot")
        z = (weight @ hidden + bias) / temp[kind]
        p = torch.softmax(z[start : start + len(options)], dim=0)
        require(bool(torch.isfinite(p).all()), "Nonfinite probability")
        result.append(
            {
                "kind": kind,
                "trace": dict(trace),
                "input": bits(batch["input_ids"]),
                "length": batch["input_ids"].numel(),
                "expected": expected,
                "top1": int(p.argmax()),
                "p": p.tolist(),
            }
        )
    return result


def adapter_layout(model, source, *, compare=True):
    named = {
        k.replace(".default.weight", ".weight"): v
        for k, v in model.named_parameters()
        if ".lora_A." in k or ".lora_B." in k
    }
    require(
        len(named) == 400 and named.keys() == source.keys(), "Expected 200 LoRA pairs"
    )
    for key, t in named.items():
        other = source[key]
        require(
            t.shape == other.shape and t.dtype == other.dtype == torch.float32,
            f"Wrong adapter shape or dtype: {key}",
        )
        if compare:
            require(
                torch.equal(
                    t.detach().cpu().contiguous().view(torch.uint8),
                    other.contiguous().view(torch.uint8),
                ),
                f"Different adapter weights: {key}",
            )
    return len(named)


def fingerprint(model):
    """Hash the final parameter names, shapes, types and values before warm-up."""
    h = hashlib.sha256()
    layers = elements = size = 0
    for key, p in sorted(model.named_parameters()):
        require(".lora_" not in key, "Unmerged adapter")
        data = p.detach()
        require(data.is_contiguous(), f"Unexpected layout {key}")
        h.update(
            json.dumps(
                [key, str(data.dtype), list(data.shape)], separators=(",", ":")
            ).encode()
            + b"\n"
        )
        raw = data.flatten().view(torch.uint8)
        for chunk in raw.split(32 * 2**20):
            h.update(memoryview(chunk.cpu().numpy()))
        layers += 1
        elements += data.numel()
        size += raw.numel()
    return {
        "count": layers,
        "elements": elements,
        "bytes": size,
        "sha256": h.hexdigest(),
    }


def evaluate(args):
    torch.manual_seed(0)
    torch.cuda.set_device(args.device)
    require(torch.cuda.get_device_capability() == (12, 1), "Expected GB10")
    arm = args.arm
    artifacts = check_builds(Path(os.environ["HF_HOME"]) / "hub")
    provenance = code_receipt()
    pin = configure(arm)
    root = args.model.resolve(strict=True)
    model = AutoModelForCausalLM.from_pretrained(
        root, dtype=torch.bfloat16, device_map=args.device, local_files_only=True
    )
    attached = PeftModel.from_pretrained(
        model, str(root / "adapter"), local_files_only=True
    )
    count = adapter_layout(
        attached, load_file(str(root / "adapter" / "adapter_model.safetensors"))
    )
    model = attached.merge_and_unload().eval()
    del attached
    proof = fingerprint(model)
    print("parameters", count, proof, flush=True)
    require(
        model.use_kernels and model.device == torch.device(args.device),
        "Wrong device or dispatch",
    )
    cfg = model.config.get_text_config()
    require(
        len(cfg.layer_types) == 32 and cfg.layer_types.count("linear_attention") == 24,
        "Wrong backbone",
    )
    tensors = {}
    samples = [measure(model, arm, n, tensors) for n in (512, 2048, 8192)]
    teacher = decode(model, arm, tensors)
    cache = cache_test(model, arm, tensors)
    tokens = greedy(model)
    answers = decisions(model, root, arm)
    packages = {
        p: version(p)
        for p in [
            "torch",
            "triton",
            "transformers",
            "kernels",
            "peft",
            "accelerate",
            "huggingface-hub",
        ]
    }
    d = {
        "model": NAME,
        "revision": MODEL,
        "arm": arm,
        "mapping": pin,
        "release_sources": provenance,
        "merged": True,
        "adapter_tensors": count,
        "parameters": proof,
        "artifacts": artifacts,
        "device": str(model.device),
        "gpu": torch.cuda.get_device_name(),
        "sm": [12, 1],
        "python": platform.python_version(),
        "arch": platform.machine(),
        "versions": packages,
        "driver": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
                "-i",
                str(model.device.index),
            ],
            text=True,
        ).strip(),
        "cuda": torch.version.cuda,
        "samples": samples,
        "decode": teacher,
        "cache": cache,
        "greedy": tokens,
        "decisions": answers,
        "sources": {
            k: hashlib.sha256(Path(__file__).with_name(k).read_bytes()).hexdigest()
            for k in [
                "measure.py",
                "calls.py",
                "probes.py",
                "checkpoint.py",
                "checkpoint.json",
                "hub_builds.py",
                "builds.json",
                "signals.json",
            ]
        },
    }
    return d, tensors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--arm", choices=("atlas", "fla"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New filename stem")
    args = parser.parse_args()
    target = args.output.with_suffix(".json")
    raw = args.output.with_suffix(".safetensors")
    require(not target.exists() and not raw.exists(), "Choose an unused output")
    evidence, saved = evaluate(args)
    save_file(saved, str(raw))
    with target.open("x") as f:
        json.dump(evidence, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")
    print("verified", target.name, len(saved))
