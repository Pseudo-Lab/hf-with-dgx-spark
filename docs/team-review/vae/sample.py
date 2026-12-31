"""Replay the reviewed Qwen-Image package on the released VAE only.

Fixed synthetic inputs, one frame, no image files and no pipeline generation.
All comparisons, references and checkpoints are outside the timed regions.
"""

import argparse
import copy
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch
from diffusers import AutoencoderKLQwenImage
from identity import HERE, ORDER, REPS, bits, digest, inputs, package
from vae_weights import need, verified

from kernels import get_local_kernel


def apply(m, op, x):
    if op == "encode":
        return m.encode(x).latent_dist.parameters
    return m.decode(x).sample


def control_path(model, wrapped, device):
    """Prove delegation with a sentinel and also exercise a real video decode."""
    records = []
    for op, channels in (("encode", 3), ("decode", 16)):
        x = torch.zeros((1, channels, 1, 32, 40), device=device, dtype=model.dtype)
        sentinel = object()
        for condition in ("video", "training", "tiling", "slicing", "grad", "autocast"):
            z = x.repeat(1, 1, 2, 1, 1) if condition == "video" else x
            with (
                patch.object(model, op, return_value=sentinel) as observe,
                patch.object(model, "training", condition == "training"),
                patch.object(model, "use_tiling", condition == "tiling"),
                patch.object(model, "use_slicing", condition == "slicing"),
                torch.set_grad_enabled(condition == "grad"),
                torch.autocast(
                    "cuda", enabled=condition == "autocast", dtype=model.dtype
                ),
            ):
                result = getattr(wrapped, op)(z)
                need(
                    result is sentinel
                    and observe.call_count == 1
                    and observe.call_args.args[0] is z,
                    "Fallback bypassed",
                )
            records.append([op, condition])
    sample = torch.randn(
        (1, 16, 2, 4, 5), generator=torch.Generator().manual_seed(1901)
    ).to(dtype=model.dtype, device=device)
    with torch.inference_mode():
        raw = apply(model, "decode", sample)
        delegated = apply(wrapped, "decode", sample)
    need(
        torch.isfinite(raw).all().item() and bits(raw) == bits(delegated),
        "Video changed",
    )
    return {"fallback": records, "video": bits(raw), "values": raw.numel()}


def error(candidate, baseline, reference):
    need(
        all(
            t.isfinite().all().item() and t.abs().max().item() > 0
            for t in (candidate, baseline, reference)
        ),
        "Bad result",
    )
    changed = int(
        torch.count_nonzero(
            candidate.contiguous().view(torch.int16)
            != baseline.contiguous().view(torch.int16)
        )
    )
    x = candidate.detach().cpu().double()
    y = baseline.detach().cpu().double()
    z = reference.detach().cpu().double()
    return {
        "values": x.numel(),
        "changed": changed,
        "max_abs": float((x - y).abs().max()),
        "original_squares": float(y.square().sum()),
        "direct_sse": float((x - y).square().sum()),
        "original_sse": float((y - z).square().sum()),
        "wrapped_sse": float((x - z).square().sum()),
    }


@torch.inference_mode()
def sample(model, wrapped, reference, row, x):
    op = row["op"]
    need(bits(x) == row["input"], "Changed input")
    torch.cuda.reset_peak_memory_stats(x.device)
    fp32 = apply(reference, op, x.float())
    base = apply(model, op, x)
    with patch.object(model, op, side_effect=AssertionError("Silent fallback")):
        fast = apply(wrapped, op, x)
    need(
        base.dtype == fast.dtype == x.dtype and fp32.dtype == torch.float32,
        "Changed output precision",
    )
    need(
        all(list(t.size()) == row["output_shape"] for t in (base, fast, fp32)),
        "Unexpected dimensions",
    )
    metrics = error(fast, base, fp32)
    gold = {"original": bits(base), "wrapped": bits(fast), "fp32": bits(fp32)}
    modes = {"original": model, "wrapped": wrapped}
    for name in ORDER:
        warm = apply(modes[name], op, x)
        need(bits(warm) == gold[name], "Non-reproducible warm outputs")
        del warm
    blocks = []
    order = ORDER if op == "encode" else ("wrapped", "original", "original", "wrapped")
    for name in order:
        m = modes[name]
        records = []
        for _ in range(REPS):
            torch.cuda.synchronize(x.device)
            start = perf_counter_ns()
            a = apply(m, op, x)
            torch.cuda.synchronize(x.device)
            elapsed = perf_counter_ns() - start
            stamp = bits(a)
            need(stamp == gold[name], "Changed timed output")
            records.append([elapsed, stamp])
            del a
        blocks.append({"name": name, "calls": records})
    need(bits(x) == row["input"], "Input mutated")
    return {
        "input": row,
        "hashes": gold,
        "comparison": metrics,
        "blocks": blocks,
        "peak": torch.cuda.max_memory_allocated(x.device),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("package", type=Path)
    cli.add_argument("weights", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    need(__debug__ and not a.output.exists(), "Fresh output expected")
    torch.set_num_threads(1)
    torch.manual_seed(8513)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    need(torch.cuda.get_device_capability(device) == (12, 1), "Expected SM121")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    hashes = {
        name: digest(HERE / name)
        for name in ("identity.py", "vae_weights.py", "sample.py", "inputs.json")
    }
    doc = {
        "package": package(a.package),
        "model": verified(a.weights),
        "sources": hashes,
        "versions": {
            p: version(p)
            for p in ("torch", "diffusers", "kernels", "transformers", "triton")
        },
        "gpu": torch.cuda.get_device_name(device),
        "sm": list(torch.cuda.get_device_capability(device)),
        "driver": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
                "-i",
                "0",
            ],
            text=True,
        ).strip(),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(),
        "tf32": torch.backends.cuda.matmul.allow_tf32
        or torch.backends.cudnn.allow_tf32,
        "checks": {},
        "runs": [],
    }
    print("start", doc["versions"], doc["gpu"], flush=True)
    kernel = get_local_kernel(a.package.resolve())
    cpu = AutoencoderKLQwenImage.from_pretrained(
        a.weights / "vae",
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
    ).eval()
    need(
        cpu.config.base_dim == 96
        and cpu.config.z_dim == 16
        and len(cpu.state_dict()) == 194,
        "Wrong VAE",
    )
    models = {}
    expected = json.loads((HERE / "inputs.json").read_bytes())
    for (row, cpu_input), want in zip(inputs(), expected, strict=True):
        need(want == row, "Different input")
        dtype = row["dtype"]
        if dtype not in models:
            model = copy.deepcopy(cpu).to(device=device, dtype=getattr(torch, dtype))
            ref = copy.deepcopy(model).float()
            wrapped = kernel.kernelize_vae(model)
            need(kernel.unkernelize_vae(wrapped) is model, "Wrong wrapper")
            doc["checks"][dtype] = control_path(model, wrapped, device)
            models[dtype] = (model, wrapped, ref)
        trial = sample(*models[dtype], row, cpu_input.to(device))
        doc["runs"].append(trial)
        print(
            row["width"],
            dtype,
            row["op"],
            trial["comparison"]["changed"],
            trial["peak"],
            flush=True,
        )
        a.output.with_suffix(".partial").write_text(json.dumps(doc, allow_nan=False))
    need(len(doc["runs"]) == 12, "Missing measurements")
    with a.output.open("x") as f:
        f.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
