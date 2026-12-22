"""Compare every BF16 gate code with PyTorch using the pinned model's own coefficients."""

import argparse
import hashlib
import json
import subprocess
from importlib import import_module
from pathlib import Path

import evidence as ev
import prompt_gate_check as check
import torch
from safetensors import safe_open

from kernels import get_local_kernel


@torch.inference_mode()
def measure(root):
    device = torch.empty(0, device="cuda").device
    api = get_local_kernel(Path(__file__).resolve().parent / "build")
    pg = import_module(api.__name__ + ".prompt_gate")
    binding = pg.qualify(device)
    weights = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    result = {}
    names = ("A_log", "dt_bias")
    for i in range(40):
        prefix = f"model.language_model.layers.{i}.linear_attn."
        if prefix + names[0] not in weights:
            continue
        values = []
        digest = hashlib.sha256()
        for suffix in names:
            key = prefix + suffix
            with safe_open(root / weights[key], framework="pt", device="cpu") as f:
                t = f.get_tensor(key)
                ev.check(
                    t.dtype == torch.bfloat16 and t.shape == (32,),
                    "Expected original Qwen4 coefficients",
                )
                digest.update(t.view(torch.uint8).numpy())
                values.append(t.to(device))
        rates = pg.Rates(*values, compact=True)
        count = pg._audit(binding, rates)
        result[str(i)] = {
            "source": digest.hexdigest(),
            "count": count,
            "compact": rates.decay.nbytes,
            "scale": rates.scale.nbytes,
        }
    ev.check(len(result) == 30, "Expected 30 DeltaNet blocks")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    pg = measure(a.root)
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ev.ROOT, text=True
    ).strip()
    data = {
        "checkpoint": ev.REVISION,
        "revision": rev,
        "layers": pg,
        "source": check.source(),
    }
    print(check.verify(data, True))
    a.output.write_text(json.dumps(data, indent=2) + "\n")
