"""Read only the 80 routed weight tensors. No tokenizer, prompts or activations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open

from budgets import mixed


def spectrum(matrix):
    # All three maps can be oriented as [256,512,2048], so we use the
    # same aspect ratio and fixed upper quartile for all Hill estimates.
    result = []
    for data in matrix.split(32):
        v = data.float()
        eig = torch.linalg.eigvalsh(v @ v.transpose(-2, -1))
        tail = eig[:, -128:].double()
        lower = eig[:, -129].double()
        result.append(1.0 + torch.log(tail / lower[:, None]).mean(-1).reciprocal())
    alpha = torch.cat(result)
    if not (torch.isfinite(alpha).all() & (alpha > 1.0).all()):
        raise RuntimeError("Ill-conditioned expert spectrum")
    return alpha


def mse(original, reconstructed):
    # Avoid materializing two full FP32 replicas.
    return torch.cat(
        [
            (x.float() - r.float()).square().mean((1, 2)).double()
            for x, r in zip(original.split(16), reconstructed.split(16))
        ]
    )


def data(root, api, index, files, down):
    name = f"model.language_model.layers.{index}.mlp.experts." + (
        "down_proj" if down else "gate_up_proj"
    )
    with safe_open(root / files[name], framework="pt", device="cpu") as f:
        w = f.get_tensor(name).clone().cuda()

    def parts(value):
        if down:
            return {"down": value.transpose(1, 2)}
        return {"gate": value[:, :512], "up": value[:, 512:]}

    matrices = parts(w)
    weights = {key: spectrum(m) for key, m in matrices.items()}
    modes = ("plain", "compact")
    values = {
        k: {
            "mean_alpha": a.mean().item(),
            "min_alpha": a.min().item(),
            "max_alpha": a.max().item(),
            "weighted_mse": {tag: {} for tag in modes},
            "mse": {tag: {} for tag in modes},
        }
        for k, a in weights.items()
    }
    for bits in (3, 4):
        p = api.pack(w, bits, group=64)
        for mode in modes:
            if mode == "compact":
                api.packing._compact(p)
            y = api.kernels.unpack(p)
            for key, r in parts(y).items():
                diff = mse(matrices[key], r)
                values[key]["mse"][mode][str(bits)] = diff.mean().item()
                values[key]["weighted_mse"][mode][str(bits)] = (
                    (diff / weights[key].square()).mean().item()
                )
            del y, r
    return values


@torch.inference_mode()
def measure(root, api):
    torch.set_num_threads(4)
    files = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    rows = []
    start = perf_counter()
    for i in range(40):
        rows.append(
            {
                "layer": i,
                **data(root, api, i, files, False),
                **data(root, api, i, files, True),
            }
        )
        print("spectra", i + 1, round(perf_counter() - start, 2), flush=True)
    return {
        "seconds": perf_counter() - start,
        "matrices": 3 * 256 * 40,
        "rows": rows,
        "balanced": mixed(rows, True, 3),
        "experts_first": mixed(rows, False, 2),
        "fast": mixed(rows, True, 3, "all"),
        "fast_ple4": mixed(rows, True, 4, "all"),
        "head": mixed(rows, True, 3, "head"),
        "delta": mixed(rows, True, 3, "delta"),
    }


if __name__ == "__main__":
    import kernels

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    api = kernels.get_local_kernel(Path(__file__).resolve().parent / "build")
    result = measure(args.snapshot, api)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
