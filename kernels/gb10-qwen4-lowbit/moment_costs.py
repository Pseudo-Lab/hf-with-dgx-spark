"""Choose expert widths from the original normalization and MoE tensors only.

No examples, labels, tokenizer, reference logits, statistics of a prompt stream
or activation captures are read. The analytic model and its limitations are
described in the report. It does not change any runtime activation or operator.
"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import kernels
import torch

import budgets
import plans


def components(x, y, u, v):
    """E[(x'z)(y'z)(u'z)(v'z)] for independent standard normals z."""

    def dot(a, b):
        return (a * b).sum(-1).double()

    return dot(x, y) * dot(u, v) + dot(x, u) * dot(y, v) + dot(x, v) * dot(y, u)


def terms(original, compressed, incoming):
    """Per-channel variance terms and the original/compressed cross term."""

    def pairs():
        for g, q, scale in zip(
            original.split(4), compressed.split(4), incoming.split(4), strict=True
        ):
            a, b = (g.float() * scale[:, None]).chunk(2, dim=1)
            x, y = (q.float() * scale[:, None]).chunk(2, dim=1)
            yield torch.stack(
                [
                    components(a, b, a, b),
                    components(x, y, x, y),
                    components(a, b, x, y),
                ],
                -1,
            )

    return torch.cat(list(pairs()))


def down(original, compressed):
    def rows():
        for w, r in zip(original.split(8), compressed.split(8), strict=True):
            x, y = w.float(), r.float()
            yield torch.stack(
                [x.square().sum(1), y.square().sum(1), (x * y).sum(1)], -1
            ).double()

    return torch.cat(list(rows()))


def ratio(a, b):
    """Relative error, excluding cross-channel terms, averaged over experts."""
    # Assess the two matrices jointly. At full precision this is exactly
    # zero. The common factor 1/4 of the two linearized gates cancels.
    reference, prediction, cross = (a * b).unbind(-1)
    loss = (reference + prediction - 2 * cross).sum(-1)
    signal = reference.sum(-1)
    if not ((signal > 0).all() and (loss >= -1e-12 * signal).all()):
        raise ValueError("Invalid surrogate energy")
    return (loss.clamp_min(0) / signal).mean().item()


def packed(api, w, bits, prior):
    q = api.pack(w, bits, group=64, compact=True, prior=prior)
    y = api.kernels.unpack(q)
    if not torch.equal(y[:4].view(torch.int16), q.reference(0, 4).view(torch.int16)):
        raise RuntimeError("Mismatched reconstructed weights")
    return y


def layer(api, reader, i, device):
    prefix = f"model.language_model.layers.{i}."

    def tensor(key, shape):
        return reader.tensor(prefix + key, shape, torch.bfloat16).clone().to(device)

    w = tensor("mlp.experts.gate_up_proj", (256, 1024, 2048))
    gain = tensor("mlp_hyper_connection.hc_norm.weight", (8192,))
    a = api.moments.incoming(gain)
    b = api.moments.hidden(w, a)
    gate = {k: terms(w, packed(api, w, k, a), a) for k in (2, 3, 4)}
    del w
    w = tensor("mlp.experts.down_proj", (256, 2048, 512))
    proj = {k: down(w, packed(api, w, k, b)) for k in (2, 3, 4)}
    pairs = {str(x) + str(y): ratio(gate[x], proj[y]) for x in gate for y in proj}
    return {"layer": i, "pairs": pairs}


@torch.inference_mode()
def measure(root):
    torch.set_num_threads(4)
    here = Path(__file__).resolve().parent
    build = here / "build" / "torch-cuda"
    code = here / "torch-ext" / "gb10_qwen4_lowbit"
    if any((build / f.name).read_bytes() != f.read_bytes() for f in code.glob("*.py")):
        raise ValueError("Rebuild the low-bit kernel first")
    provenance = json.loads((build / "metadata.json").read_text())["provenance"]
    if any(entry["dirty"] for entry in provenance.values()):
        raise ValueError("Rebuild from a clean commit")
    api = kernels.get_local_kernel(here / "build")
    device = torch.device("cuda", torch.cuda.current_device())
    if not api.checks.supported(device):
        raise ValueError("Expected the pinned GB10 environment")
    reader = api.loader._Shards(root)
    start = perf_counter()
    rows = []
    for i in range(40):
        rows.append(layer(api, reader, i, device))
        print(i + 1, round(perf_counter() - start, 2), flush=True)
    layouts = {
        profile: budgets.joint(rows, ple, dense, cap)
        for profile, (ple, cap, dense) in plans.CHANNEL.items()
    }
    files = [Path(__file__), Path(plans.__file__), Path(budgets.__file__)]
    files.extend(
        code / file for file in ("packing.py", "moments.py", "loader.py", "kernels.py")
    )
    return {
        "build": provenance,
        "gpu": torch.cuda.get_device_name(device),
        "torch_git": torch.version.git_version,
        "inputs": 40 * 3,
        "matrices": 40 * 256 * 3,
        "model_index": hashlib.sha256(
            (root / "model.safetensors.index.json").read_bytes()
        ).hexdigest(),
        "sources": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "seconds": perf_counter() - start,
        "rows": rows,
        "layouts": layouts,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    if args.result.exists():
        raise ValueError("Output already exists")
    data = measure(args.root)
    args.result.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for name, entry in data["layouts"].items():
        print(
            name, entry["capacity"], entry["proxy_error"], entry["storage"]["model_bpw"]
        )
