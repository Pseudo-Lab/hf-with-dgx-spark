"""One-file local cache of converted Qwen4 tensors. No executable serialization."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import dense as linear
from .checks import PROJECTIONS, qualify
from .embedding import PackedEmbedding, qualify_embedding
from .loader import ROWS, _blank
from .model import PackedExperts, layout
from .packing import Packed

FORMAT = "gb10-qwen4-lowbit-v1"


def save_cache(model, path):
    """Write a new safetensors file. Keep this private, like the source weights."""
    from safetensors.torch import save_file

    path = Path(path)
    if path.suffix != ".safetensors" or path.exists():
        raise ValueError("Expected a new .safetensors file")
    if any(
        getattr(w, "lane_words", False) or getattr(w, "fragment_words", False)
        for w in model.modules()
    ):
        raise ValueError("Save the portable cache before interleaving")
    layers = model.model.language_model.layers
    table = layers[1].ple.ple_embedding.ngram_embedding
    if not isinstance(table, PackedEmbedding) or any(
        not isinstance(layer.mlp.experts, PackedExperts) for layer in layers
    ):
        raise ValueError("Convert both the experts and the n-gram table before saving")
    pairs = [(layer.mlp.experts.up, layer.mlp.experts.down) for layer in layers]
    modes = {(w.group, w.scale.dtype == torch.int16) for pair in pairs for w in pair}
    if len(modes) != 1:
        raise ValueError("Expected one group size and metadata format")
    group, compact = modes.pop()
    meta = {
        "format": FORMAT,
        "layout": json.dumps(
            {
                "plan": [[a.bits, b.bits] for a, b in pairs],
                "group": group,
                "compact": compact,
                "ple_bits": table.bits,
                "dense": getattr(model, "_gb10_dense", None),
            }
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / "weights.safetensors"
        # Pre-touch CPU pages before the large device-to-host transfers on UMA.
        state = {}
        for name, value in model.state_dict().items():
            host = torch.zeros_like(value, device="cpu")
            host.copy_(value)
            state[name] = host
        save_file(state, str(staged), metadata=meta)
        staged.chmod(0o600)
        os.link(staged, path)


@torch.inference_mode(False)
@torch.no_grad()
def load_cache(root, path):
    """Use the original snapshot's configuration and a local converted tensor file."""
    from safetensors import safe_open

    device = torch.device("cuda", torch.cuda.current_device())
    with safe_open(path, framework="pt", device="cpu") as file:
        meta = file.metadata() or {}
        if meta.get("format") != FORMAT:
            raise ValueError("Expected a gb10-qwen4-lowbit cache")
        spec = json.loads(meta["layout"])
        plan = layout(spec["plan"])
        group, compact = spec["group"], spec["compact"]
        if type(compact) is not bool or group not in (32, 64, 128):
            raise ValueError("Unsupported metadata")
        for bits in sorted({width for pair in plan for width in pair}):
            qualify(device, bits, group, compact)
        qualify_embedding(device, spec["ple_bits"])
        model = _blank(Path(root), device)
        layers = model.model.language_model.layers
        for layer, pair in zip(layers, plan):
            up, down = [
                Packed(shape, b, group, "meta", compact=compact)
                for shape, b in zip(PROJECTIONS, pair)
            ]
            layer.mlp.experts = PackedExperts(layer.mlp.experts, up, down)
        layers[1].ple.ple_embedding.ngram_embedding = PackedEmbedding(
            ROWS, spec["ple_bits"], "meta"
        )
        mode = spec.get("dense")
        linear.install(model, mode, linear.prepare(model, mode, device, empty=True))
        expected = model.state_dict()
        if set(file.keys()) != set(expected):
            raise ValueError("Unexpected cached tensor names")
        for name, t in expected.items():
            value = file.get_tensor(name)
            if value.shape != t.shape or value.dtype != t.dtype:
                raise ValueError(f"Invalid cached tensor {name}")
            # Stage CPU mappings in bounded copies, even for the large table.
            data = torch.empty_like(t, device=device)
            for dest, src in zip(
                data.flatten().split(2**26), value.flatten().split(2**26)
            ):
                dest.copy_(src.clone())
            parent, key = name.rsplit(".", 1)
            module = model.get_submodule(parent)
            if key in module._parameters:
                data = torch.nn.Parameter(data, requires_grad=False)
            setattr(module, key, data)
        for parent, key in linear.targets(model, mode):
            proj = getattr(parent, key)
            proj._storage = proj._signature()
        for layer in layers:
            packed = layer.mlp.experts
            packed._storage = packed._signature()
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Incomplete cache")
    return model.eval()
