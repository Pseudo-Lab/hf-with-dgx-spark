"""Make one GB10 inference model from verified cyclic-W3 and P4 local sources.

Both inputs come from the same Qwen4 revision and share all non-expert
weights. Only the W3 copy of those weights is materialized. Verify file
digests before loading, then keep no source mappings or reference tensors.
"""

import hashlib
from pathlib import Path

import torch

from . import checks, microscale, mixed, trellis
from .cache import MICRO, _check_micro, load_cache
from .dense import prepare_
from .loader import PREFIX
from .model import PackedExperts


def widths(mask):
    """Order: layer-major, expert-minor. Bit one selects gate+up, bit zero down."""
    if (
        type(mask) not in (tuple, list)
        or len(mask) != 40 * 256
        or any(type(x) is not int or x not in range(4) for x in mask)
    ):
        raise ValueError("Expected 40 x 256 expert masks in 0..3")
    return tuple(
        tuple(3 + ((x >> bit) & 1) for x in mask[i : i + 256])
        for i in range(0, len(mask), 256)
        for bit in (1, 0)
    )


def verify(paths, hashes):
    if (
        len(paths) != 2
        or type(hashes) not in (tuple, list)
        or len(hashes) != 2
        or any(
            type(x) is not str or len(x) != 64 or set(x) - set("0123456789abcdef")
            for x in hashes
        )
    ):
        raise ValueError("Supply the two lowercase SHA-256 digests, W3 then P4")
    for name, sha in zip(paths, hashes, strict=True):
        with Path(name).open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != sha:
                raise ValueError("Different W3 or P4 file")


def header(file):
    import json

    meta = file.metadata() or {}
    if meta.get("format") != MICRO:
        raise ValueError("Use a complete P4 cache")
    _check_micro(json.loads(meta["layout"]), [[4, 4]] * 40)


@torch.inference_mode()
def load_expert_mix(root, cyclic, p4, mask, *, hashes):
    """Verify two local portable caches and return an already prepared model.

    Use immutable private source files with known hashes. Pass the result
    straight to decoder(). The mask selects only the expert weights. No
    scores, prompts or labels are inputs to inference.
    """
    from safetensors import safe_open

    plan = widths(mask)
    verify((cyclic, p4), hashes)
    with safe_open(p4, framework="pt", device="cpu") as payload:
        header(payload)
        model = load_cache(root, cyclic)
        layers = model.model.language_model.layers
        if (
            getattr(model, "_gb10_dense", None) != "hybrid"
            or layers[1].ple.ple_embedding.ngram_embedding.bits != 3
            or any(
                type(w) is not trellis.Expert
                or w.bits != 3
                or not w.cyclic
                or w.group != 128
                for layer in layers
                for w in (layer.mlp.experts.up, layer.mlp.experts.down)
            )
        ):
            raise ValueError(
                "Use the complete cyclic W3 cache with W3 PLE and hybrid dense projections"
            )
        dev = layers[0].mlp.experts.up.low.device
        if not checks.supported(dev):
            raise ValueError("Use the pinned GB10 environment")
        microscale.qualify(dev)
        prepare_(model, rust_w3=True)
        for i, layer in enumerate(layers):
            old = layer.mlp.experts
            matrices = []
            for side, key in enumerate(("up", "down")):
                words = payload.get_tensor(f"{PREFIX}{i}.mlp.experts.{key}.low")
                matrices.append(
                    mixed.select(getattr(old, key), words, plan[i * 2 + side])
                )
            layer.mlp.experts = PackedExperts(old, *matrices)
    return model.eval()
