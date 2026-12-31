"""Build a private causal DFlash2 Q8_0 draft for bloomery from pinned HF tensors.

The file format is little-endian GGUF v3. No tokenizer or target embeddings are
copied into a draft. Every source tensor is consumed once. Verify the result
independently with gguf-py using --audit before running it on the GB10.
"""

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

CONFIG = "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"
DRAFT = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
NAMES = {
    "fc.weight": "fc.weight",
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
    "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
    "hidden_norm.weight": "enc.output_norm.weight",
    "norm.weight": "output_norm.weight",
}
LAYER = {
    "attention_conv.base_kernel": "attn_conv_base",
    "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
    "input_layernorm.weight": "attn_norm.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp_conv.base_kernel": "ffn_conv_base",
    "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
}


def require(test, why):
    if not test:
        raise ValueError(why)


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def parameters(root):
    model = root / "model.safetensors"
    cfg = root / "config.json"
    require(
        hash_file(cfg) == CONFIG and hash_file(model) == DRAFT,
        "Wrong DFlash2 draft revision",
    )
    c = json.loads(cfg.read_bytes())
    extra = c["dflash_config"]
    require(
        c["is_causal"]
        and c["rope_is_neox_style"]
        and c["partial_rotary_factor"] == 1
        and extra["output_multiplier"] == 1.0,
        "Unsupported draft",
    )
    with model.open("rb") as f:
        h = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        offset = f.tell()
    h.pop("__metadata__", None)
    layers = c["num_hidden_layers"]
    names = {
        **NAMES,
        **{
            f"layers.{i}.{n}": f"blk.{i}.{v}"
            for i in range(layers)
            for n, v in LAYER.items()
        },
    }
    require(
        h.keys() == names.keys() and len(set(names.values())) == len(names) == 81,
        "Wrong tensor inventory",
    )
    require(all(t["dtype"] == "BF16" for t in h.values()), "Unexpected precision")
    # HF taps the output of zero-based layer i, bloomery reads the input
    # of layer i+1. Q/K use Neox order at both ends. No row permutation.
    taps = [i + 1 for i in extra["target_layer_ids"]]
    width, rem = divmod(h["fc.weight"]["shape"][1], len(taps))
    require(
        rem == 0 and width == 2048 and taps == [20, 24, 28, 32, 36],
        "Incorrect target taps",
    )
    entries = {
        "block_count": layers,
        "context_length": c["max_position_embeddings"],
        "embedding_length": c["hidden_size"],
        "feed_forward_length": c["intermediate_size"],
        "vocab_size": c["draft_vocab_size"],
        "attention.head_count": c["num_attention_heads"],
        "attention.head_count_kv": c["num_key_value_heads"],
        "attention.key_length": c["head_dim"],
        "attention.value_length": c["head_dim"],
        "attention.layer_norm_rms_epsilon": c["rms_norm_eps"],
        "attention.sliding_window": c["sliding_window"],
        "attention.sliding_window_pattern": [
            x == "sliding_attention" for x in c["layer_types"]
        ],
        "attention.causal": c["is_causal"],
        "hidden_activation": c["hidden_act"],
        "rope.freq_base": float(c["rope_theta"]),
        "rope.dimension_count": c["head_dim"],
        "target_layers": taps,
        "target_hidden_size": width,
        **{
            k: extra[k]
            for k in (
                "block_size",
                "conv_kernel_size",
                "conv_group_size",
                "selector_rank",
                "selector_top_k",
            )
        },
    }
    meta = {
        "general.architecture": "dflash",
        "general.quantization_version": 2,
        "general.file_type": 7,
        "tokenizer.ggml.mask_token_id": extra["mask_token_id"],
        **{"dflash." + k: v for k, v in entries.items()},
    }
    return model, offset, h, names, meta


def u(n):
    return struct.pack("<I", n)


def long_u(n):
    return struct.pack("<Q", n)


def string(s):
    b = s.encode()
    return long_u(len(b)) + b


def field(x):
    if isinstance(x, str):
        return u(8) + string(x)
    if isinstance(x, bool):
        return u(7) + struct.pack("<?", x)
    if isinstance(x, int):
        return u(4) + u(x)
    if isinstance(x, float):
        return u(6) + struct.pack("<f", x)
    require(
        isinstance(x, list) and x and all(type(y) is type(x[0]) for y in x),
        "Unexpected metadata type",
    )
    return u(9) + field(x[0])[:4] + long_u(len(x)) + b"".join(field(y)[4:] for y in x)


def rows(model, offset, h, names):
    import numpy as np

    for key, name in sorted(names.items(), key=lambda p: p[1]):
        t = h[key]
        a, b = t["data_offsets"]
        data = np.memmap(
            model, dtype="<u2", mode="r", offset=offset + a, shape=tuple(t["shape"])
        )
        require(data.nbytes == b - a, "Truncated BF16 tensor")
        x = (data.astype("<u4") << 16).view("<f4")
        require(np.isfinite(x).all(), "Non-finite draft weight")
        yield name, x


def q8(x):
    import numpy as np

    require(x.ndim == 2 and x.shape[1] % 32 == 0, "Expected 32-wide Q8 groups")
    a = x.reshape(-1, 32)
    step = np.abs(a).max(axis=1) / np.float32(127)
    inv = np.divide(np.float32(1), step, out=np.zeros_like(step), where=step != 0)
    y = a * inv[:, None]
    # GGML Q8_0 rounds the FP32 quotient to nearest with halves away
    # from zero, before storing the scale at FP16 precision.
    mag = np.abs(y)
    base = np.floor(mag)
    q = np.copysign(base + (mag - base >= np.float32(0.5)), y)
    require(np.abs(q).max() <= 127, "Q8 code outside [-127,127]")
    out = np.empty((len(step), 34), dtype=np.uint8)
    out[:, :2] = step.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.astype(np.int8).view(np.uint8)
    return out


def build(root, dest):
    import math

    require(sys.byteorder == "little", "Little-endian CPU required")
    model, offset, h, names, meta = parameters(root)
    header = b"GGUF" + u(3) + long_u(len(names)) + long_u(len(meta))
    for k, x in meta.items():
        header += string(k) + field(x)
    cursor = 0
    for key, name in sorted(names.items(), key=lambda p: p[1]):
        shape = h[key]["shape"]
        n = math.prod(shape)
        matrix = len(shape) == 2
        header += (
            string(name)
            + u(len(shape))
            + b"".join(map(long_u, reversed(shape)))
            + u(8 if matrix else 0)
            + long_u(cursor)
        )
        cursor += n // 32 * 34 if matrix else n * 4
        require(cursor % 32 == 0, "Unaligned payload")
    part = dest.with_suffix(".pending")
    with part.open("xb") as f:
        f.write(header)
        f.write(bytes(-len(header) % 32))
        start = f.tell()
        for _, x in rows(model, offset, h, names):
            (q8(x) if x.ndim == 2 else x).tofile(f)
        require(f.tell() == start + cursor, "Wrong GGUF length")
    os.link(part, dest)
    part.unlink()


def audit(root, dest):
    import gguf
    import numpy as np

    model, offset, h, names, meta = parameters(root)
    g = gguf.GGUFReader(dest)
    for k, v in meta.items():
        got = g.get_field(k).contents()
        require(
            got == (float(np.float32(v)) if isinstance(v, float) else v),
            "Wrong GGUF field " + k,
        )
    count = 0
    for (name, x), t in zip(rows(model, offset, h, names), g.tensors, strict=True):
        matrix = x.ndim == 2
        ref = gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0) if matrix else x
        require(
            t.name == name
            and int(t.tensor_type) == (8 if matrix else 0)
            and list(t.shape) == list(reversed(x.shape)),
            "Wrong tensor " + name,
        )
        require(ref.tobytes() == t.data.tobytes(), "Payload mismatch " + name)
        count += 1
    require(count == 81, "Expected 81 tensors")
    print("Verified all", count, "private draft tensors")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--audit", action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    (audit if a.audit else build)(a.root, a.dest)
    print(hash_file(a.dest), a.dest.stat().st_size)
