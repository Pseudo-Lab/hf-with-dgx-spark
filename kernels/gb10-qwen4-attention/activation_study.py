"""Compare FP32 Gated DeltaNet decay for every BF16 input on the pinned weights."""

import json

import torch
import triton
import triton.language as tl
from safetensors import safe_open
from triton.language.extra.cuda import libdevice


@triton.jit
def _candidate(A, Log, Bias, Softplus, G, Decay, LIB: tl.constexpr):
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    a = tl.load(A + idx // 32).to(tl.float32)
    log = tl.load(Log + idx % 32).to(tl.float32)
    x = a + tl.load(Bias + idx % 32).to(tl.float32)
    if LIB:
        sp = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
        g = -libdevice.exp(log) * sp
        decay = libdevice.exp(g)
    else:
        sp = tl.where(x > 20.0, x, libdevice.log1p(tl.exp(x)))
        g = -tl.exp(log) * sp
        decay = tl.exp(g)
    tl.store(Softplus + idx, sp)
    tl.store(G + idx, g)
    tl.store(Decay + idx, decay)


def coefficients(root):
    weights = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    for layer in range(40):
        prefix = f"model.language_model.layers.{layer}.linear_attn."
        if prefix + "A_log" not in weights:
            continue
        row = []
        for name in ("A_log", "dt_bias"):
            key = prefix + name
            with safe_open(root / weights[key], framework="pt", device="cpu") as f:
                value = f.get_tensor(key).clone().cuda()
            if value.dtype != torch.bfloat16 or value.shape != (32,):
                raise RuntimeError("Unexpected Gated DeltaNet coefficients")
            row.append(value)
        yield layer, *row


def _differences(ref, got):
    bad = ref.view(torch.int32) != got.view(torch.int32)
    total = torch.count_nonzero(bad).item()
    # Split off infinities and NaNs in the BF16 input, including both signs.
    special = sum(
        torch.count_nonzero(bad[i : i + 128]).item() for i in (0x7F80, 0xFF80)
    )
    return total, total - special


@torch.inference_mode()
def survey(root, decay):
    """Hold heads and inputs fixed, including infinities and all NaN payloads."""
    rows = []
    variants = (
        ("triton", False, False),
        ("libdevice", True, False),
        ("libdevice_fma", True, True),
    )
    inputs = (
        torch.arange(65536, dtype=torch.int32, device="cuda")
        .short()
        .view(torch.bfloat16)
    )
    for index, log, bias in coefficients(root):
        sp = torch.nn.functional.softplus(inputs[:, None].float() + bias)
        g = -log.float().exp() * sp
        expected = g.exp()
        out = [torch.empty_like(g) for _ in range(3)]
        counts = {}
        for name, lib, fuse in variants:
            _candidate[(expected.numel() // 256,)](
                inputs, log, bias, *out, lib, enable_fp_fusion=fuse
            )
            differences = [
                _differences(ref, got)
                for ref, got in zip((sp, g, expected), out, strict=True)
            ]
            counts[name] = {
                "softplus": differences[0][0],
                "g": differences[1][0],
                "decay": differences[2][0],
                "decay_finite_input": differences[2][1],
            }
        compressed = decay._make(log, bias)
        if compressed is None:
            raise RuntimeError(f"Cannot compress layer {index}")
        table, idx = compressed
        bad, _ = _differences(expected, table.index_select(0, idx))
        if bad:
            raise RuntimeError(f"Decay mismatch in layer {index}")
        rows.append(
            {
                "layer": index,
                "different": counts,
                "compressed_different": bad,
                "elements": expected.numel(),
                "compressed_bytes": table.nbytes,
            }
        )
    if len(rows) != 30:
        raise RuntimeError("Expected all 30 Gated DeltaNet layers")
    return {
        "layers": rows,
        "patterns": inputs.numel(),
        "heads": 32,
        "index_bytes": idx.nbytes,
    }
