"""Read native lane-ordered INT8 weights for QKV, Z and attention output.

Only the layout changes with the number of positions. No quantization of
activations or new packing of attention weights is performed during decode.
"""

from functools import cache

import torch

from . import front, pairs, signed, symmetric

# (input columns, live rows) -> (computed rows, activation pack, warps).
# Odd unpadded widths read the last row independently.
PLANS = {
    (2048, 1): (1, 1, 8),
    (2048, 2): (2, 1, 4),
    (2048, 3): (3, 1, 2),
    (2048, 4): (4, 2, 4),
    (2048, 5): (6, 2, 4),
    (2048, 6): (6, 2, 2),
    (2048, 7): (8, 8, 2),
    (2048, 8): (8, 2, 4),
    (4096, 1): (1, 1, 4),
    (4096, 2): (2, 2, 1),
    (4096, 3): (4, 8, 4),
    (4096, 4): (4, 8, 4),
    (4096, 5): (6, 8, 1),
    (4096, 6): (6, 2, 4),
    (4096, 7): (8, 8, 8),
    (4096, 8): (8, 8, 8),
}
NAMES = tuple(f"byte_{k}_{n}" for k, n in PLANS)


def supports(x):
    k = x.size(-1)
    return (k, x.numel() // k) in PLANS


def project(binding, x, first, second=None):
    if x.ndim not in (2, 3) or x.shape[-1] not in (2048, 4096):
        raise ValueError("Expected an attention projection")
    k = x.shape[-1]
    n = x.numel() // k
    if not (
        binding is not None
        and (k, n) in PLANS
        and x.is_cuda
        and x.is_contiguous()
        and not x.is_neg()
        and x.dtype == torch.bfloat16
        and (second is not None) == (k == 2048)
    ):
        raise ValueError("Expected qualified BF16 attention rows")
    signed._validate(first, signed.Q if k == 2048 else signed.OUT, x.device)
    if second is not None:
        signed._validate(second, signed.Z, x.device)
    width, size, warps = PLANS[k, n]
    packed = x if size == 1 else pairs._pack_words(x, n, k, width, size)
    if packed.data_ptr() % (2 * size) or not packed.is_contiguous():
        raise ValueError("Misaligned attention input")
    rows = 8192 if k == 2048 else 2048
    m = rows + (4096 if second is not None else 0)
    dst = x.new_empty(width * m)
    other = second if second is not None else first
    _, functions, launch = binding
    key = f"byte_{k}_{n}"
    front._hit(key)
    launch(
        functions[key],
        m // (2 * warps),
        32 * warps,
        packed,
        first.low,
        first.scale,
        other.low,
        other.scale,
        dst,
    )
    a = dst[: rows * width].view(width, rows)[:n].view(*x.shape[:-1], rows)
    if second is None:
        return a
    b = dst[rows * width :].view(width, 4096)[:n].view(*x.shape[:-1], 4096)
    return a, b


@cache
@torch.inference_mode()
def _check(context, index):
    device = torch.device("cuda", index)
    binding = (*front._functions(context, index), front._launch)
    rng = torch.Generator(device=device).manual_seed(31214)

    def matrix(shape):
        w = symmetric.Symmetric(shape, device)
        w.low.random_(-128, 128, generator=rng)
        w.scale.uniform_(1e-5, 0.1, generator=rng)
        w.scale[0, 0].fill_(2**-24)
        w.low[0, 1].zero_()
        w.scale[0, 2].fill_(65504)
        w.scale[0, 3].fill_(0.006031)
        dense = w.reference().view(-1, shape[-1])
        symmetric.transform(w, fragments=False)
        return w, dense

    for k in (2048, 4096):
        x = torch.randn(8, k, dtype=torch.bfloat16, device=device, generator=rng)
        x[-1].zero_()
        raw = [
            matrix(shape)
            for shape in ((signed.Q, signed.Z) if k == 2048 else (signed.OUT,))
        ]
        gold = [
            torch.cat([torch.nn.functional.linear(row, w) for row in x.split(1)])
            for _, w in raw
        ]
        for n in range(1, 9):
            if (k, n) not in PLANS:
                continue
            parts = project(binding, x[:n], *[p for p, _ in raw])
            for out, ref in zip(parts if k == 2048 else (parts,), gold, strict=True):
                if not torch.equal(out.view(torch.int16), ref[:n].view(torch.int16)):
                    raise RuntimeError("Byte attention preflight mismatch")
    return True


def qualify(text):
    from cuda.bindings import driver as cu

    dev = text.embed_tokens.weight.device
    if front.qualify(dev) is None:
        raise RuntimeError("Expected a qualified GB10 before capture")
    status, ctx = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or not int(ctx):
        raise RuntimeError("Missing GB10 context")
    finite = []
    for layer in text.layers:
        if layer.layer_type == "linear_attention":
            op = layer.linear_attn
            specs = (
                (op.in_proj_qkv, signed.Q),
                (op.in_proj_z, signed.Z),
                (op.out_proj, signed.OUT),
            )
        else:
            specs = ((layer.self_attn.o_proj, signed.OUT),)
        for owner, shape in specs:
            weight = owner.packed
            signed._validate(weight, shape, dev)
            finite.append((torch.isfinite(weight.scale) & (weight.scale > 0)).all())
    if len(finite) != 100 or not torch.stack(finite).all():
        raise ValueError("Expected 100 finite positive INT8 scale tables")
    return _check(int(ctx), dev.index)
