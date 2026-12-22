"""INT8 attention over two neighboring, independently cached stripes of requests."""

import torch

from . import front, pairs, signed
from .dense import PackedLinear

WIDTHS = (20, 24, 26, 28, 32)
NAMES = tuple(f"panel_i8_{k}_{d}" for k in (2048, 4096) for d in WIDTHS)
PAIRED = ("panel_i8_paired_2048_32", "panel_i8_paired_4096_32")
MIXED = tuple(f"panel_i8_mixed_{k}_{n}" for k in (2048, 4096) for n in (32, 128))
QUAD = ("panel_i8_quad_2048_128", "panel_i8_query_2048_128", "panel_i8_quad_4096_128")


def width(n):
    if type(n) is not int or not 17 <= n <= 32:
        raise ValueError("Use 17..32 independent attention rows")
    return next(d for d in WIDTHS if d >= n)


def _payload(op, shape, device):
    if type(op) is not PackedLinear or op.training or op._storage != op._signature():
        raise ValueError("Use the captured packed linear projection")
    signed._validate(op.packed, shape, device)
    return op.packed


def ready(runner):
    """Check the 110 original INT8 matrices once, before graph capture."""
    if len(runner.text.layers) != 40 or runner.front is None:
        raise ValueError("Expected all 40 Qwen4 layers and loaded CUDA Rust kernels")
    checks = []
    modules = []
    for i, layer in enumerate(runner.text.layers):
        if i in runner.prefixes:
            op = layer.self_attn
            matrices = ((op.q_proj, signed.Q), (op.o_proj, signed.OUT))
        else:
            op = layer.linear_attn
            matrices = (
                (op.in_proj_qkv, signed.Q),
                (op.in_proj_z, signed.Z),
                (op.out_proj, signed.OUT),
            )
        for linear, shape in matrices:
            w = _payload(linear, shape, runner.device)
            modules.append(linear)
            checks.append((torch.isfinite(w.scale) & (w.scale > 0)).all())
    if len(checks) != 110 or not torch.stack(checks).all():
        raise ValueError("Expected 110 positive finite INT8 scale tables")
    return modules


def project(binding, x, first, second=None, *, interleaved=False, quad=False):
    if not (
        binding is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.size(1) == 1
        and x.size(2) in (2048, 4096)
        and x.is_contiguous()
        and not x.is_neg()
    ):
        raise ValueError("Expected contiguous private BF16 attention rows")
    n, _, k = x.shape
    if type(interleaved) is not bool or (interleaved and n != 128):
        raise ValueError("Interleaved projections require exactly 128 rows")
    if type(quad) is not bool or (quad and not interleaved):
        raise ValueError("Four-channel projections require interleaved rows")
    d = 128 if interleaved else width(n)
    if k == 4096 and second is not None:
        raise ValueError("Attention output has only one matrix")
    w = _payload(first, signed.Q if k == 2048 else signed.OUT, x.device)
    z = _payload(second, signed.Z, x.device) if second is not None else w
    row = 8192 if k == 2048 else 2048
    m = row + (4096 if second is not None else 0)
    paired = interleaved or (d == 32 and front._PAIRED_PANEL.get())
    vector = 16 if paired or k == 4096 else 8
    packed = pairs._pack_words(x, n, k, d, vector)
    if not packed.is_contiguous() or packed.data_ptr() % (vector * 2):
        raise ValueError("Misaligned packed attention vector")
    # No padding reaches an attention operation or a cache. The original
    # lane-ordered weights are shared with projections of 1..16 positions.
    out = x.new_empty(m * d)
    stripes = 4 if interleaved else 1
    if quad:
        # Each warp handles eight outputs. QKV+Z shares the input across
        # 32 positions, Q and O across 16. There is no separate Z launch.
        channels = 8
        if second is not None:
            key, stripes, warps = QUAD[0], 4, 1
        else:
            key, stripes, warps = QUAD[1 if k == 2048 else 2], 8, 4
    elif interleaved:
        key = f"panel_i8_mixed_{k}_128"
        warps = 2 if second is None and k == 2048 else 4
        channels = 4
    elif paired and front._MIXED_PANEL.get():
        key = f"panel_i8_mixed_{k}_{d}"
        warps = 2 if k == 2048 else 1
        channels = 4
    elif paired:
        key = f"panel_i8_paired_{k}_{d}"
        warps = 8 if k == 2048 else 2
        channels = 4
    else:
        key = f"panel_i8_{k}_{d}"
        warps = 4 if k == 2048 else 2
        channels = 2
    _, functions, launch = binding
    front._hit(("z_" if second is not None else "") + key)
    launch(
        functions[key],
        m * stripes // (warps * channels),
        32 * warps,
        packed,
        w.low,
        w.scale,
        z.low,
        z.scale,
        out,
    )
    a = out[: row * d].view(d, 1, row)[:n]
    if second is None:
        return (a,)
    return a, out[row * d :].view(d, 1, 4096)[:n]


def _linked_flags(parts):
    if (
        len(parts) == 8
        and front._LINKED_LAYOUT.get()
        and all(t.size(0) == 16 for t in parts)
    ):
        return {"interleaved": True, "quad": front._LINKED_LAYOUT.get() == "quad"}
    return {}


def inputs(binding, op, ys, indexed):
    sizes = [x.size(0) for x in ys]
    flags = _linked_flags(ys)
    x = torch.cat(ys)
    result = (
        project(binding, x, op.q_proj, **flags)
        if indexed
        else project(binding, x, op.in_proj_qkv, op.in_proj_z, **flags)
    )
    return tuple(zip(*(y.split(sizes) for y in result), strict=True))


def outputs(binding, op, rows):
    (y,) = project(binding, torch.cat(rows), op, **_linked_flags(rows))
    return y.split([x.size(0) for x in rows])


def check_wave(runner, *, quad=False, modules=None):
    """Before capture, compare three real projections with the 32-way kernel."""
    from . import bf16_panel

    prepared = None
    if front._PREPARED_INT8.get():
        if not quad or modules is None or len(modules) != 110:
            raise ValueError("Prepared INT8 requires all 110 validated projections")
        prepared = bf16_panel._prepare(runner, modules, signed=True)
    first = runner.text.layers[0].linear_attn
    other = runner.text.layers[3].self_attn
    checks = []
    with front.paired_panel(mixed=True):
        for k, ops in (
            (2048, (first.in_proj_qkv, first.in_proj_z)),
            (2048, (other.q_proj,)),
            (4096, (other.o_proj,)),
        ):
            vals = torch.arange(128 * k, device=runner.device)
            x = (((vals * 31) % 523 - 261) / 128).bfloat16().view(128, 1, k)
            x[30::32].fill_(-0.0)
            x[31::32] *= 2.0**-131
            expected = [project(runner.front, a, *ops) for a in x.split(32)]
            test = (
                project(runner.front, x, *ops, interleaved=True, quad=quad)
                if prepared is None
                else bf16_panel._project(runner.front, x, *ops, prepared=prepared)
            )
            for got, bands in zip(test, zip(*expected, strict=True), strict=True):
                checks.append(
                    (got.view(torch.int16) == torch.cat(bands).view(torch.int16)).all()
                )
    if not torch.stack(checks).all():
        raise RuntimeError("Interleaved projections did not match the 32-row panels")
    return prepared
