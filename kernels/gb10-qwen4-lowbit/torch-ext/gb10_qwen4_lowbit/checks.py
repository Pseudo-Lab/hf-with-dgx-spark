"""Constrain optimized execution to the backend whose BF16 order we test."""

from contextvars import ContextVar
from functools import cache
from importlib.metadata import version
from threading import Lock
from types import SimpleNamespace

import torch
import triton

from . import kernels as ops
from . import lossless
from .packing import pack

_CAPTURING = ContextVar("gb10_lowbit_capturing", default=False)
QUALIFIED = set()
_LOCK = Lock()
PROJECTIONS = ((256, 1024, 2048), (256, 2048, 512))


@cache
def installed(device):
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (12, 1)
        and torch.cuda.get_device_name(device) == "NVIDIA GB10"
        and str(torch.__version__) == "2.14.1+cu130"
        and torch.version.git_version == "5c4886908584029761b579af026dcfb627c84070"
        and triton.__version__ == "3.8.0"
        and version("nvidia-cublas") == "13.1.1.3"
        and version("transformers") == "5.27.1"
    )


def supported(device):
    return (
        installed(device)
        and device.index == torch.cuda.current_device()
        and not torch.is_grad_enabled()
        and not torch.is_autocast_enabled("cuda")
        and not torch.compiler.is_compiling()
        and not torch.are_deterministic_algorithms_enabled()
        and torch.backends.cuda.preferred_blas_library() == torch._C._BlasBackend.Cublas
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and (_CAPTURING.get() or not torch.cuda.is_current_stream_capturing())
    )


def _dispatch(device):
    from transformers.integrations.moe import get_best_experts_implementation

    # Shape-only views. The auto heuristic reads dtype and numel, never values.
    base = torch.empty((), device=device, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        has_gate=True,
        gate_up_proj=base.expand(PROJECTIONS[0]),
        down_proj=base.expand(PROJECTIONS[1]),
    )
    for rows in (*range(1, 14), 32, 512, 8192):
        impl = get_best_experts_implementation(
            layer, base.expand(rows, 2048), base.expand(rows, 8)
        )
        if impl != ("batched_mm" if rows <= 12 else "grouped_mm"):
            raise RuntimeError("Unexpected Transformers expert dispatch")


def _same(value, expected):
    if (
        value.dtype != torch.bfloat16
        or value.shape != expected.shape
        or not torch.equal(value.view(torch.int16), expected.view(torch.int16))
    ):
        raise RuntimeError("GB10 projection failed a bitwise preflight check")


@torch.inference_mode()
def _check(
    device,
    bits,
    group,
    compact,
    fragments=False,
    trellis=False,
    cyclic=False,
    scheme=None,
    h16_table=False,
    rust_words=False,
    h16_shared=False,
):
    _dispatch(device)
    gen = torch.Generator(device=device).manual_seed(919)

    def random(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen)

    # Include both sides of each observed grouped GEMM boundary. Exercise
    # all 8×16 subtiles, not only the first output in a group.
    counts = [
        0,
        1,
        2,
        3,
        4,
        8,
        9,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        31,
        32,
        33,
        47,
        64,
        65,
        79,
        80,
        81,
        96,
        255,
    ]
    ids = torch.repeat_interleave(
        torch.arange(len(counts), device=device), torch.tensor(counts, device=device)
    )
    _, plan = ops.schedule(ids)
    for _, m, k in PROJECTIONS:
        w = random(len(counts), m, k)
        if bits != 16:
            if bits == 12:
                ref = w
                w = lossless.encode(w)
                _same(w.reference(), ref)
            else:
                if trellis:
                    from .trellis import pack as trellis_pack

                    prior = torch.ones(
                        len(counts), k, device=device, dtype=torch.float32
                    )
                    w = trellis_pack(w, bits, group, prior, cyclic=cyclic)
                    # Both signs are legal in the FP16 scale slot of a
                    # trellis cache, including across a 128-value panel.
                    w.scale.view(-1)[::2].neg_()
                    if scheme is not None:
                        from .parity import Coded

                        w = Coded.empty(w, scheme)
                        w.code.random_(-(1 << 31), 1 << 31, generator=gen)
                        if w.tag.numel():
                            w.tag.random_(0, 256, generator=gen)
                else:
                    w = pack(w, bits, group=group, compact=compact)
                ref = w.reference()
            if fragments:
                if scheme is not None:
                    from . import hproj

                    hproj.transform(w, table=h16_table, shared=h16_shared)
                    if h16_shared:
                        _same(hproj.audit_weights(w), ref)
                elif rust_words:
                    from . import w3

                    w3.transform(w, allow_w2=bits == 2)
                    _same(w3.audit_weights(w), ref)
                else:
                    (ops.loss_frag if w.bits == 12 else ops.fragments).transform(w)
                _same(w.reference(), ref)
            _same(ops.unpack(w), ref)
            for rows in range(1, 13):
                labels = torch.arange(7, -1, -1, device=device).repeat(rows)
                x = random(rows if k == 2048 else rows * 8, k)
                v = x.repeat_interleave(8, 0) if k == 2048 else x
                expected = torch.bmm(ref[labels], v[:, :, None]).squeeze(-1)
                _same(
                    ops.project(x, w, labels, labels.sort() if rows >= 3 else None),
                    expected,
                )
                if fragments and (scheme is not None or rust_words) and rows > 1:
                    from . import front

                    mapped = front._gather(front.qualify(device), labels.view(rows, 8))
                    projector = w3 if rust_words else hproj
                    _same(projector.project(x, w, labels, mapped=mapped), expected)
                del expected
        else:
            ref = w
        x = random(ids.numel(), k)
        _same(
            ops.grouped(x, w, plan),
            torch.nn.functional.grouped_mm(
                x, ref.transpose(1, 2), offs=plan[0][: len(counts)]
            ),
        )
        del ref, w


def qualify(
    device,
    bits,
    group,
    compact=False,
    *,
    fragments=False,
    trellis=False,
    cyclic=False,
    scheme=None,
    h16_table=False,
    rust_w3=False,
    rust_w2=False,
    h16_shared=False,
):
    if not supported(device):
        raise RuntimeError("Expected the pinned GB10 BF16 inference environment")
    key = (device, bits, group, compact) + ((True,) if fragments else ())
    if type(cyclic) is not bool or (cyclic and not trellis):
        raise ValueError("Circular paths require trellis weights")
    if trellis:
        if bits not in (2, 3) or group not in (64, 128):
            raise ValueError("Unsupported trellis qualification")
        key = (device, bits, group, False, fragments, True) + (
            (True,) if cyclic else ()
        )
    if scheme is not None:
        if (
            not cyclic
            or group != 128
            or (fragments and (bits != 3 or scheme != "h16"))
            or type(scheme) is not str
            or scheme not in ("e4", "h16")
        ):
            raise ValueError("Use a 128-wide cyclic projection for parity weights")
        key = (*key, scheme)
    if type(h16_table) is not bool or (
        h16_table and not (fragments and scheme == "h16")
    ):
        raise ValueError("The H16 table requires W3 H16 fragments")
    if type(h16_shared) is not bool or (
        h16_shared and not (fragments and scheme == "h16" and not h16_table)
    ):
        raise ValueError("Shared H16 requires W3 H16 fragments without a Walsh table")
    if h16_shared:
        key = (*key, False, False, True)
    if h16_table:
        key = (*key, True)
    if type(rust_w3) is not bool or (
        rust_w3
        and not (fragments and cyclic and bits == 3 and group == 128 and scheme is None)
    ):
        raise ValueError("Rust W3 requires uncorrected cyclic 128-column W3 fragments")
    if type(rust_w2) is not bool or (
        rust_w2
        and not (fragments and cyclic and bits == 2 and group == 128 and scheme is None)
    ):
        raise ValueError("Rust W2 requires uncorrected cyclic 128-column W2 fragments")
    if rust_w3 or rust_w2:
        key = (*key, None, False, True)
    with _LOCK:
        if key not in QUALIFIED:
            _check(*key)
            QUALIFIED.add(key)
