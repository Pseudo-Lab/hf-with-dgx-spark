"""Qwen4 MTP projections for one or more independent positions."""

from functools import cache

import torch

from .block import _block8, _kernels, _pack
from .dispatch import _checked, _functions, _launch, _stamp

# Matrix shape, number of warps and input row count.
_SHAPES = {
    (8192, 2048): ("q", 4, 1),
    (2048, 4096): ("o", 8, 1),
    (256, 1024, 2048): ("up", 4, 1),
    (256, 2048, 512): ("down", 2, 8),
}


@cache
def _resolve(context, index, name):
    from cuda.bindings import driver as cu

    module, _ = _functions(context, index)
    return _checked(cu.cuModuleGetFunction(module, name.encode("ascii")))


class DraftVector(torch.nn.Module):
    """An approximate Q/O or MoE projection for MTP proposals only.

    Accepts finite BF16 activations of magnitude at most 2**32. For routed
    projections supply 8 int64 route indices (0..255) per lane. Only the low byte of
    a route participates in the address calculation. There is no device
    synchronization on the fast path. Never use this as the target.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, weight, *, bits=4):
        super().__init__()
        from cuda.bindings import driver as cu

        if not (
            type(bits) is int
            and bits in (4, 8)
            and isinstance(weight, torch.Tensor)
            and weight.layout == torch.strided
            and tuple(weight.shape) in _SHAPES
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and not weight.is_neg()
            and weight.is_cuda
            and weight.device.index == torch.cuda.current_device()
            and torch.cuda.get_device_capability(weight.device) == (12, 1)
            and torch.cuda.get_device_name(weight.device) == "NVIDIA GB10"
        ):
            raise ValueError(
                "Expected a GB10 BF16 Qwen4 MTP projection and bits=4 or 8"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Pack projections before graph capture")
        if not bool((weight.abs() <= 65536).all()):
            raise ValueError("Expected finite BF16 weights within +/-65536")
        self.rows, self.k = weight.shape[-2:]
        self.routed = weight.ndim == 3
        self.bits = bits
        tag, self.warps, self.inputs = _SHAPES[tuple(weight.shape)]
        self._context = int(_checked(cu.cuCtxGetCurrent()))
        self._quantize = _kernels(self._context, weight.device.index)["act128"]
        self._kernel = _resolve(
            self._context, weight.device.index, f"vec_{tag}_{bits}_{self.warps}"
        )
        words, scales = _pack(weight.view(-1, self.k), bits)
        self.register_buffer("words", words)
        self.register_buffer("scales", scales)
        self.eval()
        self._ready = self._state()

    def _state(self):
        return (
            self.k,
            self.rows,
            self.bits,
            self.inputs,
            self.warps,
            self.routed,
            _stamp(self.words),
            _stamp(self.scales),
        )

    @property
    def nbytes(self):
        return self.words.nbytes + self.scales.nbytes

    def _validate(self, x, rows):
        from cuda.bindings import driver as cu

        if not (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and all(
                type(t) is int
                for t in (self.rows, self.k, self.bits, self.inputs, self.warps)
            )
            and type(self.routed) is bool
            and isinstance(x, torch.Tensor)
            and x.ndim >= 2
            and x.size(-1) == self.k
            and x.numel() == rows * self.k
            and x.device == self.words.device
            and x.device.index == torch.cuda.current_device()
            and x.layout == torch.strided
            and x.is_contiguous()
            and not x.is_neg()
            and x.dtype == torch.bfloat16
            and self._ready == self._state()
            and int(_checked(cu.cuCtxGetCurrent())) == self._context
        ):
            raise ValueError(
                "Use the unmodified MTP projection with contiguous BF16 inputs in no_grad"
            )

    def project_batch(self, x):
        """Share Q or O across four or eight MTP lanes at the original precision.

        The Rust block operator uses the same K128 groups, four K32 integer
        products per group and the original warp reduction order.
        Four lanes occupy one half of the block. Duplicate them into the unused
        columns to avoid allocating any dummy weights or changing the inputs.
        """
        if (
            self.routed
            or not isinstance(x, torch.Tensor)
            or x.ndim not in (2, 3)
            or x.size(0) not in (4, 8)
        ):
            raise ValueError(
                "Use four or eight single-position rows of an MTP Q or O projection"
            )
        n = x.size(0)
        self._validate(x, n)
        code = _kernels(self._context, x.device.index)
        rows = x if n == 8 else torch.cat((x, x))
        return _block8(self, rows, code)[:n]

    def project_routes(self, x, ids):
        """Use all eight route IDs in each of four or eight independent lanes.

        Inputs are contiguous BF16 [lanes, 2048] for gate/up and
        [8*lanes, 512] for down. Output rows follow flattened route order.
        """
        if not (
            self.routed
            and isinstance(ids, torch.Tensor)
            and ids.ndim == 2
            and ids.size(1) == 8
            and ids.size(0) in (4, 8)
            and isinstance(x, torch.Tensor)
            and x.ndim == 2
        ):
            raise ValueError("Use a matrix and four or eight rows of route IDs")
        return self._project(x, ids, ids.size(0))

    def forward(self, x, ids=None):
        return self._project(x, ids, 1)

    def _project(self, x, ids, lanes):
        from cuda.bindings import driver as cu

        if type(lanes) is not int or lanes not in ((1, 4, 8) if self.routed else (1,)):
            raise ValueError("Invalid MTP lane count")
        self._validate(x, lanes * self.inputs)
        if self.routed:
            if not (
                isinstance(ids, torch.Tensor)
                and ids.device == x.device
                and ids.dtype == torch.int64
                and ids.layout == torch.strided
                and ids.is_contiguous()
                and not ids.is_neg()
                and ids.numel() == lanes * 8
            ):
                raise ValueError("Expected 8 contiguous CUDA int64 expert IDs per lane")
            shape = (8 * lanes, self.rows)
        else:
            if ids is not None:
                raise ValueError("No route IDs for Q or O")
            ids = self.words
            shape = (*x.shape[:-1], self.rows)
        stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        q = x.new_empty(x.numel(), dtype=torch.int8)
        scale = x.new_empty(x.numel() // 128, dtype=torch.float32)
        y = x.new_empty(shape)
        _launch(self._quantize, scale.numel() // 4, 128, stream, x, q, scale)
        _launch(
            self._kernel,
            y.numel() // 16,
            self.warps * 32,
            stream,
            self.words,
            self.scales,
            q,
            scale,
            y,
            ids,
        )
        return y
