"""Groupwise weight packing and dynamic input scaling for proposal layers."""

from functools import cache

import torch

from .dispatch import _checked, _functions, _launch, _stamp


@cache
def _kernels(context, index):
    from cuda.bindings import driver as cu

    module, _ = _functions(context, index)
    names = ["act128"] + [
        f"block{k}_{bits}_{warps}"
        for k, warps in ((2048, 4), (2048, 8), (4096, 8), (6144, 8))
        for bits in (4, 8)
    ]
    return {
        name: _checked(cu.cuModuleGetFunction(module, name.encode("ascii")))
        for name in names
    }


def _pack(weight, bits):
    k = weight.shape[1]
    bound = (1 << (bits - 1)) - 1
    tables, scales = [], []
    for chunk in weight.split(2048):
        w = chunk.float().view(len(chunk), k // 128, 128)
        s = (w.abs().amax(-1) / bound).clamp_min_(1e-12)
        q = (w.abs() / s[..., None] + 0.5).clamp_max_(bound).to(torch.int8)
        q *= w.sign().to(torch.int8)
        # [tile, row hi, row lo, group, K32, K16, K4, byte]
        # becomes a vector of four words for each lane of m16n8k32.
        v = q.view(-1, 2, 8, k // 128, 4, 2, 4, 4)
        v = v.permute(0, 3, 4, 2, 6, 5, 1, 7)
        if bits == 4:
            hi, lo = v.unbind(5)
            v = (hi << 4) | (lo & 15)
            s *= 1.0 / 16
        tables.append(v.contiguous().view(torch.int32).flatten())
        scales.append(s.view(-1, 16, k // 128).transpose(1, 2))
    return torch.cat(tables), torch.cat(scales).contiguous()


class BlockLinear(torch.nn.Module):
    """Apply a signed W4A8 or W8A8 draft projection to eight BF16 rows.

    The scales of each group of 128 inputs are computed anew. Only auxiliary
    proposals may use this approximation. Inputs must be finite, with
    absolute values <= 2**32. The fast path does not scan or synchronize.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, weight, *, bits=4):
        super().__init__()
        if not (
            type(bits) is int
            and bits in (4, 8)
            and isinstance(weight, torch.Tensor)
            and weight.layout == torch.strided
            and weight.ndim == 2
            and 16 <= weight.size(0) <= 65536
            and weight.size(0) % 16 == 0
            and weight.size(1) in (2048, 4096, 6144)
            and weight.is_cuda
            and weight.device.index == torch.cuda.current_device()
            and weight.dtype == torch.bfloat16
            and weight.is_contiguous()
            and not weight.is_neg()
        ):
            raise ValueError(
                "Use a contiguous GB10 BF16 matrix [M,K], M=16..65536 divisible by 16,"
                " K=2048, 4096 or 6144, and bits=4 or 8"
            )
        if (
            torch.cuda.get_device_capability(weight.device) != (12, 1)
            or torch.cuda.get_device_name(weight.device) != "NVIDIA GB10"
        ):
            raise ValueError("Expected NVIDIA GB10 (SM 12.1)")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Pack projections before graph capture")
        if not bool((weight.abs() <= 65536).all()):
            raise ValueError("Expected finite BF16 weights within +/-65536")
        from cuda.bindings import driver as cu

        self._context = int(_checked(cu.cuCtxGetCurrent()))
        self._code = _kernels(self._context, weight.device.index)
        self.rows, self.k = weight.shape
        self.bits = bits
        # The combined gate and up projection already provides many tiles.
        self.warps = 4 if self.k == 2048 and self.rows >= 8192 else 8
        words, scales = _pack(weight, bits)
        self.register_buffer("words", words)
        self.register_buffer("scales", scales)
        self.eval()
        self._ready = self._state()

    @property
    def nbytes(self):
        return self.words.nbytes + self.scales.nbytes

    def _state(self):
        return (
            self.k,
            self.rows,
            self.bits,
            self.warps,
            _stamp(self.words),
            _stamp(self.scales),
        )

    def forward(self, x):
        from cuda.bindings import driver as cu

        if not (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and all(type(t) is int for t in (self.rows, self.k, self.bits, self.warps))
            and isinstance(x, torch.Tensor)
            and x.layout == torch.strided
            and x.ndim >= 2
            and x.size(-1) == self.k
            and x.numel() == 8 * self.k
            and x.is_contiguous()
            and not x.is_neg()
            and x.dtype == torch.bfloat16
            and x.device == self.words.device
            and x.device.index == torch.cuda.current_device()
            and self._ready == self._state()
            and int(_checked(cu.cuCtxGetCurrent())) == self._context
        ):
            raise ValueError(
                "Use the original draft on its device with 8 contiguous BF16 rows in no_grad"
            )
        return _block8(self, x, self._code)


def _block8(op, x, code):
    """Eight independent rows, after the owning projection has validated all buffers."""
    from cuda.bindings import driver as cu

    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    q = x.new_empty(x.numel(), dtype=torch.int8)
    scale = x.new_empty(x.numel() // 128, dtype=torch.float32)
    y = x.new_empty((*x.shape[:-1], op.rows))
    _launch(code["act128"], scale.numel() // 4, 128, stream, x, q, scale)
    _launch(
        code[f"block{op.k}_{op.bits}_{op.warps}"],
        op.rows // 16,
        op.warps * 32,
        stream,
        op.words,
        op.scales,
        q,
        scale,
        y,
    )
    return y
