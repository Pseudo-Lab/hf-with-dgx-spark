"""Rust device kernels for *proposals* only. No target verifies itself here."""

import ctypes
from functools import cache
from pathlib import Path

import torch

_WIDTH = 2048
_GROUPS = (128, 256)


def _checked(result):
    from cuda.bindings import driver as cu

    status, *values = result
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"GB10 CUDA driver failed with {status!r}")
    return values[0] if values else None


@cache
def _functions(context, index):
    from cuda.bindings import driver as cu

    if not context or index != torch.cuda.current_device():
        raise RuntimeError("A current PyTorch CUDA context is required")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prepare a BinaryDraft before capturing a graph")
    ptx = Path(__file__).with_name("device.ptx").read_bytes()
    module = _checked(cu.cuModuleLoadData(ptx + b"\0"))
    # Keep the module live for graphs even if a caller drops its Python handle.
    names = [
        name
        for group in _GROUPS
        for name in [f"input{group}", *(f"rank{group}_{d}" for d in range(1, 9))]
    ]
    return module, {
        name: _checked(cu.cuModuleGetFunction(module, name.encode("ascii")))
        for name in names
    }


def _launch(function, blocks, threads, stream, *tensors):
    from cuda.bindings import driver as cu

    args = (ctypes.c_uint64 * len(tensors))(*(t.data_ptr() for t in tensors))
    ptrs = (ctypes.c_void_p * len(args))(
        *(ctypes.addressof(args) + 8 * i for i in range(len(args)))
    )
    _checked(
        cu.cuLaunchKernel(
            function, blocks, 1, 1, threads, 1, 1, 0, stream, ctypes.addressof(ptrs), 0
        )
    )


def _pack(weight, group):
    # Layout for MMA m16n8k32. A byte holds the same K mod 4 bit for
    # two consecutive K32 fragments, four bit planes per fragment.
    codes = []
    scales = []
    shifts = torch.arange(8, device=weight.device, dtype=torch.uint8)
    for block in weight.split(4096):
        a = (block >= 0).view(-1, 2, 8, _WIDTH // 64, 2, 2, 4, 4)
        bits = a.permute(0, 3, 4, 5, 1, 2, 6, 7).contiguous().view(-1, 8, 128)
        plane = (bits.to(torch.uint8) << shifts[None, :, None]).sum(
            1, dtype=torch.int32
        )
        codes.append(plane.to(torch.uint8).view(torch.int32))
        scale = block.float().abs().view(-1, 16, _WIDTH // group, group).mean(-1)
        scales.append(scale.transpose(1, 2).contiguous())
    return torch.cat(codes), torch.cat(scales)


def _stamp(tensor):
    return (
        id(tensor),
        tensor.device,
        tensor.shape,
        tensor.dtype,
        tensor.stride(),
        tensor.data_ptr(),
        tensor._version,
    )


class BinaryDraft(torch.nn.Module):
    """One sign bit per weight and one FP32 magnitude per group. Inference only.

    Use the result for draft retrieval. Its BF16 scores are a lossy
    approximation, never target logits. Activations must be bounded finite
    BF16 values. Inputs use a separate dynamic signed INT8 scale per group.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, weight, *, group=256):
        super().__init__()
        if not (
            isinstance(weight, torch.Tensor)
            and weight.layout == torch.strided
            and weight.ndim == 2
            and 32 <= weight.size(0) <= 1048576
            and weight.size(0) % 32 == 0
            and weight.size(1) == _WIDTH
            and type(group) is int
            and group in _GROUPS
            and weight.is_cuda
            and weight.device.index == torch.cuda.current_device()
            and weight.is_contiguous()
            and not weight.is_neg()
            and weight.dtype == torch.bfloat16
        ):
            raise ValueError(
                "Expected contiguous BF16 [M,2048], 32 <= M <= 2**20, M divisible by 32, group 128 or 256"
            )
        device = weight.device
        if (
            torch.cuda.get_device_capability(device) != (12, 1)
            or torch.cuda.get_device_name(device) != "NVIDIA GB10"
        ):
            raise ValueError("Expected NVIDIA GB10 (SM 12.1)")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Pack weights before capturing a graph")
        if not bool((weight.abs() <= 65536).all()):
            raise ValueError("Expected finite BF16 weights within +/-65536")
        from cuda.bindings import driver as cu

        self._context = int(_checked(cu.cuCtxGetCurrent()))
        _, self._code = _functions(self._context, device.index)
        self.rows = weight.size(0)
        self.group = group
        words, scales = _pack(weight, group)
        self.register_buffer("words", words)
        self.register_buffer("scales", scales)
        self.eval()
        self._ready = self._state()

    def _state(self):
        return (self.rows, self.group, _stamp(self.words), _stamp(self.scales))

    @property
    def nbytes(self):
        return self.words.nbytes + self.scales.nbytes

    def project(self, x):
        from cuda.bindings import driver as cu

        if not (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and type(self.group) is int
            and type(self.rows) is int
            and isinstance(x, torch.Tensor)
            and x.layout == torch.strided
            and x.ndim >= 1
            and x.size(-1) == _WIDTH
            and 1 <= x.numel() // _WIDTH <= 8
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and not x.is_neg()
            and x.device == self.words.device
            and x.device.index == torch.cuda.current_device()
            and self._state() == self._ready
            and int(_checked(cu.cuCtxGetCurrent())) == self._context
        ):
            raise ValueError(
                "Use the unmodified draft on its original device with 1..8 contiguous BF16 rows in no_grad"
            )
        d = x.numel() // _WIDTH
        n = d * (_WIDTH // self.group)
        stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        q = x.new_empty((d, _WIDTH), dtype=torch.int8)
        scale = x.new_empty(n, dtype=torch.float32)
        offset = x.new_empty(n, dtype=torch.int32)
        result = x.new_empty((d, self.rows))
        _launch(self._code[f"input{self.group}"], n, 32, stream, x, q, scale, offset)
        _launch(
            self._code[f"rank{self.group}_{d}"],
            self.rows // 32,
            64,
            stream,
            self.words,
            self.scales,
            q,
            scale,
            offset,
            result,
        )
        return result

    forward = project
