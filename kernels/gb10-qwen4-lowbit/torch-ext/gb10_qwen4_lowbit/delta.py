"""Vector reads for the two 32-row DeltaNet coefficient projections."""

from functools import cache

import torch

from . import checks, front


def _pack(w):
    # Eight consecutive coefficients consumed by one lane share a 16-byte load.
    return w.view(32, 8, 8, 32).transpose(2, 3).contiguous()


def _restore(w):
    return w.transpose(2, 3).contiguous().view(32, 2048)


def _validate(w, shape, device, alignment):
    if not (
        isinstance(w, torch.Tensor)
        and w.device == device
        and w.dtype == torch.bfloat16
        and w.layout == torch.strided
        and tuple(w.shape) == shape
        and w.is_contiguous()
        and not w.is_neg()
        and w.data_ptr() % alignment == 0
    ):
        raise ValueError("Expected a contiguous aligned DeltaNet BF16 tensor")


class Rows:
    def __init__(self, a, b, binding):
        device = a.device
        if binding is None or not checks.supported(device):
            raise ValueError("DeltaNet projection needs the qualified GB10")
        for w in (a, b):
            _validate(w, (32, 2048), device, 2)
        self.device = device
        self.binding = binding
        # Use tracked copies so that an in-place change invalidates graph replay.
        with torch.inference_mode(False), torch.no_grad():
            self.words = (_pack(a), _pack(b))
        self.nbytes = sum(t.nbytes for t in self.words)
        self._pinned = tuple((t, t.data_ptr(), t._version) for t in self.words)

    def ready(self):
        return len(self.words) == 2 and all(
            w is old and w.data_ptr() == ptr and w._version == version
            for w, (old, ptr, version) in zip(self.words, self._pinned, strict=True)
        )

    def project(self, x):
        if (
            not checks.supported(self.device)
            or x.ndim not in (2, 3)
            or not 1 <= x.size(0) <= 16
        ):
            raise ValueError("DeltaNet needs one to sixteen GB10 rows")
        n = x.size(0)
        _validate(x, (n, 2048) if x.ndim == 2 else (n, 1, 2048), self.device, 2)
        for w in self.words:
            _validate(w, (32, 8, 32, 8), self.device, 16)
        if not self.ready():
            raise ValueError("DeltaNet coefficient storage changed")
        _, functions, launch = self.binding
        out = x.new_empty((n, 2, 32))
        front._hit("delta_ab")
        launch(functions["delta_ab"], 16, 128, x, *self.words, out, rows=n)
        return out


@cache
@torch.inference_mode()
def _check(context, index):
    device = torch.device("cuda", index)
    binding = (*front._functions(context, index), front._launch)
    gen = torch.Generator(device=device).manual_seed(17239)

    def sample(n):
        return torch.randn(n, 2048, generator=gen, dtype=torch.bfloat16, device=device)

    a, b = sample(32) / 64, sample(32) / 64
    a[0].zero_()
    b[1, ::32] *= 2**12
    x = sample(16)
    rows = Rows(a, b, binding)
    reference = torch.stack(
        [
            torch.cat([torch.nn.functional.linear(v, w) for v in x.split(1)])
            for w in (a, b)
        ],
        1,
    )
    for n in range(1, 17):
        y = rows.project(x[:n])
        if not torch.equal(y.view(torch.int16), reference[:n].view(torch.int16)):
            raise RuntimeError("GB10 DeltaNet coefficient order mismatch")
    return binding


def qualify(device):
    from cuda.bindings import driver as cu

    if front.qualify(device) is None:
        raise RuntimeError("Expected a qualified GB10 before capture")
    status, ctx = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or not int(ctx):
        raise RuntimeError("Missing GB10 context")
    return _check(int(ctx), device.index)


class Tables:
    """The stream owns the copies. Keep the original weights for prefill."""

    def __init__(self, text):
        binding = qualify(text.embed_tokens.weight.device)
        ops = [
            layer.linear_attn
            for layer in text.layers
            if layer.layer_type == "linear_attention"
        ]
        if len(ops) != 30 or len(set(ops)) != 30:
            raise ValueError("Expected 30 independent DeltaNet blocks")
        self._ops = {
            op: Rows(op.in_proj_a.weight, op.in_proj_b.weight, binding) for op in ops
        }
        self.nbytes = sum(row.nbytes for row in self._ops.values())
        self._owners = tuple(self._ops.items())
        self._originals = tuple(
            (
                op,
                attr,
                module,
                module.weight,
                module.weight.data_ptr(),
                None if module.weight.is_inference() else module.weight._version,
            )
            for op in ops
            for attr in ("in_proj_a", "in_proj_b")
            for module in (getattr(op, attr),)
        )

    def __getitem__(self, op):
        return self._ops[op]

    def ready(self):
        return (
            len(self._ops) == len(self._owners) == 30
            and all(
                self._ops.get(op) is row and row.ready() for op, row in self._owners
            )
            and all(
                getattr(op, attr) is module
                and module.weight is w
                and w.data_ptr() == ptr
                and (version is None or w._version == version)
                for op, attr, module, w, ptr, version in self._originals
            )
        )
