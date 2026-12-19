"""Read 16 signed bytes per lane for joint QKV + Z and both attention outputs."""

from functools import cache

import torch

from . import front, pairs, symmetric

# Each entry gives threads in warps and the number of BF16 values per load.
# A width of one is a plain row. The other widths pair adjacent positions.
PLANS = {
    (2048, 1): (4, 1),
    (2048, 2): (4, 2),
    (2048, 4): (4, 2),
    (2048, 6): (2, 8),
    (2048, 8): (2, 8),
    (2048, 14): (2, 8),
    (2048, 16): (4, 8),
    (4096, 4): (4, 2),
    (4096, 6): (2, 8),
    (4096, 8): (2, 8),
    (4096, 10): (2, 8),
    (4096, 12): (2, 8),
    (4096, 14): (2, 8),
    (4096, 16): (2, 8),
}
NAMES = tuple(f"sq_{k}_{width}" for k, width in PLANS)
Q = (4, 2048, 2048)
Z = (2, 2048, 2048)
OUT = (1, 2048, 4096)


def _validate(w, shape, device):
    n, m, k = shape
    if not (
        type(w) is symmetric.Symmetric
        and w.shape == shape
        and w.bits == 8
        and w.group == 128
        and not w.training
        and getattr(w, "lane_words", None) is True
        and getattr(w, "fragment_words", None) is False
        and w.low.shape == shape
        and w.low.dtype == torch.int8
        and w.scale.shape == (n, m, k // 128)
        and w.scale.dtype == torch.float16
        and device.type == "cuda"
        and device.index == torch.cuda.current_device()
        and all(
            t.device == device
            and t.is_contiguous()
            and not t.is_neg()
            and t.data_ptr() % 4 == 0
            for t in (w.low, w.scale)
        )
    ):
        raise ValueError("Expected a lane-ordered GB10 INT8 attention projection")


def pack(low, scale, k):
    # Undo only the 16-row permutation. Group two rows, 16 reduction
    # lanes and four sets of four bytes so each lane issues one vector load.
    codes = (
        low.view(-1, k // 256, 4, 8, 2, 16, 4).permute(0, 3, 1, 4, 5, 2, 6).contiguous()
    )
    codes.bitwise_xor_(-128)
    scales = scale.view(-1, k // 128, 16).transpose(1, 2).contiguous()
    return codes, scales


class Matrix:
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, w, shape, device):
        _validate(w, shape, device)
        self.shape = shape
        self.low, self.scale = pack(w.low, w.scale, shape[-1])
        self.nbytes = self.low.nbytes + self.scale.nbytes
        self._saved = tuple(
            (t, t.data_ptr(), t._version) for t in (self.low, self.scale)
        )

    def ready(self):
        return all(
            t is orig and t.data_ptr() == p and t._version == v
            for t, (orig, p, v) in zip((self.low, self.scale), self._saved, strict=True)
        )

    def validate(self, shape, device):
        n, m, k = shape
        if not (
            self.shape == shape
            and self.low.shape == (n * m // 16, 8, k // 256, 2, 16, 4, 4)
            and self.scale.shape == (n * m // 16, 16, k // 128)
            and self.low.dtype == torch.int8
            and self.scale.dtype == torch.float16
            and self.low.data_ptr() % 16 == 0
            and self.scale.data_ptr() % 4 == 0
            and device.index == torch.cuda.current_device()
            and all(
                t.device == device and t.is_contiguous() and not t.is_neg()
                for t in (self.low, self.scale)
            )
            and self.ready()
        ):
            raise ValueError("Stale signed-byte matrix")


def supports(x):
    n = x.numel() // x.shape[-1]
    return (x.shape[-1], 1 if n == 1 else n + n % 2) in PLANS


def project(binding, x, first, second=None):
    if x.ndim not in (2, 3) or x.shape[-1] not in (2048, 4096):
        raise ValueError("Expected an attention projection")
    k = x.shape[-1]
    n = x.numel() // k
    width = 1 if n == 1 else n + n % 2
    if not (
        binding is not None
        and (k, width) in PLANS
        and x.device.type == "cuda"
        and x.is_contiguous()
        and not x.is_neg()
        and x.dtype == torch.bfloat16
        and (second is not None) == (k == 2048)
    ):
        raise ValueError("Expected qualified contiguous BF16 rows")
    first.validate(Q if k == 2048 else OUT, x.device)
    if second is not None:
        second.validate(Z, x.device)
    warps, size = PLANS[k, width]
    packed = x if n == 1 else pairs._pack_words(x, n, k, width, size)
    rows = 8192 if k == 2048 else 2048
    m = rows + (4096 if second is not None else 0)
    dst = x.new_empty(width * m)
    if packed.data_ptr() % (2 * size) or not packed.is_contiguous():
        raise ValueError("Misaligned INT8 projection input")
    other = second if second is not None else first
    _, functions, launch = binding
    key = f"sq_{k}_{width}"
    front._hit(("z_" if second is not None else "") + key)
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
def _check(context, index, *, narrow=False):
    from . import narrow_int8

    device = torch.device("cuda", index)
    binding = (*front._functions(context, index), front._launch)
    rng = torch.Generator(device=device).manual_seed(62033)

    def matrix(shape):
        w = symmetric.Symmetric(shape, device)
        w.low.random_(-128, 128, generator=rng)
        w.scale.uniform_(1e-5, 0.1, generator=rng)
        w.scale[0, 0].fill_(2**-24)
        w.low[0, 1].zero_()
        w.scale[0, 2].fill_(65504)
        ref = w.reference().view(-1, shape[-1])
        symmetric.transform(w, fragments=False)
        return Matrix(w, shape, device), ref

    for k in (2048, 4096):
        x = torch.randn(16, k, dtype=torch.bfloat16, device=device, generator=rng)
        x[-1].zero_()
        raw = [matrix(s) for s in ((Q, Z) if k == 2048 else (OUT,))]
        gold = [
            torch.cat([torch.nn.functional.linear(row, w) for row in x.split(1)])
            for _, w in raw
        ]
        for n in range(1, 9 if narrow else 17):
            if not narrow and (k, 1 if n == 1 else n + n % 2) not in PLANS:
                continue
            apply = narrow_int8.project if narrow else project
            if narrow and k == 2048:
                query = apply(binding, x[:n], raw[0][0])
                if not torch.equal(
                    query.view(torch.int16), gold[0][:n].view(torch.int16)
                ):
                    raise RuntimeError("Narrow INT8 query preflight mismatch")
            parts = apply(binding, x[:n], *[p for p, _ in raw])
            outputs = parts if k == 2048 else (parts,)
            for out, ref in zip(outputs, gold, strict=True):
                if not torch.equal(out.view(torch.int16), ref[:n].view(torch.int16)):
                    raise RuntimeError("INT8 attention preflight mismatch")
    return True


def qualify(text):
    from cuda.bindings import driver as cu

    device = text.embed_tokens.weight.device
    if front.qualify(device) is None:
        raise RuntimeError("Expected a qualified GB10 before capture")
    status, ctx = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or not int(ctx):
        raise RuntimeError("Missing GB10 context")
    return _check(int(ctx), device.index)


class Tables:
    """Private decode-only copies. The original lane weights serve prefill."""

    def __init__(self, text):
        device = text.embed_tokens.weight.device
        qualify(text)
        tests = []
        items = {}
        for layer in text.layers:
            if layer.layer_type == "linear_attention":
                op = layer.linear_attn
                weights = ((op.in_proj_qkv, Q), (op.in_proj_z, Z), (op.out_proj, OUT))
            else:
                # The Q-only operator keeps its existing projection.
                weights = ((layer.self_attn.o_proj, OUT),)
            for owner, shape in weights:
                w = owner.packed
                items[w] = Matrix(w, shape, device)
                tests.append((torch.isfinite(w.scale) & (w.scale > 0)).all())
        if len(items) != 100 or not torch.stack(tests).all():
            raise ValueError("Expected 100 finite positive INT8 scale tables")
        self._items = items
        self._saved = tuple(items.items())
        self.nbytes = sum(p.nbytes for p in items.values())

    def __getitem__(self, w):
        return self._items[w]

    def ready(self):
        return len(self._items) == len(self._saved) == 100 and all(
            self._items.get(w) is p and p.ready() for w, p in self._saved
        )
