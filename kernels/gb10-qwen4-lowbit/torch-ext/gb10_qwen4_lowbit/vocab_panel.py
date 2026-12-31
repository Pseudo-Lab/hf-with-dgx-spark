"""Keep one losslessly rearranged vocabulary matrix for 128-row verification."""

from types import MappingProxyType

import torch

from . import front, lanes, pairs


def _check(op, device, *, full):
    from .dense import PackedLinear

    if not (
        type(op) is PackedLinear
        and not op.training
        and op._signature() == op._storage
        and op.packed.bits in (4, 12)
        and op.packed.low.device == device
        and device.type == "cuda"
        and getattr(op.packed, "lane_words", False)
        and not getattr(op.packed, "fragment_words", False)
        and op.packed.shape[1:] == (2560, 2048)
        and 1 <= op.packed.shape[0] <= 97
        and (not full or op.packed.shape[0] == 97)
        and op.out_features == op.packed.shape[0] * 2560
        and op.in_features == 2048
    ):
        raise ValueError("Expected the W4 or lossless GB10 vocabulary")
    return op.packed


class _Prepared:
    """The decoder holds the address and version until all graphs are released."""

    def __init__(self, binding, op, device):
        if binding is None or torch.cuda.is_current_stream_capturing():
            raise ValueError("Prepare the vocabulary before capture")
        w = _check(op, device, full=False)
        # Both originals check all sizes and the lossless side-table indices
        # before we dereference the source. Keep the exact reduction order.
        x = torch.arange(128 * 2048, device=device)
        x = (((x * 31) % 523 - 261) / 128).bfloat16().view(128, 1, 2048)
        x[30::32].fill_(-0.0)
        x[31::32] *= 2.0**-131
        standard = pairs._vocab12 if w.bits == 12 else pairs._vocab4_groups
        expected = standard(binding, x, w, interleaved=True)
        order = lanes.restore(w).view(-1, 4, 2, 16, 4, 2, 16)
        with torch.inference_mode(False), torch.no_grad():
            matrix = order.permute(0, 3, 1, 2, 6, 4, 5).contiguous()
        del order
        # Independently decode a few shards at a time to bound temporary memory.
        # The FP32 W4 decoder and the lossless reader are only run at setup.
        checks = []
        for start in range(0, w.shape[0], 3):
            end = min(w.shape[0], start + 3)
            sample = matrix[start * 320 : end * 320].permute(0, 2, 3, 1, 5, 6, 4)
            reference = w.reference(start, end).view_as(sample)
            checks.append(
                (sample.view(torch.int16) == reference.view(torch.int16)).all()
            )
        if not torch.stack(checks).all():
            raise RuntimeError("Vocabulary weights changed during preparation")
        self._matrices = MappingProxyType({op: matrix})
        self.nbytes = matrix.nbytes
        self.buffer = (self._matrices, op, matrix, matrix.data_ptr(), matrix._version)
        actual = self.project(binding, op, x)
        if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
            raise RuntimeError("Vocabulary scores changed during preparation")

    def project(self, binding, op, x):
        w = _check(op, x.device, full=False)
        matrix = self._matrices.get(op)
        m = w.shape[0] * 2560
        if not (
            binding is not None
            and x.shape in ((128, 2048), (128, 1, 2048))
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and not x.is_neg()
            and x.device == torch.device("cuda", torch.cuda.current_device())
            and matrix is not None
            and matrix.shape == (m // 8, 16, 4, 2, 16, 4, 2)
            and matrix.device == x.device
            and matrix.dtype == torch.bfloat16
            and matrix.is_contiguous()
            and not matrix.is_neg()
            and matrix.data_ptr() % 16 == 0
            and self.ready(op)
        ):
            raise ValueError("Expected the same prepared vocabulary and 128 BF16 rows")
        packed = pairs._pack_words(x, 128, 2048, 128, 16)
        if packed.data_ptr() % 32:
            raise ValueError("Expected aligned 32-byte input vectors")
        out = x.new_empty((*x.shape[:-1], m))
        _, handles, launch = binding
        name = "vocab_prepared_d128"
        front._hit(name)
        launch(handles[name], m // 8, 128, packed, matrix, out, control=m)
        return out

    def ready(self, op):
        owner, module, matrix, ptr, version = self.buffer
        return (
            self._matrices is owner
            and op is module
            and owner.get(op) is matrix
            and matrix.data_ptr() == ptr
            and matrix._version == version
        )


def prepare(runner):
    """Once per private decoder, even for 256/512/1024-row graphs."""
    op = runner.model.lm_head
    _check(op, runner.device, full=True)
    cache = getattr(runner, "_vocab_panel", None)
    if cache is None:
        cache = _Prepared(runner.front, op, runner.device)
        if cache.nbytes != 248320 * 2048 * 2:
            raise ValueError("Wrong prepared vocabulary size")
        runner.tensors += (cache.buffer,)
        runner._vocab_panel = cache
    elif type(cache) is not _Prepared or not cache.ready(op):
        raise RuntimeError("Prepared vocabulary changed between captures")
    return cache
