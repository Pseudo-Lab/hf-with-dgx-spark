"""Read the private causal PLE rows during layer zero of a verifier graph.

The secondary stream only reads a private copy of the last two IDs and
this block. The existing path owns both state transitions and all rollbacks.
Only CPU nodes read file views. The application must keep its original
immutable BF16 checkpoint alive throughout the session.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import get_ident

import torch

from . import front, gram_transfer, ple
from .mapped_grams import _Rows

_PLAN = ContextVar("gb10_early_grams", default=None)


@contextmanager
def ahead_grams():
    """Capture one stream of BF16 MTP verifiers with early n-gram lookups.

    Enter before creating a private decoder with mapped_grams and rust_ple.
    The emitted graph keeps both the fork and join when the context ends.
    """
    if _PLAN.get() is not None or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Select the PLE stream once outside capture")
    plan = (get_ident(), torch.cuda.Stream())
    mark = _PLAN.set(plan)
    try:
        yield
    finally:
        _PLAN.reset(mark)


class _Pending:
    def __init__(self, runner, ids, plan):
        thread, self.side = plan
        self.main = torch.cuda.current_stream()
        self.offset = 0
        self.layer = runner.text.layers[1].ple
        op = self.layer.ple_embedding
        table = op.ngram_embedding
        history = runner.private.get_conv_state(1, 2)
        n = ids.size(0)
        if not (
            get_ident() == thread
            and self.side.device == runner.device == self.main.device
            and self.main != self.side
            and type(table) is _Rows
            and runner.rust_ple
            and (2 <= n <= 8 or n in (16, 32, 64, 128, 256, 512))
            and ple._tensor(ids, runner.device, (n, 1), torch.int64)
            and ple._tensor(history, runner.device, (1, 2), torch.int64)
        ):
            raise ValueError("Use staged BF16 n-grams on one GB10 stream")
        # Capture fork before any layer-zero work. No side access to the
        # mutable history, weights of layer zero, positions or rollback log.
        self.seq = torch.cat((history, ids.view(1, n)), dim=1)
        self.side.wait_stream(self.main)
        with torch.cuda.stream(self.side):
            keys = ple._grams(runner.front, self.seq, op, linked=True)
            # The larger host-node budget is local to this verified lookup.
            mark = gram_transfer._LINKED.set(True)
            try:
                self.rows = table(keys).view(n, 1, 2048)
            finally:
                gram_transfer._LINKED.reset(mark)
        front._hit("early_grams")

    def take(self, layer, n):
        if (
            self.layer is not layer
            or torch.cuda.current_stream() != self.main
            or not 1 <= n <= 16
            or self.offset + n > len(self.rows)
        ):
            raise RuntimeError("Changed PLE layer, stream or extent")
        if self.offset == 0:
            self.main.wait_stream(self.side)
        start = self.offset
        self.offset += n
        return self.rows[start : self.offset]

    def finish(self):
        if self.offset != len(self.rows):
            raise RuntimeError("Missing PLE rows")


def begin(runner, ids, stem):
    plan = _PLAN.get()
    # The one-step proof always uses the ordinary path.
    if plan is None or ids.size(0) == 1:
        return None
    if stem:
        raise ValueError("Use a linear MTP verification block")
    return _Pending(runner, ids, plan)
