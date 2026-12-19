"""Stage read-only, causal n-gram lookups while layer zero runs.

The only inputs are the verified private history and current block IDs.
The original PLE still updates both histories and constructs every rollback.
There is one fork per verifier and a join before the first row is consumed.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from . import front, ple
from .mapped_grams import _Rows

_PLAN = ContextVar("gb10_early_grams", default=None)


@contextmanager
def early(mode):
    if type(mode) is not str or mode not in ("tiles", "ahead", "batch"):
        raise ValueError("Select tiles, batch or ahead")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Choose the read stream before capture")
    plan = (mode, None if mode == "batch" else torch.cuda.Stream())
    mark = _PLAN.set(plan)
    try:
        yield
    finally:
        _PLAN.reset(mark)


class _Pending:
    def __init__(self, runner, ids, plan):
        mode, self.side = plan
        self.main = torch.cuda.current_stream()
        self.offset = 0
        self.layer = runner.text.layers[1].ple
        op = self.layer.ple_embedding
        table = op.ngram_embedding
        history = runner.private.get_conv_state(1, 2)
        n = ids.size(0)
        if not (
            type(table) is _Rows
            and runner.rust_ple
            and (2 <= n <= 8 or n in (16, 32, 64, 128, 256, 512))
            and ple._tensor(ids, runner.device, (n, 1), torch.int64)
            and ple._tensor(history, runner.device, (1, 2), torch.int64)
            and (self.side is None or self.side.device == runner.device)
        ):
            raise ValueError("Use staged BF16 n-grams on one GB10 stream")
        # The launch stream owns all mutable cache state. The side
        # stream reads this immutable copy and never mutates the history.
        seq = torch.cat((history, ids.view(1, n)), dim=1)
        if self.side is not None:
            self.side.wait_stream(self.main)
        with torch.cuda.stream(self.side):
            keys = ple._grams(runner.front, seq, op, linked=True)
            if mode == "tiles" and n > 16:
                raw = torch.cat([table(v) for v in keys.split(16)])
            else:
                raw = table(keys)
            self.rows = raw.view(n, 1, 2048)
        self.seq = seq
        front._hit("early_" + mode)

    def take(self, layer, n):
        if (
            self.layer is not layer
            or torch.cuda.current_stream() != self.main
            or self.offset + n > len(self.rows)
        ):
            raise RuntimeError("Changed PLE layer, stream or extent")
        if self.offset == 0 and self.side is not None:
            self.main.wait_stream(self.side)
        start = self.offset
        self.offset += n
        return self.rows[start : self.offset]


def begin(runner, ids, stem):
    plan = _PLAN.get()
    if plan is None:
        return None
    if stem:
        raise ValueError("Use one linear suffix")
    return _Pending(runner, ids, plan)
