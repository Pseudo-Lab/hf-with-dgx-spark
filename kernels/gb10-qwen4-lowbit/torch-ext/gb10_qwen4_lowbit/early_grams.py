"""Read the private causal PLE rows during layer zero of a verifier graph.

The secondary stream only reads a private copy of the last two IDs and
this block. The existing path owns both state transitions and all rollbacks.
Only CPU nodes read file views. The application must keep its original
immutable BF16 checkpoint alive throughout the session.
"""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from threading import get_ident

import torch

from . import front, gram_transfer, ple, ple_panel, trellis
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


def capture_stream(device):
    """Choose a verifier stream distinct from a live PLE lookup stream.

    torch.cuda.Stream() recycles pool entries. Capturing many blocks in a
    single decoder can return the very stream reserved by ahead_grams().
    Select again before warmup, leaving the fork and join checks intact.
    """
    stream = torch.cuda.Stream(device=device)
    plan = _PLAN.get()
    if plan is None or stream != plan[1]:
        return stream, False
    stream = torch.cuda.Stream(device=device)
    if stream == plan[1]:
        raise RuntimeError("Expected a verifier stream distinct from the PLE stream")
    return stream, True


class _Pending:
    def __init__(self, runner, ids, plan, stem):
        thread, self.side = plan if plan is not None else (get_ident(), None)
        self.main = torch.cuda.current_stream()
        self.offset = 0
        self.layer = runner.text.layers[1].ple
        op = self.layer.ple_embedding
        table = op.ngram_embedding
        history = runner.private.get_conv_state(1, 2)
        n = ids.size(0)
        panel = getattr(runner, "ple_panel", None) if n in ple_panel.WIDTHS else None
        self.projected = panel is not None or bool(stem)
        if not (
            get_ident() == thread
            and runner.device == self.main.device
            and (
                (
                    plan is not None
                    and self.side.device == runner.device
                    and self.main != self.side
                    and type(table) is _Rows
                )
                or (
                    plan is None
                    and self.projected
                    and type(table) in (_Rows, trellis.Table)
                )
            )
            and runner.rust_ple
            and (2 <= n <= 8 or n in (16, 32, 64, 128, 256, 512, 1024))
            and ple._tensor(ids, runner.device, (n, 1), torch.int64)
            and ple._tensor(history, runner.device, (1, 2), torch.int64)
        ):
            raise ValueError(
                "Use private GB10 n-grams and stage only BF16 on a second stream"
            )
        # Capture fork before any layer-zero work. No side access to the
        # mutable history, weights of layer zero, positions or rollback log.
        self.seq = torch.cat((history, ids.view(1, n)), dim=1)
        if self.side is not None:
            self.side.wait_stream(self.main)
        with torch.cuda.stream(self.side) if self.side is not None else nullcontext():
            if stem:
                # At either leaf, the latest two IDs are those just before
                # the primary candidate. Never hash the primary into its sibling.
                first = ple._grams(runner.front, self.seq[:, :-1], op)
                tail = torch.cat((self.seq[:, -4:-2], self.seq[:, -1:]), dim=1)
                keys = torch.cat((first, ple._grams(runner.front, tail, op)))
            else:
                keys = ple._grams(runner.front, self.seq, op, linked=True)
            # The larger host-node budget is local to this verified lookup.
            mark = gram_transfer._LINKED.set(True)
            try:
                self.rows = table(keys).view(n, 1, 2048)
            finally:
                gram_transfer._LINKED.reset(mark)
            if stem:
                from . import lexical

                self.rows = lexical.projections(
                    self.rows, self.layer.key_proj.weight, self.layer.value_proj.weight
                )
                front._hit("sibling_ple")
            elif panel is not None:
                self.rows = panel.project(self.layer, self.rows)
        if self.side is not None:
            front._hit("early_grams")

    def take(self, layer, n):
        if (
            self.layer is not layer
            or torch.cuda.current_stream() != self.main
            or not 1 <= n <= 16
            or self.offset + n > len(self.rows)
        ):
            raise RuntimeError("Changed PLE layer, stream or extent")
        if self.offset == 0 and self.side is not None:
            self.main.wait_stream(self.side)
        start = self.offset
        self.offset += n
        return self.rows[start : self.offset]

    def finish(self):
        if self.offset != len(self.rows):
            raise RuntimeError("Missing PLE rows")


def begin(runner, ids, stem, *, joint_leaf=False):
    plan = _PLAN.get()
    if joint_leaf:
        if type(stem) is not int or not 1 <= stem <= 6 or ids.size(0) != stem + 2:
            raise ValueError("Expected a shared stem and two leaves")
        return _Pending(runner, ids, plan, stem)
    # The one-step proof always uses the ordinary path.
    project = (
        ids.size(0) in ple_panel.WIDTHS
        and getattr(runner, "ple_panel", None) is not None
    )
    if (plan is None and not project) or ids.size(0) == 1:
        return None
    if stem:
        raise ValueError("Use a linear MTP verification block")
    return _Pending(runner, ids, plan, 0)
