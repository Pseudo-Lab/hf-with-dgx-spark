"""Exact, full-vocabulary greedy choices on the pinned GB10 BF16 verifier.

This module never adjusts the logits. A captured target keeps its own raw
BF16 matrix. The two kernels only write tile winners and a private ID column.
"""

from threading import get_ident
from typing import NamedTuple

import torch

from . import checks, front, parity

VOCAB = 248320
TILES = 970


def _shape(x):
    return (
        type(x) is torch.Tensor
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and 1 <= x.shape[0] <= 1024
        and x.shape[1:] == (1, VOCAB)
        and x.is_contiguous()
        and not x.is_neg()
        and not x.requires_grad
        and x.data_ptr() != 0
        and x.data_ptr() % 16 == 0
        and x.untyped_storage().nbytes() >= x.storage_offset() * 2 + x.nbytes
    )


def _buffers(x):
    return x.new_empty((len(x), TILES), dtype=torch.int32), x.new_empty(
        (len(x), 1), dtype=torch.int64
    )


def _launch(functions, x, tiles, y):
    front._hit("zmax_tile256")
    front._launch(functions["zmax_tile256"], 243, 128, x, tiles, rows=len(x))
    front._hit("zmax_row970")
    front._launch(functions["zmax_row970"], len(x), 32, tiles, y)


def select(x):
    """Return fresh i64 IDs for contiguous [rows, 1, 248320] unmasked BF16."""
    if not _shape(x) or not checks.supported(x.device):
        raise ValueError(
            "Use 1..1024 contiguous and 16-byte aligned Qwen4 BF16 rows on GB10"
        )
    tiles, y = _buffers(x)
    _launch(parity._functions(x.device), x, tiles, y)
    return y


def _qualify(device):
    # One startup probe. Never compare to another argmax inside a user request.
    v = torch.full((8, 1, VOCAB), -torch.inf, device=device, dtype=torch.bfloat16)
    v[0, 0, :65536].view(torch.int16).copy_(
        torch.arange(65536, device=device, dtype=torch.int32).short()
    )
    v[1, 0, 255] = 0.0
    v[1, 0, 256] = -0.0
    v[2, 0, 15] = torch.inf
    v[2, 0, -1] = torch.nan
    v[3, 0, 31] = torch.nan
    v[3, 0, 32] = torch.nan
    v[4].zero_()
    v[4, 0, -1].view(torch.int16).fill_(1)
    v[5, 0, 511] = 1
    v[5, 0, 512] = 1
    v[6, 0, -1] = 42
    prior = v.view(torch.int16).clone()
    chosen = select(v)
    if not torch.equal(prior, v.view(torch.int16)) or not torch.equal(
        chosen, v[:, -1].float().argmax(-1, keepdim=True)
    ):
        raise RuntimeError("GB10 greedy choice startup check failed")


class _Entry(NamedTuple):
    source: torch.Tensor
    ptr: int
    shape: torch.Size
    tiles: torch.Tensor
    ids: torch.Tensor
    graph: torch.cuda.CUDAGraph
    tile_ptr: int
    id_ptr: int


class Prepared:
    """Bind two read-only launches to each long-lived graph output.

    Returned columns are borrowed until the next lookup for that exact
    matrix. The caller copies the accepted prefix on this stream before
    replay. Unregistered tensors (e.g. the first prefill) stay in PyTorch.
    """

    def __init__(self, matrices):
        matrices = tuple(matrices)
        if not matrices or not all(_shape(x) for x in matrices):
            raise ValueError("Expected the full contiguous BF16 target vocabulary")
        self.device = matrices[0].device
        if (
            not all(x.device == self.device for x in matrices)
            or not checks.supported(self.device)
            or torch.cuda.is_current_stream_capturing()
        ):
            raise ValueError("Use one active GB10 stream outside graph capture")
        self.stream = torch.cuda.current_stream(self.device)
        self.owner = get_ident()
        self.entries = {}
        self.nbytes = 0
        self.hits = 0
        _qualify(self.device)
        functions = parity._functions(self.device)
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(self.stream)
        for x in matrices:
            if id(x) in self.entries:
                continue
            tiles, y = _buffers(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                _launch(functions, x, tiles, y)
            self.entries[id(x)] = _Entry(
                x,
                x.data_ptr(),
                x.shape,
                tiles,
                y,
                graph,
                tiles.data_ptr(),
                y.data_ptr(),
            )
            self.nbytes += tiles.nbytes + y.nbytes
        self.stream.wait_stream(side)

    def lookup(self, x):
        entry = self.entries.get(id(x))
        if entry is None:
            return None
        if (
            get_ident() != self.owner
            or self.stream != torch.cuda.current_stream(self.device)
            or torch.cuda.current_device() != self.device.index
            or torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("Use the owning GB10 thread and stream")
        source, ptr, shape, tiles, y, graph, tile_ptr, id_ptr = entry
        if source is not x or x.data_ptr() != ptr or x.shape != shape or not _shape(x):
            raise RuntimeError("Changed captured BF16 score storage")
        if (
            tiles.data_ptr() != tile_ptr
            or y.data_ptr() != id_ptr
            or tiles.shape != (len(x), TILES)
            or y.shape != (len(x), 1)
            or not tiles.is_contiguous()
            or not y.is_contiguous()
            or tiles.dtype != torch.int32
            or y.dtype != torch.int64
            or tiles.storage_offset()
            or y.storage_offset()
            or tiles.is_neg()
            or y.is_neg()
            or tiles.untyped_storage().nbytes() < tiles.nbytes
            or y.untyped_storage().nbytes() < y.nbytes
        ):
            raise RuntimeError("Changed private choice storage")
        graph.replay()
        self.hits += 1
        return y


def prepare(runner):
    if runner.head is not None or runner.predictor is None:
        raise ValueError("Use a full-vocabulary speculative stream")
    items = []
    for base in runner.blocks.values():
        items.append(base.logits)
        if getattr(base, "paired", None) is not None:
            items.append(base.paired.logits)
        items.extend(b.logits for b in (getattr(base, "bands", None) or {}).values())
    return Prepared(items)
