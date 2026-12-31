"""One CUDA Rust PLE projection per linked block, with immutable BF16 weights."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from . import front, ple

_ENABLED = ContextVar("gb10_linked_ple", default=False)
PACKED = (320, 16, 32, 16, 8)
WIDTHS = (32, 64, 128, 256, 512, 1024)


@contextmanager
def linked_ple():
    """Select before creating a private Rust PLE decoder with linked verifiers."""
    if _ENABLED.get() or torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Select the linked PLE projection once before capture")
    token = _ENABLED.set(True)
    try:
        yield
    finally:
        _ENABLED.reset(token)


def _as_words(t):
    return t.view(torch.int16)


def _same(packed, key, value):
    # A one-to-one view of the original axes. No materialized unpack and no
    # matmul. Even inference tensors without a version counter are covered.
    views = packed.permute(0, 2, 1, 4, 3).split((256, 64))
    return all(
        torch.equal(_as_words(w.view(v.shape)), _as_words(v))
        for v, w in zip(views, (key, value), strict=True)
    )


def _valid(t, device, shape):
    return ple._tensor(t, device, shape, torch.bfloat16) and t.data_ptr() % 16 == 0


class _Panel:
    def __init__(self, layer, binding):
        self.binding = binding
        self.key = layer.key_proj.weight
        self.value = layer.value_proj.weight
        self.device = self.key.device
        if not (
            binding is not None
            and not torch.cuda.is_current_stream_capturing()
            and self.device.type == "cuda"
            and self.device.index == torch.cuda.current_device()
            and self._source(layer)
        ):
            raise ValueError(
                "Expected two aligned GB10 BF16 PLE weights before capture"
            )
        with torch.no_grad(), torch.inference_mode(False):
            pair = torch.cat((self.key, self.value))
            self.data = (
                pair.view(320, 32, 16, 8, 16).permute(0, 2, 1, 4, 3).contiguous()
            )
        self._held = self.data
        self._address = self.data.data_ptr()
        self._version = self.data._version
        if not self.ready(layer):
            raise RuntimeError("PLE columns changed while packing")

    def _source(self, layer):
        return (
            layer.key_proj.weight is self.key
            and layer.value_proj.weight is self.value
            and _valid(self.key, self.device, (8192, 2048))
            and _valid(self.value, self.device, (2048, 2048))
        )

    def _live(self):
        return (
            self.data is self._held
            and _valid(self.data, self.device, PACKED)
            and self.data.data_ptr() == self._address
            and not self.data.is_inference()
            and self.data._version == self._version
        )

    def ready(self, layer):
        # Once at request entry, never at each token or during capture.
        return (
            self._live()
            and self._source(layer)
            and _same(self.data, self.key, self.value)
        )

    def project(self, layer, x):
        n = x.size(0)
        if not (
            n in WIDTHS
            and self.device.index == torch.cuda.current_device()
            and _valid(x, self.device, (n, 1, 2048))
            and self._live()
            and self._source(layer)
        ):
            raise ValueError(
                "Expected a full linked BF16 PLE panel on its captured device"
            )
        tiles = x.view(n, 16, 8, 16).permute(1, 0, 3, 2).contiguous()
        out = x.new_empty((n, 1, 10240))
        _, functions, launch = self.binding
        launch(
            functions["ple_project32"], 1280, 128, tiles, self.data, out, rows=n // 32
        )
        front._hit("ple_project32")
        return out


def prepare(model, binding, rust_ple):
    if not _ENABLED.get():
        return None
    if not rust_ple:
        raise ValueError("Linked PLE requires the Rust histories")
    return _Panel(model.model.language_model.layers[1].ple, binding)
