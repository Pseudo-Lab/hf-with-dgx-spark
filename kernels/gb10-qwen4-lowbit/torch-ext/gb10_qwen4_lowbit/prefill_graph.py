"""Private, exact-length prefill graphs. Never cache or reuse an answer."""

from contextlib import nullcontext
from threading import get_ident

import torch

from . import checks, front, mapped_grams, prompt_routes
from .replay import _same


def _states(cache):
    for i, layer in enumerate(cache.layers):
        if i % 4 == 3:
            yield layer.keys
            yield layer.values
            yield layer.compressed_states["indexer"]
            yield cache.get_compression_tail(i)
        else:
            for j in range(3 if i == 1 else 1):
                yield cache.get_conv_state(i, j)
            yield cache.get_recurrent_state(i)
            yield layer.cumulative_length_linear.view(1)


def _compare(result, expected):
    def tensors(pair):
        out, features = pair
        yield out.logits
        if features is not None:
            yield features
        yield from _states(out.cache)

    for i, (a, b) in enumerate(zip(tensors(result), tensors(expected), strict=True)):
        if (
            a.dtype != b.dtype
            or a.shape != b.shape
            or not _same(a.contiguous(), b.contiguous())
        ):
            raise RuntimeError(f"Captured prefill changed tensor {i}")


def _validate_owner(runner):
    if (
        runner.closed
        or runner.busy
        or get_ident() != runner.owner
        or torch.cuda.current_stream(runner.device) != runner.stream
        or torch.cuda.is_current_stream_capturing()
        or not runner._ready()
    ):
        raise RuntimeError("Expected the active idle decoder on its original stream")


def _validate_size(n, capacity):
    # Shorter prompts do not use the device job queues. Longer prompts can
    # require a data-dependent fallback from the sparse attention selector.
    if type(n) is not int or not 13 <= n <= min(capacity, 2048):
        raise ValueError("Expected 13 to 2048 prompt tokens within capacity")


def _verify_jobs(pending, n):
    if len(pending) != 40:
        raise RuntimeError("Expected one device job list per Qwen4 layer")
    records = front._check_pending(pending)
    if (
        not records
        or len(records) != 40
        or any(row[6] != 8 * n or not 1 <= row[7] <= 8192 for row in records)
    ):
        raise RuntimeError("Wrong number of routed tokens")


def _fresh_cache(config, device):
    # The default constructor allocates the initial linear lengths on the
    # CPU. Their implicit transfer is illegal during graph capture. Create a
    # fresh cache *once* and capture zeroing each counter on the device.
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=config)
    for layer in cache.layers:
        if hasattr(layer, "cumulative_length_linear"):
            layer.cumulative_length_linear = layer.cumulative_length_linear.to(device)
    return cache


class Plan:
    """Used only by the decoder under its request and graph lifetime guards."""

    def __init__(self, runner, n):
        direct = prompt_routes._ACTIVE.get()
        self.routes = prompt_routes.Captured(runner, n) if direct else None
        self.n = n
        self.stream = runner.stream
        self.device = runner.device
        self._pending = []
        self._tokens = (
            (torch.arange(n, device=runner.device) * 127 + 23) % 247999
        ).view(1, n)
        other = self._tokens.flip(1).clone()
        other[0, 1::5] = 248044
        other[0, -1] = 248319
        self._ptr = self._tokens.data_ptr()
        self.graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream(device=runner.device)
        side.wait_stream(self.stream)
        with (
            torch.cuda.stream(side),
            front.device_plan(not direct),
            front.observe() as calls,
        ):
            for v in (self._tokens, other):
                runner._raw_inputs(v)
            cache = _fresh_cache(runner.text.config, self.device)
        self.stream.wait_stream(side)
        name = (
            "prompt_routes_" + str(next(b for b in prompt_routes._GEOMETRY if n <= b))
            if direct
            else "device_jobs"
        )
        if calls.count(name) != 80:
            raise ValueError("Prefill capture needs 40 supported resident expert pairs")

        mapped_grams._prepare_prefill(runner.table.ngram_embedding, n)
        side.wait_stream(self.stream)
        mark = checks._CAPTURING.set(True)
        try:
            with (
                front.device_plan(not direct),
                runner.attention.prompt._capture_equations(),
                runner.attention.fused._capture_prepare(n, self.device)
                if direct
                and n >= 256
                and hasattr(
                    getattr(runner.attention, "fused", None), "_capture_prepare"
                )
                else nullcontext({}) as delta,
                front.observe(graph_only=True) as captured,
                torch.cuda.graph(self.graph, stream=side),
            ):
                for layer in cache.layers:
                    if hasattr(layer, "cumulative_length_linear"):
                        layer.cumulative_length_linear.zero_()
                self._result = runner._raw_inputs(
                    self._tokens, cache=cache, deferred=self._pending
                )
        finally:
            checks._CAPTURING.reset(mark)

        self.delta_calls = dict(delta)
        self.route_layers = captured.count(name)
        expected_symbol = (
            "exp_staged" if front._EXP_GATE.get() is not None else "w3_prompt_inverse"
        )
        if direct and (
            self.route_layers != 40
            or captured.count(expected_symbol) != 40
            or captured.count("prompt_mix_graph") != (81 if n >= 256 else 0)
        ):
            raise RuntimeError("Missing staged expert launch in prompt graph")

        # Compare both graph replays to independent, ordinary prefills.
        # No prompt or proposal from a client is needed for qualification.
        first = self._tokens.clone()
        with front.device_plan(False):
            for source in (other, first):
                with self.routes.control() if direct else nullcontext():
                    expected = runner._raw_inputs(source)
                self._pending_marker()
                _compare(self.replay(source), expected)
                del expected

    def _pending_marker(self):
        for tensor in self._pending:
            tensor.fill_(-1)

    def replay(self, ids):
        if self.routes is not None:
            self.routes.validate()
        if (
            ids.shape != (1, self.n)
            or ids.device != self.device
            or ids.dtype != torch.int64
            or not ids.is_contiguous()
            or ids.is_neg()
            or self._tokens.data_ptr() != self._ptr
            or torch.cuda.current_stream(self.device) != self.stream
            or not checks.supported(self.device)
            or torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError("Invalid input or stream for a private prefill graph")
        self._tokens.copy_(ids)
        self.graph.replay()
        _verify_jobs(self._pending, self.n)
        front._hit("prefill_replay")
        return self._result
