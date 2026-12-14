"""Replay actual Qwen4 expert selections to isolate the benefit of shared reads."""

import statistics
from contextlib import ExitStack
from time import perf_counter_ns

import torch

from experiment import differences, kernel
from verify_attention import q


def _capture(model, inputs, n):
    snapshots = []

    def hook(layer, args, out):
        if args[0].shape[0] == n:
            snapshots.append((layer, tuple(a.clone() for a in args), out.clone()))

    cfg = q.greedy(model, 5)
    cfg.min_new_tokens = 5
    with ExitStack() as stack:
        for layer in model.model.language_model.layers:
            handle = layer.mlp.experts.register_forward_hook(hook)
            stack.callback(handle.remove)
        model.generate(**inputs, generation_config=cfg)
    if len(snapshots) != 160:
        raise RuntimeError("Did not capture four decoder steps at all 40 layers")
    return snapshots


def _projections(api, layer, x, ids, weights, grouped):
    route = api._route(ids) if grouped else None
    up = api._project(x, layer.gate_up_proj, ids, route)
    down = api._project(layer._apply_gate(up), layer.down_proj, ids, route)
    return (down.view(-1, 8, 2048) * weights.unsqueeze(-1)).sum(1)


def replay(model, inputs):
    """Capture outside timings, check each result and replay the same 160 calls."""
    api = kernel().integration.experts
    n = inputs["input_ids"].size(0)
    snapshots = _capture(model, inputs, n)
    counts = []
    elements = 0
    for layer, args, expected in snapshots:
        counts.append(args[1].unique().numel())
        for grouped in (False, True):
            if differences(expected, _projections(api, layer, *args, grouped)).item():
                raise RuntimeError("Expert replay changed output")
        elements += expected.numel()
    runs = []
    for trial in range(12):
        order = ["direct", "grouped"]
        if trial % 2:
            order.reverse()
        row = {"order": order}
        for mode in order:
            torch.cuda.synchronize()
            start = perf_counter_ns()
            for layer, args, _ in snapshots:
                _projections(api, layer, *args, mode == "grouped")
            torch.cuda.synchronize()
            row[mode] = (perf_counter_ns() - start) / len(snapshots) / 1e3
        runs.append(row)
    return {
        "calls_per_trial": len(snapshots),
        "bf16_elements_per_method": elements,
        "different_elements": 0,
        "distinct_experts": counts,
        "runs_us": runs,
        "speedup": statistics.median(r["direct"] / r["grouped"] for r in runs),
    }
