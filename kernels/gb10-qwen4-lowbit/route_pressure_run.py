"""Capture route IDs for a pinned GB10 decode_windows_run.py checkout.

Run this separate file with the measured source on PYTHONPATH. Capturing CUDA
graph buffers requires keeping their owners alive. This path is never timed.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import decode_windows_run as d
import torch


class Recorded(Exception):
    """Stop the timing harness after saving the independent verification."""


def observe(api, runner, result, prompts, gold, folder):
    nodes = []
    gather = api.front._gather

    def keep(binding, labels, live=None, *, tile=8, activation=None):
        if (
            torch.cuda.is_current_stream_capturing()
            and labels.shape == (32, 8)
            and tile == 32
        ):
            d.ev.check(live is not None, "Missing active lanes")
            nodes.append((labels, live))
        return gather(binding, labels, live, tile=tile, activation=activation)

    with patch.object(api.front, "_gather", keep):
        worker, row = d.model_run.capture(
            api,
            runner,
            d.wide32.settings("p8-wide"),
            vector=True,
            tiles=True,
            record_routes=True,
        )
    d.ev.check(len(nodes) == 40, "Expected one route buffer per text layer")
    plan = worker._state_plan
    replay = plan.replay
    bank = nodes[0][0].new_empty(511, 40, 32, 8)
    active = nodes[0][1].new_empty(511, 40, 1)
    step = 0

    def record(graph):
        nonlocal step
        replay(graph)
        torch.stack([p[0] for p in nodes], out=bank[step])
        torch.stack([p[1] for p in nodes], out=active[step])
        step += 1

    result["arms"]["both"] = row
    generate = worker.generate_queue
    streams = []

    def capture_tokens(*args, **kwargs):
        out = generate(*args, **kwargs)
        streams.extend(out[0])
        return out

    with (
        patch.object(plan, "replay", record),
        patch.object(worker, "generate_queue", capture_tokens),
    ):
        d.ab.verify(api, runner, result, prompts, gold, "both", worker)
    # Preserve only repetition patterns for a causal suffix predictor. ID 0
    # means the first distinct token of this request, 1 the next, and so on.
    patterns = []
    for ids, source in zip(streams, gold, strict=True):
        d.ev.check(
            d.replay.accuracy.digest(ids) == source["output"], "Replayed stream differs"
        )
        symbols = {}
        patterns.append([symbols.setdefault(k, len(symbols)) for k in ids])
    d.r.save(folder / "patterns.json", patterns)
    d.ev.check(
        step == 511 and (bank.min() >= 0).item() and (bank.max() < 256).item(),
        "Bad expert range",
    )
    live = active.cpu().numpy().astype("<u4")
    d.ev.check((live == 0xFFFFFFFF).all(), "Missing request")
    result["peak"] = torch.cuda.max_memory_allocated()
    (folder / "routes.bin").write_bytes(bank.cpu().numpy().astype("uint8").tobytes())
    (folder / "masks.bin").write_bytes(live.tobytes())
    d.r.save(folder / "proof.json", result)
    raise Recorded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    d.check.ab.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    args = p.parse_args()
    d.ev.check(not args.folder.exists(), "Choose a fresh output folder")
    try:
        with patch.object(d, "exercise", observe):
            d.run(args)
    except Recorded:
        print("Captured all routes")
        return
    raise RuntimeError("Missing verification")


if __name__ == "__main__":
    main()
