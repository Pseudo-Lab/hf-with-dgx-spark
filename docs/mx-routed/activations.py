"""Isolate the activation rounding in the expanded W4 routed experts.

Use the same BF16 projections and bypass only the block FP4 activation roundtrip.
The third control is the unreplaced ring-mid model. None of these runs is timed.
"""

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import new_subjects as draw
import subject_check
import subject_run as panel
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import full
from full import ev, require

MODES = ("expanded4", "expanded16", "ring")


def preserve(table, side, x):
    require(
        x.ndim == 2
        and x.shape[1] == (2048 if side == "up" else 1024)
        and x.dtype == table.dtype == torch.bfloat16
        and x.device == table.device
        and table.numel() == 65536
        and x.is_contiguous()
        and side in ("up", "down"),
        "Unexpected activation layout",
    )
    if side == "up":
        return x
    # Read exactly the same 16-bit SiLU lookup as the fused FP4 encoder.
    gate, value = x.chunk(2, dim=1)
    bits = (gate.view(torch.int16).to(torch.int32) & 65535).flatten()
    return table.index_select(0, bits).view(gate.shape) * value


def match_encoder(dev):
    # Repeat each row four times horizontally so that the 2,048-wide input
    # conversion sees the same 32-element groups AND the same row maximum.
    counts = []
    generator = torch.Generator(device=dev.device)
    generator.manual_seed(271828)
    for n in (8, 144, 1024):
        z = torch.randn(
            (n, 1024), dtype=torch.bfloat16, device=dev.device, generator=generator
        )
        z[:2].zero_()
        z[0, ::2] = -0.0
        plain = preserve(dev.table, "down", z)
        ref = dev.round("down", z)
        expanded = dev.round("up", plain.repeat(1, 4))
        require(
            torch.isfinite(expanded).all().item()
            and torch.equal(
                expanded.view(torch.int16), ref.repeat(1, 4).view(torch.int16)
            ),
            "Different SiLU or product",
        )
        changed = int(
            torch.count_nonzero(ref.view(torch.int16) != plain.view(torch.int16)).item()
        )
        require(changed > 0, "Control did not change")
        counts.append({"rows": n, "elements": ref.numel(), "changed": changed})
    return counts


@contextmanager
def route(work, mode):
    require(mode in MODES and not work.graphs, "Fresh graph required")
    if mode == "ring":
        require(
            work.runner.graph is work.original[0] and work.mode is None,
            "Ring graph missing",
        )
        yield []
        return
    calls = []
    original = work.dev.round

    def forward(side, x):
        calls.append(side)
        return (
            original(side, x)
            if mode == "expanded4"
            else preserve(work.dev.table, side, x)
        )

    with patch.object(work.dev, "round", forward), work.use("expanded"):
        # One prefill, two launches and one capture before the first question.
        require(calls == ["up", "down"] * (40 * 4), "Bypassed a graph stage")
        calls.clear()
        yield calls
    torch.cuda.synchronize()
    # Expanded modes share the mode key. Reusing a graph would silently restore
    # the first activation policy across the entire decode.
    work.graphs.clear()
    require(not calls, "Unexpected call after the last question")


@torch.inference_mode()
def evaluate(work, cases, base, tok, split, doc, path):
    mode = os.environ["EXPERT_ACTIVATION"]
    root = Path(sys.argv[sys.argv.index("--root") + 1])
    source = Path(sys.argv[sys.argv.index("--match") + 1])
    ref = ev.read(source)
    require(
        len(ref["rows"]) == 1000
        and ref["selection"] == draw.DIGEST
        and ref["mode"] == "fresh"
        and ref["verified"]
        == ev.fingerprint({k: v for k, v in ref.items() if k != "verified"})
        and all(
            ref[k] == doc[k]
            for k in ("build", "revision", "host", "weights", "split", "sources")
        ),
        "Different W4 comparison",
    )
    plan = ev.read(draw.PLAN)
    items = draw.validate(plan)
    tokenizer, rows = panel.inputs(root, plan)
    r = work.runner
    require(
        len(rows) == 1000 and r.predictor is None and r._ready() and r.capacity == 2048,
        "Unexpected runner",
    )
    doc.update(
        activation=mode,
        selection=draw.DIGEST,
        script=full.sha(Path(__file__)),
        anchor=ref["verified"],
        helpers={
            m.__name__: full.sha(Path(m.__file__)) for m in (draw, subject_check, panel)
        },
        controls=match_encoder(work.dev),
        rows=[],
    )
    print("controls", mode, doc["controls"], flush=True)
    with route(work, mode) as calls:
        for i, (x, gold) in enumerate(rows):
            answer = panel.proof(tokenizer, None, r, x, gold, native=False)
            require(answer["input"] == items[i][3], "Order mismatch")
            if mode == "ring":
                require(
                    not calls and not work.history and not work.steps,
                    "W4 dispatch leaked into ring",
                )
            else:
                work.absorb()
                require(calls == ["up", "down"] * 40, "Missing layer")
                calls.clear()
                if mode == "expanded4":
                    require(
                        answer == ref["rows"][i]["answer"],
                        f"Expanded FP4 mismatch at {i}",
                    )
            doc["rows"].append(answer)
            if (i + 1) % 50 == 0:
                full.r.save(path.with_suffix(".partial"), doc)
                print(mode, i + 1, sum(a["correct"] for a in doc["rows"]), flush=True)
    require(len(doc["rows"]) == 1000, "Missing question")


if __name__ == "__main__":
    require(
        __debug__ and sys.argv[sys.argv.index("--mode") + 1] == "score",
        "Use scalar mode",
    )
    with patch.object(full, "score", evaluate):
        full.main()
