"""Locate the first cross-row difference and replay the affected routed layer."""

import argparse
import importlib
from pathlib import Path
from unittest.mock import patch

import accuracy
import dash_run as dash
import evidence as ev
import expert_rows_run as source
import record as r
import search_check
import study
import torch
from transformers import AutoTokenizer

LENGTH = 30720
TAIL = 16
PREFIX = LENGTH - TAIL


def diff(a, b):
    ev.check(
        a.shape == b.shape and a.dtype == b.dtype and a.shape[0] == LENGTH,
        "Layout mismatch",
    )
    a, b = a.reshape(LENGTH, -1), b.reshape(LENGTH, -1)
    if a.dtype == torch.bfloat16:
        a, b = a.view(torch.int16), b.view(torch.int16)
    else:
        ev.check(a.dtype in (torch.int32, torch.int64), "Unexpected comparison dtype")
    changed = a != b
    rows = changed.any(1)
    first = rows.int().argmax().item() if rows.any() else LENGTH
    return [first, int(rows[:PREFIX].sum()), int(changed[:PREFIX].sum())]


def stamp(binding, api, labels, weights):
    core = importlib.import_module(api.__name__ + ".reuse")
    order, plan = api.kernels._extended_schedule(labels)
    return core._stamps(binding, labels, weights, order, plan)


def rank(ids, row, slot):
    labels, order = ids.flatten().sort()
    expert = int(ids[row, slot])
    count = int((labels == expert).sum())
    pos = int(torch.where(order == 8 * row + slot)[0].item()) - int(
        (labels < expert).sum()
    )
    return [count, pos]


def first_mismatch(index, world, base, after, call):
    x, ids, gates, tags, y = base
    x2, ids2, gates2, tags2, y2 = after
    equal = (x[:PREFIX].view(torch.int16) == x2[:PREFIX].view(torch.int16)).all(1)
    equal &= (ids[:PREFIX] == ids2[:PREFIX]).all(1)
    equal &= (
        gates[:PREFIX].view(torch.int16) == gates2[:PREFIX].view(torch.int16)
    ).all(1)
    changed = (y[:PREFIX].view(torch.int16) != y2[:PREFIX].view(torch.int16)).any(
        1
    ) & equal
    pos = changed.nonzero().flatten()
    if not pos.numel():
        return
    row = int(pos[0])
    result = {"layer": index, "rows": int(pos.numel()), "first": row, "modes": []}
    for slot in range(8):
        a, b = int(tags[row, slot]), int(tags2[row, slot])
        if a == b:
            continue
        result["modes"].append(
            {
                "slot": slot,
                "expert": int(ids[row, slot]),
                "original": [*rank(ids, row, slot), a >> 8 & 255],
                "edited": [*rank(ids2, row, slot), b >> 8 & 255],
            }
        )
    if "intervention" not in world:
        z = ids.clone()
        z[PREFIX:] = ids2[PREFIX:]
        output = call(x, z, gates)

        def check(a, b):
            return torch.equal(
                a[:PREFIX].view(torch.int16), b[:PREFIX].view(torch.int16)
            )

        result["labels_only"] = {
            "to_anchor": diff(y, output),
            "to_edit": diff(y2, output),
            "restored_anchor": check(y, call(x, ids, gates)),
            "same_changed_rows": torch.equal(
                output.index_select(0, pos).view(torch.int16),
                y2.index_select(0, pos).view(torch.int16),
            ),
        }
        world["intervention"] = index
    world["effects"].append(result)
    print("effect", index, result, flush=True)


def trace(api, att, runner, stream, control, start):
    anchor = source.prompts(stream, LENGTH, start)
    raw = control["families"][str(LENGTH) + "-" + str(start)]
    docs = {z["case"]: z["proof"] for z in raw["passes"][0]["records"]}
    world = {"effects": [], "routed": [], "qsa": [], "proofs": {}}
    storage = {"routed": [], "qsa": []}
    p = att.integration.prompt
    invoke = p._attend
    routed = api.front.routed
    for case in ("anchor", "tail16"):
        orig = case == "anchor"

        def observe(x, ids, gates, up, down, act, orig=orig):
            y = routed(x, ids, gates, up, down, act)
            ev.check(
                y is not None and x.shape == (LENGTH, 2048), "Expected complete routing"
            )
            stamp_value = stamp(runner.front, api, ids, gates)
            row = (x, ids, gates, stamp_value, y)
            if orig:
                storage["routed"].append(tuple(t.clone() for t in row))
            else:
                i = len(world["routed"])
                old = storage["routed"][i]
                summary = {
                    k: diff(a, b)
                    for k, a, b in zip(
                        ("x", "ids", "gates", "stamps", "y"), old, row, strict=True
                    )
                }
                world["routed"].append(summary)
                if summary["y"][1]:

                    def restore(a, b, c):
                        return routed(a, b, c, up, down, act)

                    first_mismatch(i, world, old, row, restore)
                storage["routed"][i] = None
            return y

        def attention(fn, q, k, v, bits, orig=orig):
            y = invoke(fn, q, k, v, bits)
            if q.shape[2] != LENGTH:
                return y
            row = [a.transpose(1, 2).reshape(LENGTH, -1) for a in (q, k, v)] + [
                bits,
                y.reshape(LENGTH, -1),
            ]
            if orig:
                storage["qsa"].append(tuple(t.clone() for t in row))
            else:
                i = len(world["qsa"])
                summary = {
                    name: diff(a, b)
                    for name, a, b in zip(
                        ("q", "k", "v", "mask", "out"),
                        storage["qsa"][i],
                        row,
                        strict=True,
                    )
                }
                world["qsa"].append(summary)
                print("qsa", i, summary, flush=True)
                storage["qsa"][i] = None
            return y

        ids = torch.tensor([anchor[case]], device="cuda", dtype=torch.int64)
        with (
            patch.object(api.front, "routed", observe),
            patch.object(p, "_attend", attention),
            att.rust_scan() as calls,
        ):
            result = source.generate(runner, ids, None, case)
        ev.check(
            calls == {"delta_scan": 30} and result["proof"] == docs[case],
            "Trace changed Qwen4",
        )
        world["proofs"][case] = result["proof"]
        print("ok", start, case, result["peak"], flush=True)
    ev.check(
        len(world["routed"]) == 40 and len(world["qsa"]) == 10, "Incomplete layers"
    )
    return world


@torch.inference_mode()
def main():
    r.setup()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "packed", "reference", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    p, dest = args.checkpoint, args.output
    dest.mkdir(parents=True, exist_ok=False)
    ctrl = ev.read(args.reference)
    for folder in search_check.BUILDS:
        study.equal(
            study.experiment.check_build(folder),
            ctrl["build"][folder.name],
            "Build provenance",
        )
    api, _, att, rms = dash.modules()
    tok = AutoTokenizer.from_pretrained(p / "tokenizer-compat", local_files_only=True)
    stream = accuracy.corpus(tok)
    path = args.packed
    study.equal(study.file_hash(path), ctrl["model_cache"], "Weights changed")
    model = api.load_cache(p, path)
    api.prepare_(model)
    with api.decoder(model, att, rms=rms, **ctrl["settings"]) as runner:
        for start in (5000, 100000):
            result = trace(api, att, runner, stream, ctrl, start)
            r.save(dest / (str(start) + ".json"), result)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
