"""Compare four QSA implementations on the same real Q/K/V and membership.

Every timed event includes packing and the attention kernel. No output
or activation tensor is written to the report. Check all rows outside
the event interval and commit the selected path's full-model results.
"""

import argparse
import json
import math
import statistics
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_qsa_activity as masks
import check_hf_qsa_tiles as tiles
from check_hf_qsa_activity import check, cold, ev, pf

OUT = masks.OUT.with_name("hf-value-tiles")
DRIVERS = (*masks.DRIVERS, Path(tiles.__file__).resolve(), Path(__file__).resolve())
SOURCES = masks.SOURCES
OPTIONS = tiles.OPTIONS
WORKERS = masks.WORKERS
NAMES = ("attend_bands", "attend_pairs", "attend_bands8", "attend_pairs8")
EXTENT = dict(
    sorted(
        (
            tiles.EXTENT
            | {
                "8192-1": 8192,
                "32768-1": 32768,
                "table-10241": 10241,
                "repeat-20480": 20480,
                "repeat-26624": 26624,
            }
        ).items(),
        key=lambda p: p[1],
    )
)


def selected(n):
    return "attend_pairs" if n >= tiles.PAIR_START else "attend_bands"


def order(i):
    return [[NAMES[(i + r + j) % 4] for j in (0, 1, 3, 2)] for r in range(4)]


def dispatch(n):
    return selected(n), selected(n) + "8"


def sample(
    ops, fn, args, index, n, original, turn, *, choose=dispatch, schedule_for=order
):
    import record as rec
    import torch

    q, _k, _v, bits = args
    functions = ops.membership._loaded(q.device)
    schedule = schedule_for(index + turn)
    names = schedule[0]
    bound = {name: ops._tile_grid(name, functions[name]) for name in names}
    control, chosen = choose(n)
    check(fn == bound[chosen] and n == q.size(-2), "Unexpected value tile")
    old = original(bound[control], *args)
    check(
        old.shape == (1, n, 16, 256) and old.dtype == torch.bfloat16,
        "Unexpected output",
    )

    def identical(out):
        check(
            out.dtype == old.dtype
            and torch.equal(out.view(torch.int16), old.view(torch.int16)),
            "Different QSA bits",
        )

    for name in names:
        identical(original(bound[name], *args))
    clocks = {name: [] for name in names}
    evts = [torch.cuda.Event(enable_timing=True) for _ in range(len(names) + 1)]
    for labels in schedule:
        batch = {}
        evts[0].record()
        for j, name in enumerate(labels):
            batch[name] = original(bound[name], *args)
            evts[j + 1].record()
        evts[-1].synchronize()
        for j, name in enumerate(labels):
            clocks[name].append(evts[j].elapsed_time(evts[j + 1]))
            identical(batch[name])
        batch.clear()
    # Use a fresh invocation of the actual dispatch in the rest of the model.
    y = original(fn, *args)
    identical(y)
    return y, {
        "layer": masks.LAYERS[index],
        "selected": chosen,
        "ms": clocks,
        "order": schedule,
        "mask": rec.checksum(bits),
        "out": rec.checksum(y),
    }


def build_prompts(runner, tok, raw, unit):
    import torch

    prompts = tiles.inputs(tok, raw)
    prompts["table-10241"] = prompts["32768-table"][:, :10241].contiguous()
    for k in ("repeat-20480", "repeat-26624"):
        prompts[k] = prompts["repeat-32257"][:, : EXTENT[k]].contiguous()
    work = cold.prompts(tok, unit)
    for k in ("8192-1", "32768-1"):
        prompts[k] = torch.tensor([work[k]], device=runner.device, dtype=torch.long)
    check(prompts.keys() == EXTENT.keys(), "Missing cases")
    return prompts


def observe(runner, tok, buf, d, raw, ref, targets, *, unit):
    prompts = build_prompts(runner, tok, raw, unit)
    probe(runner, buf, d, prompts, EXTENT)


def entry_points(schedule):
    """Every timing round permutes the same named kernels."""
    names = tuple(schedule[0])
    check(
        bool(names)
        and all(type(name) is str for name in names)
        and len(set(names)) == len(names)
        and all(sorted(row) == sorted(names) for row in schedule),
        "Inconsistent tile schedule",
    )
    return ("attend", *names)


def probe(
    runner,
    buf,
    d,
    prompts,
    cases,
    *,
    choose=dispatch,
    schedule_for=order,
    pair=("auto", "values8"),
    timed=None,
):
    from unittest.mock import patch

    import torch

    check(prompts.keys() == cases.keys(), "Unexpected prompt panel")
    api = pf.setup(runner, buf, d)
    attn = runner.attention
    ops = attn.integration.prompt
    check(
        ops._PAIR_START == tiles.PAIR_START
        and all(ops.qualified(k, runner.device) for k in entry_points(schedule_for(0))),
        "Failed startup bit qualification",
    )
    original = ops._attend
    invoke = ops.attend
    d.update(samples={}, tokenizer=cold.VOCAB)
    for turn, (key, n) in enumerate(cases.items()):
        torch.cuda.empty_cache()
        x = prompts[key]
        results = []

        def wrapper(fn, q, k, v, bits, results=results, n=n, turn=turn):
            y, row = sample(
                ops,
                fn,
                (q, k, v, bits),
                len(results),
                n,
                original,
                turn,
                choose=choose,
                schedule_for=schedule_for,
            )
            results.append(row)
            return y

        def visit(q, k, v, selection, *, layer=None, results=results):
            before = len(results)
            check(
                before < len(masks.LAYERS) and layer in (None, masks.LAYERS[before]),
                "Out-of-order QSA",
            )
            y = invoke(q, k, v, selection, layer=layer)
            check(y is not None and len(results) == before + 1, "Missing attention")
            return y

        control = {"arm": d["arm"], "prompt": {}, "events": {}}
        with attn.pipelined_qsa(
            skip_empty=True, grouped=True, prompt_tiles=pair[0]
        ) as a:
            baseline = pf.first(runner, api, x, n, key, control)
        with (
            attn.pipelined_qsa(
                skip_empty=True, grouped=True, prompt_tiles=pair[1]
            ) as b,
            patch.object(ops, "_attend", wrapper),
            patch.object(ops, "attend", visit),
        ):
            actual = pf.first(runner, api, x, n, key, d)
        check(actual == baseline and len(results) == 10, "Different full model result")
        d["samples"][key] = {
            "original": dict(a),
            "candidate": dict(b),
            "baseline": ev.fingerprint(baseline),
            "layers": results,
        }
        stats = summarize(
            d["samples"][key], n, turn, choose=choose, schedule_for=schedule_for
        )
        if timed is not None:
            timed(runner, d, x, key, turn)
        print(
            d["index"],
            key,
            round(stats["ratio"], 4),
            stats["wins"],
            flush=True,
            file=sys.stderr,
        )


def summarize(panel, n, turn, *, choose=dispatch, schedule_for=order):
    chosen, candidate = choose(n)
    names = schedule_for(0)[0]
    ev.sha(panel["baseline"])
    check(
        panel["original"] == {chosen: 10}
        and panel["candidate"] == {candidate: 10}
        and len(panel["layers"]) == 10,
        "Different QSA dispatch",
    )
    total = dict.fromkeys(names, 0.0)
    wins = 0
    for i, layer in enumerate(panel["layers"]):
        check(
            set(layer) == {"layer", "selected", "mask", "out", "order", "ms"}
            and type(layer["layer"]) is int
            and layer["layer"] == masks.LAYERS[i]
            and layer["selected"] == candidate
            and layer["order"] == schedule_for(i + turn)
            and set(layer["ms"]) == set(names),
            "Unexpected QSA layer, tile or order",
        )
        ev.sha(layer["mask"])
        ev.sha(layer["out"])
        med = {}
        for name, samples in layer["ms"].items():
            check(
                type(samples) is list
                and len(samples) == len(layer["order"])
                and all(
                    type(x) is float and math.isfinite(x) and x > 0 for x in samples
                ),
                "Invalid GPU event",
            )
            med[name] = statistics.median(samples)
            total[name] += med[name]
        wins += int(med[candidate] < med[chosen])
    return {
        "tokens": n,
        "selected": candidate,
        "ms": total,
        "wins": wins,
        "ratio": total[chosen] / total[candidate],
    }


def audit(d, inputs, i, git):
    check(type(i) is int and i in WORKERS, "Wrong worker")
    anchor = ev.read(inputs / "hf-prefill" / pf.filename(i))
    prior = ev.read(inputs / masks.OUT.name / pf.filename(i))
    masks.audit(prior, inputs, i, git)
    common, _ = pf.environment(
        d,
        inputs,
        i,
        git,
        drivers=DRIVERS,
        options=OPTIONS,
        sources=SOURCES,
        cli_reference=anchor["prompt"],
    )
    check(
        d["tokenizer"] == cold.VOCAB
        and d["samples"].keys()
        == d["prompt"].keys()
        == d["events"].keys()
        == EXTENT.keys(),
        "Changed cases",
    )
    legacy = None
    if i == 0:
        legacy = ev.read(inputs / tiles.OUT.name / pf.filename(i))
        tiles.audit(legacy, inputs, i, git)
    result = {}
    for turn, (key, n) in enumerate(EXTENT.items()):
        record = d["prompt"][key]
        proof = d["samples"][key]
        for name in ("input", "logits", "routes"):
            ev.sha(record[name])
        ev.cache_size(record["cache"], n)
        pf.histogram(record["layer17"], n)
        pf.dispatch(d["events"][key], n, d["arm"])
        check(
            type(record["id"]) is int
            and 0 <= record["id"] < ev.V
            and proof["baseline"] == ev.fingerprint((record, d["events"][key])),
            "Different full-model commitment",
        )
        result[key] = summarize(proof, n, turn)
        if key in masks.KEYS:
            check(
                record == prior["prompt"][key],
                "Earlier logits, cache or routes changed",
            )
            for item, old in zip(proof["layers"], prior["activity"][key], strict=True):
                check(
                    item["mask"] == old["mask"]
                    and ("hashes" not in old or item["out"] == old["hashes"]["out"]),
                    "Changed real attention",
                )
        if legacy is not None and key in tiles.EXTENT:
            check(
                all(record[k] == v for k, v in legacy["prompt"][key].items()),
                "Previous W3 input, cache or logits changed",
            )
    check(
        len({r["input"] for r in d["prompt"].values()}) == len(EXTENT), "Duplicate case"
    )
    return common, result


def main():
    cli(__doc__, OUT, observe, audit, DRIVERS, OPTIONS, EXTENT)


def cli(description, out, observer, validator, drivers, options, cases):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--measure", type=int, choices=WORKERS)
    for arg in ("root", "fixtures", "repo", "cached"):
        p.add_argument("--" + arg, type=Path)
    p.add_argument("--inputs", type=Path, default=out.parent)
    p.add_argument("--folder", type=Path, default=out)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    unit = cold.from_repo(a.repo) if a.repo else None
    if a.measure is not None:
        check(
            a.git and a.root and a.fixtures and a.repo and not a.write,
            "Use a fresh measured process and the pinned sources",
        )
        check(
            cold.public.digest(
                (a.root / "tokenizer-compat" / "tokenizer.json").read_bytes()
            )
            == cold.VOCAB,
            "Different tokenizer",
        )
        pf.measure(
            a,
            probe=partial(observer, unit=unit),
            validate=validator,
            drivers=drivers,
            options=options,
            sources=SOURCES,
        )
        return
    report = {}
    common = None
    for i in WORKERS:
        doc = ev.read(a.folder / pf.filename(i))
        meta, row = validator(doc, a.inputs, i, a.git)
        check(common is None or meta == common, "Different builds")
        common = meta
        report[pf.ORDER[i]] = {"verified": doc["verified"], "cases": row}
    path = a.folder / "summary.json"
    if a.write:
        with path.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    check(report == ev.read(path), "Unexpected value tile summary")
    print(
        "Verified attention on",
        len(cases) * len(masks.LAYERS) * len(WORKERS),
        "layer inputs",
    )


if __name__ == "__main__":
    main()
