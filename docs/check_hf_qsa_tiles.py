"""Compare four packed attention schedules on the actual prompts used by Qwen4."""

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_hf_prefill as pf
from check_hf_panels import PAIR_START
from check_hf_prefill import ev

OUT = pf.OUT.with_name("hf-qsa-tiles")
OPTIONS = ("--grouped-query-prefill", "--qsa-prompt-tiles", "auto")
DRIVERS = (
    *pf.DRIVERS,
    Path(pf.__file__).with_name("check_hf_panels.py"),
    Path(__file__).resolve(),
)
NAMES = ("attend_grouped", "attend_channels", "attend_bands", "attend_pairs")
EXTENT = {
    "cut": 8154,
    "8192-table": 4093,
    "pp1": 16676,
    "table-24576": 24576,
    "repeat-28672": 28672,
    "table-30719": 30719,
    "table-30720": 30720,
    "table-30721": 30721,
    "32768-table": 32257,
    "repeat-32257": 32257,
}


def order(i):
    # Each path occupies each position once. Each directed adjacent
    # pair appears once. Vary the first schedule between layers.
    return [[NAMES[(i + shift + j) % 4] for j in (0, 1, 3, 2)] for shift in range(4)]


def inputs(tok, raw):
    import record as r
    import torch

    items = {"pp1": torch.tensor([raw["pp1"]], device="cuda", dtype=torch.long)}
    for label in ("32768-table", "8192-table"):
        items[label] = r.q.encode(tok, pf.kr.prompt(*pf.ANSWERS[label])).input_ids
    items["cut"] = items["pp1"][:, :8154].contiguous()
    repeated = items["pp1"].repeat(1, 2)
    for k, n in EXTENT.items():
        if k not in items:
            text = repeated if k.startswith("repeat-") else items["32768-table"]
            items[k] = text[:, :n].contiguous()
        ev.check(items[k].shape == (1, n), "Different prompt size")
    return items


def sample(ops, fn, args, index, selected):
    import record as r
    import torch

    q, _k, _v, bits = args
    fns = ops.membership._loaded(q.device)
    ev.check(fn == ops._tile_grid(selected, fns[selected]), "Wrong tile or fallback")
    pack = ops.prep(*args)
    padded = pack[-1].size(1)
    output = q.new_empty((1, padded, 16, 256))
    scratch = torch.empty_like(output)

    def launch(name, dst=scratch):
        width = 16 if name == "attend_pairs" else 32
        ops.membership._launch(fns[name], padded // width, 128, *pack, dst, rows=16)

    # Independent reference from the original sparse path. Compare all
    # padded rows and both signs of zero before recording any event.
    launch("attend_sparse", output)
    for name in NAMES:
        scratch.fill_(float("nan"))
        launch(name)
        ev.check(
            torch.equal(output.view(torch.int16), scratch.view(torch.int16)),
            "Different packed output " + name,
        )

    plan = order(index)
    times = {name: [] for name in NAMES}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    for labels in plan:
        events[0].record()
        for j, label in enumerate(labels):
            launch(label)
            events[j + 1].record()
        events[-1].synchronize()
        for j, label in enumerate(labels):
            times[label].append(events[j].elapsed_time(events[j + 1]))
    launch(selected)
    ev.check(
        torch.equal(output.view(torch.int16), scratch.view(torch.int16)),
        "Changed replay",
    )
    return scratch[:, : q.size(-2)], {
        "index": index,
        "rows": padded,
        "selected": selected,
        "mask": r.checksum(bits),
        "sequence": r.checksum(scratch),
        "order": plan,
        "ms": times,
    }


def trace(runner, x):
    from unittest.mock import patch

    import record as r

    stamp = {}
    original = type(runner)._prefill

    def watch(self, ids):
        out = original(self, ids)
        ev.check(ids.shape == x.shape and not stamp, "Expected one prefill")
        stamp.update(
            logits=r.checksum(out.logits.float().reshape(-1)),
            cache=r.cache_stamp(r.cached(out.cache), x.size(1)),
        )
        return out

    with patch.object(type(runner), "_prefill", watch):
        ids, _ = runner.generate(x, 1)
    ev.check(len(ids) == 1 and "cache" in stamp, "Missing first token")
    return {**stamp, "id": int(ids[0]), "input": r.digest(x[0].tolist())}


def probe(runner, tok, buf, d, raw, ref, targets):
    from importlib import import_module
    from unittest.mock import patch

    [row] = [
        json.loads(line) for line in buf.getvalue().splitlines() if line.startswith("{")
    ]
    ev.check(
        not runner._prefill_graphs and "prefix_reuse" not in row, "Unexpected cache"
    )
    d["cli"] = {
        key: row[key]
        for key in (
            "prompt_tokens",
            "reuse_preflight",
            "profile",
            "grouped_query_prefill_requested",
            "qsa_prompt_tiles_requested",
        )
    }
    attn = runner.attention
    ops = import_module(attn.__name__ + ".prompt")
    prompts = inputs(tok, raw)
    device = prompts["pp1"].device
    # The dispatcher qualifies the base kernel even when a specialized
    # path is selected. Its test calls _attend on synthetic lengths.
    ev.check(
        ops._PAIR_START == PAIR_START
        and all(ops.qualified(n, device) for n in ("attend", "attend_sparse", *NAMES)),
        "Failed preflight",
    )
    for key, n in EXTENT.items():
        x = prompts[key]
        selected = ops._tile_name(n)
        records = []

        def wrapper(fn, q, k, v, bits, n=n, selected=selected, records=records):
            ev.check(n == q.size(-2), "Unexpected extra launches")
            y, stats = sample(ops, fn, (q, k, v, bits), len(records), selected)
            records.append(stats)
            return y

        with (
            attn.pipelined_qsa(
                skip_empty=True, grouped=True, prompt_tiles="auto"
            ) as observed,
            patch.object(ops, "_attend", wrapper),
        ):
            proof = trace(runner, x)
        ev.check(observed == {selected: 10} and len(records) == 10, "Missed QSA layer")
        with attn.pipelined_qsa(skip_empty=True, grouped=True) as base:
            control = trace(runner, x)
        ev.check(
            base == {"attend_grouped": 10} and proof == control,
            "Different Qwen4 output",
        )
        d["prompt"][key] = proof
        d["events"][key] = {"control": ev.fingerprint(control), "layers": records}
        print(key, summarize(records, n), file=sys.stderr, flush=True)


def summarize(layers, n):
    chosen = "attend_pairs" if n >= PAIR_START else "attend_bands"
    ev.check(len(layers) == 10, "Expected ten QSA layers")
    totals = dict.fromkeys(NAMES, 0.0)
    wins = 0
    for i, layer in enumerate(layers):
        ev.check(
            layer.keys()
            == {"index", "selected", "rows", "mask", "sequence", "order", "ms"}
            and type(layer["index"]) is int
            and layer["index"] == i
            and type(layer["rows"]) is int
            and layer["rows"] == ((n + 127) // 128) * 128
            and layer["order"] == order(i)
            and layer["selected"] == chosen
            and set(layer["ms"]) == set(NAMES),
            "Unexpected grid, order or layer",
        )
        ev.sha(layer["mask"])
        ev.sha(layer["sequence"])
        for name, items in layer["ms"].items():
            ev.check(
                type(items) is list
                and len(items) == 4
                and all(type(t) is float and math.isfinite(t) and t > 0 for t in items),
                "Invalid event",
            )
            totals[name] += median(items)
        wins += int(median(layer["ms"][chosen]) < median(layer["ms"][NAMES[0]]))
    return {
        "tokens": n,
        "ms": totals,
        "selected": chosen,
        "wins": wins,
        "speedup": totals[NAMES[0]] / totals[chosen],
    }


def audit(d, inputs, i, git):
    mode, arm, flags = pf.config(i)
    ref = pf.wide.anchor(inputs, mode)
    ev.check(
        i == 0
        and type(d["index"]) is int
        and d["index"] == 0
        and d["arm"] == arm
        and d["mode"] == mode
        and d["command"] == [*flags, *OPTIONS]
        and d["anchor"] == ref["verified"]
        and d["fixtures"] == ref["fixtures"]
        and d["source"] == ref["source"],
        "Different mode or weights",
    )
    pf.retrieval_check.provenance(
        d, ref, pf.SOURCES, git, builds=pf.search_check.BUILDS
    )
    pf.snapshot.settings(d, mode, git)
    rev = d["hub"]["revision"]
    ev.check(
        all(t["kernel"]["commit"] == rev for t in d["build"].values())
        and set(d["drivers"]) == {p.name for p in DRIVERS},
        "Mixed packages",
    )
    for p in DRIVERS:
        s = d["drivers"][p.name]
        ev.sha(s)
        if git:
            ev.check(s == pf.snapshot.summarize.historical(rev, p), "Different driver")
    ev.check(0 < d["peak"] <= d["reserved"] < 100 * 2**30, "Bad memory")
    spec = d["cli"]
    ev.check(
        spec["prompt_tokens"] == 38
        and spec["reuse_preflight"] is True
        and spec["profile"] == "user-cache"
        and spec["grouped_query_prefill_requested"] is True
        and spec["qsa_prompt_tiles_requested"] == "auto",
        "Different CLI flags",
    )
    prior = ev.read(inputs / "hf-prefill" / pf.filename(i))
    pf.audit(prior, inputs, i, git)
    ev.check(d["events"].keys() == d["prompt"].keys() == EXTENT.keys(), "Missing case")
    stats = {}
    for k, n in EXTENT.items():
        proof = d["prompt"][k]
        event = d["events"][k]
        ev.sha(proof["input"])
        ev.sha(proof["logits"])
        ev.cache_size(proof["cache"], n)
        ev.check(
            type(proof["id"]) is int
            and 0 <= proof["id"] < ev.V
            and event["control"] == ev.fingerprint(proof),
            "Different trace",
        )
        if k in pf.LENGTHS:
            ev.check(
                all(
                    proof[key] == prior["prompt"][k][key]
                    for key in ("input", "logits", "id", "cache")
                ),
                "Different external W3 proof",
            )
        stats[k] = summarize(event["layers"], n)
    for field in ("input", "cache", "logits"):
        ev.check(
            len({ev.fingerprint(p[field]) for p in d["prompt"].values()})
            == len(EXTENT),
            "Repeated prompt",
        )
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", type=int, choices=(0,))
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--root", type=Path)
    p.add_argument("--fixtures", type=Path)
    p.add_argument("--cached", type=Path)
    a = p.parse_args()
    if a.measure is not None:
        ev.check(a.folder.resolve() != (a.inputs / "hf-prefill").resolve(), "Overlap")
        return pf.measure(
            a, probe=probe, validate=audit, drivers=DRIVERS, options=OPTIONS
        )
    result = audit(ev.read(a.folder / pf.filename(0)), a.inputs, 0, a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(result == ev.read(path), "Different summary")
    print(len(result), "prompts, 100 QSA layer inputs, 1,600 timed calls")


if __name__ == "__main__":
    main()
