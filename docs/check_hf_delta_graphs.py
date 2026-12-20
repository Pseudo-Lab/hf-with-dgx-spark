"""Match direct prefill to the same graph with and without the warmed DeltaNet kernel."""

import argparse
import json
import sys
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_route_graphs as graphs

pf, ev, routes = graphs.pf, graphs.ev, graphs.routes
OUT = graphs.OUT.with_name("hf-delta-graphs")
DRIVERS = (
    *graphs.DRIVERS,
    Path(__file__).resolve(),
    ev.HERE.parent
    / "gb10-qwen4-attention"
    / "torch-ext"
    / "gb10_qwen4_attention"
    / "fused.py",
)
SOURCES = graphs.MIX_SOURCES
POLICIES = ("direct", "separate", "fused")
PROMPTS = (
    "prefix256",
    "prefix257",
    "prefix512",
    "prefix1024",
    "prefix2048",
    *graphs.MIX_ANSWERS,
)
CAPTURE = {"separate": {}, "fused": {"fused_delta_prepare": 30}}


def timing(i):
    # Each policy occupies each forward position once. Pair consecutive
    # forward and reverse blocks and balance both unrelated inputs.
    ps = routes.order(i, POLICIES)
    for j in range(3):
        x = ps[j:] + ps[:j]
        for label in routes.order(i, "ab"):
            for name in x + x[::-1]:
                yield name, label


def recorded(i):
    return routes.order(i, CAPTURE)


def verify_graphs(v, ref, n):
    ev.check(v.keys() == CAPTURE.keys(), "Missing graph pair")
    for p, r in v.items():
        ev.check(
            r["delta"] == CAPTURE[p]
            and r["layers"] == 40
            and r["proof"] == ref["proof"]
            and all(type(r[k]) is int and r[k] > 0 for k in ("bytes", "prepare_ns"))
            and r["bytes"] < 2**32
            and n in graphs.MIXERS.values(),
            "Changed graph, dispatch or proof",
        )
        for row in r["proof"].values():
            ev.check(row["control"] == row["jobs"], "Changed routing record")


def audit(d, inputs, i, git):
    ref = ev.read(inputs / graphs.MIX_OUT.name / pf.filename(i))
    graphs.audit(ref, inputs, i, git, mix=True)
    panel = ev.read(inputs / "hf-prompt-routes" / pf.filename(i))["prompt"]
    common, _ = pf.environment(
        d,
        inputs,
        i,
        git,
        drivers=DRIVERS,
        options=graphs.OPTIONS,
        sources=SOURCES,
        cli_reference=panel,
    )
    ev.check(
        d["previous"] == ref["verified"]
        and d["cli"] == ref["cli"]
        and set(d["graphs"]) == set(PROMPTS)
        and not d["events"]
        and d["prompt"] == {k: ref["prompt"][k] for k in PROMPTS}
        and d["answer"] == ref["answer"],
        "Wrong controls",
    )
    ev.check(
        all(
            d["sources"][k] == v
            for k, v in ref["sources"].items()
            if not k.endswith("prefill_graph.py")
        ),
        "Unrelated package changes",
    )
    for k in PROMPTS:
        verify_graphs(d["graphs"][k], ref["graphs"][k], graphs.MIXERS[k])
    order = routes.order(i, PROMPTS)
    expected = [(k, p, t) for k in order for p, t in timing(i)]
    for (k, p, t), row in zip(expected, d["calls"], strict=True):
        ev.check(
            (row["key"], row["policy"], row["side"]) == (k, p, t)
            and type(row["ns"]) is int
            and row["ns"] > 0
            and row["id"] == ref["graphs"][k]["proof"][t]["id"],
            "Changed token or order",
        )
    answers = [
        (k, p)
        for k in order
        if k in graphs.MIX_ANSWERS
        for p in routes.order(i, POLICIES)
    ]
    for (key, policy), row in zip(answers, d["complete"], strict=True):
        ev.check(row["policy"] == policy, "Changed generation order")
        pf.timed(row, key, d["answer"][key])
    return common


def prepare(runner, n, policy):
    from unittest.mock import patch

    import record as r
    import torch

    disabled = patch.object(
        runner.attention.fused, "_capture_prepare", lambda *args: nullcontext({})
    )
    size = torch.cuda.memory_allocated()
    with disabled if policy == "separate" else nullcontext():
        start = r.clock()
        runner.prepare_prefill(n)
        ns = r.clock() - start
    plan = runner._prefill_graphs.pop(n)
    record = {
        "prepare_ns": ns,
        "bytes": torch.cuda.memory_allocated() - size,
        "delta": plan.delta_calls,
        "layers": plan.route_layers,
        "proof": {},
    }
    ev.check(
        record["delta"] == CAPTURE[policy],
        f"Unexpected {policy} dispatch {record['delta']}",
    )
    return plan, record


def answer_limit(key):
    """Reuse the original task cap in both proof and timed calls."""
    ev.check(key in graphs.MIX_ANSWERS, "Missing answer fixture")
    return pf.kr.MAXIMUM[pf.ANSWERS[key][1]]


def case(api, runner, items, d, ref, key):
    import basalt_speed_run as base
    import record as r

    i = d["index"]
    n = graphs.MIXERS[key]
    records = d["graphs"][key] = {}
    plans = {"direct": None}
    anchor = ref["graphs"][key]
    for policy in recorded(i):
        plan, row = prepare(runner, n, policy)
        plans[policy], records[policy] = plan, row
        for label, x in items.items():
            prior = ref["prompt" if label == "a" else "tail"][key]
            row["proof"][label] = graphs.replay_proof(
                api, runner, plan, x, prior, anchor["proof"][label]["control"]
            )
    verify_graphs(records, anchor, n)
    d["prompt"][key] = ref["prompt"][key]

    def select(p):
        return graphs.select(
            runner,
            plans["fused"] if p == "direct" else plans[p],
            "direct" if p == "direct" else "graph",
        )

    for p, side in timing(i):
        x = items[side]
        with select(p):
            start = r.clock()
            ids, _ = runner.generate(x, 1)
            ns = r.clock() - start
        ev.check(ids == [anchor["proof"][side]["id"]], "Wrong timed token")
        d["calls"].append(
            {"key": key, "policy": p, "side": side, "ns": ns, "id": ids[0]}
        )
    print(i, key, records["fused"]["delta"], flush=True, file=sys.stderr)
    if key in graphs.MIX_ANSWERS:
        limit = answer_limit(key)
        for p in routes.order(i, POLICIES):
            with select(p):
                answer = base.verify_generation(runner, items["a"], limit)
                gold = ref["answer"][key]
                ev.check(
                    answer == gold,
                    f"Changed answer for {key}/{p} at limit {limit}: "
                    + str([k for k in gold if answer.get(k) != gold[k]]),
                )
                d["answer"][key] = answer
                row = base.time_generation(runner, items["a"], answer, limit)
                d["complete"].append(dict(row, key=key, policy=p))


def probe(runner, tok, buf, d, raw, ref, targets, *, inputs):
    import torch

    i = d["index"]
    prior = ev.read(inputs / graphs.MIX_OUT.name / pf.filename(i))
    d["previous"] = prior["verified"]
    ev.check(set(runner._prefill_graphs) == {38}, "Missing CLI graph")
    runner.clear_prefill_graphs()
    api = pf.setup(runner, buf, d)
    d["graphs"] = {}
    for key in routes.order(i, PROMPTS):
        n = graphs.MIXERS[key]
        if key in pf.ANSWERS:
            import record as r

            x = r.q.encode(tok, pf.kr.prompt(*pf.ANSWERS[key])).input_ids
            if d["mode"] == "bf16":
                ev.check(prior["answer"][key] == targets[key], "Changed Korean anchor")
        else:
            x = torch.tensor(
                [raw[key] if key in raw else raw["pp1"][:n]],
                device="cuda",
                dtype=torch.long,
            )
        b = torch.tensor([raw["pp1"][-n:]], device="cuda", dtype=torch.long)
        case(api, runner, {"a": x, "b": b}, d, prior, key)


def summarize(rows):
    ev.check([d["index"] for d in rows] == list(routes.INDICES), "Changed workers")
    out = {}
    for mode in ("bf16", "w3-shared"):
        workers = [d for d in rows if d["mode"] == mode]
        ev.check(
            len(workers) == 2 and workers[0]["answer"] == workers[1]["answer"],
            "Different answers across repetitions",
        )
        a = out[mode] = {"prompts": {}, "answers": {}}
        for k in PROMPTS:
            ev.check(
                workers[0]["graphs"][k]["fused"]["proof"]
                == workers[1]["graphs"][k]["fused"]["proof"],
                "Different replays",
            )
            cell = a["prompts"][k] = {}
            for p in POLICIES:
                runs = [
                    [x["ns"] for x in d["calls"] if x["key"] == k and x["policy"] == p]
                    for d in workers
                ]
                ev.check(all(len(v) == 12 for v in runs), "Expected paired timings")
                stats = cell[p] = {
                    "median_ms": median(v for r in runs for v in r) / 1e6,
                    "workers_ms": [median(x) / 1e6 for x in runs],
                }
                if p != "direct":
                    for metric in ("prepare_ns", "bytes"):
                        stats[metric] = [d["graphs"][k][p][metric] for d in workers]
            for p in ("separate", "direct"):
                cell[p + "_over_fused"] = (
                    cell[p]["median_ms"] / cell["fused"]["median_ms"]
                )
            saving = cell["direct"]["median_ms"] - cell["fused"]["median_ms"]
            cell["amortize"] = (
                None
                if saving <= 0
                else 1 + int(max(cell["fused"]["prepare_ns"]) / (saving * 1e6))
            )
        for p in POLICIES:
            trials = [x for d in workers for x in d["complete"] if x["policy"] == p]
            ev.check(len(trials) == 4, "Missing generation")
            a["answers"][p] = {
                k + "_s": sum(x[k + "_ns"] for x in trials) / 2e9
                for k in ("first", "total")
            }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--measure", type=int, choices=routes.INDICES)
    ap.add_argument("--folder", type=Path, default=OUT)
    ap.add_argument("--inputs", type=Path, default=OUT.parent)
    ap.add_argument("--git", action="store_true")
    ap.add_argument("--write", action="store_true")
    for name in ("root", "cached", "fixtures"):
        ap.add_argument("--" + name, type=Path)
    a = ap.parse_args()
    if a.measure is not None:
        return pf.measure(
            a,
            probe=partial(probe, inputs=a.inputs),
            validate=audit,
            drivers=DRIVERS,
            options=graphs.OPTIONS,
            sources=SOURCES,
        )
    rows = []
    common = None
    for i in routes.INDICES:
        d = ev.read(a.folder / pf.filename(i))
        c = audit(d, a.inputs, i, a.git)
        if common is None:
            common = c
        ev.check(common == c, "Changed packages")
        rows.append(d)
    result = summarize(rows)
    target = a.folder / "summary.json"
    if a.write:
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(target) == result, "Changed replay report")
    for mode, v in result.items():
        print(mode, v["answers"])


if __name__ == "__main__":
    main()
