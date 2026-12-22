"""Measure preparation and replay of staged prompt graphs, with changed inputs."""

import argparse
import json
import sys
from contextlib import contextmanager
from functools import partial
from importlib import import_module
from math import ceil
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_prompt_routes as routes
from check_hf_prompt_routes import ev, pf

OUT = routes.OUT.parent / "hf-route-graphs"
DRIVERS = (*routes.DRIVERS, Path(__file__).resolve())
SOURCES = routes.SOURCES | {"torch-ext/gb10_qwen4_lowbit/prefill_graph.py"}
OPTIONS = (*routes.OPTIONS, "--prefill-graph", "38")
TAILS = {
    "prefix13": "d68b3fc95f38bda52afd2ccb5eeec8e014a0b86d8a38a4796ecf241c38551c8e",
    "prose": "667723c112aed496b77efca52ebdf6e098a1038915dd639eb317a5bb12395d84",
    "conv": "0008f580977367cc4ddf62fa69a4b881c36bbaf9c7542f0fbcd2d0faf8d773aa",
    "struct": "98a5bb1d451b695b974dbad2d23db7ef804421fcc4b8632afb180846114d8932",
    "prefix128": "3ac4a38d0c87a2eb04ff4aafa02c9aaea2ddae2052c6594922ae967e17adf496",
    "prefix129": "7e1c1a88b48918ebc9dccbda6fde607d9464f828c8495fbe15787a770066bfba",
    "prefix255": "bd0614a1ab8b0c8ed794750db4dc30907606567db69ae40823f914901b589687",
}
LONG = {
    "prefix256": "64f18408ac0cbd84931302cbe9e614479c62e8d71409111aa97cae98bfb3efcb",
    "prefix257": "5f7817548cc9e6060945b437b8d65799a73625a20b0c169fb19e5e2089524f07",
    "prefix511": "df71f2d2fd811be7fea931e0e0004dc1ab36ee8c2a6dc32d8155f535713d0028",
    "prefix512": "dda0ac8bc88d0be20f91f77627ba5d7a75e549b4bf22eaac600ee1571dafc664",
    "prefix513": "c466719d3959b08b92c4efb0926efe995696811d338ef10b9f28b04de20b8bac",
    "prefix1023": "2ad5e067cb0a8f6c4e08ce87dd1ef155f21bf3091f516b55fc8d7f712f7c2b51",
    "prefix1024": "3981c24a094a52d9492f26a97f6992aa5cf97da73ec321fa55a85c9be694ba5f",
    "prefix1025": "a605b4e1c52922ea59c9e112a8f4df3135f3e6afbe66397f7e04e2fe5c4f5ccf",
    "prefix2048": "b9c48a7b6be31e9524f4b027d604c8923e66383bcd22fa7d0c59d8a0b5428340",
    "4096-table": "6a58701f4ec48cd00ed755dcd00c0090c95a6ee8f2d95c11878f64239ec46bc2",
    "4096-explain": "6a58701f4ec48cd00ed755dcd00c0090c95a6ee8f2d95c11878f64239ec46bc2",
}
LENGTHS = {k: routes.PROMPTS[k] for k in TAILS}
MIXERS = {k: routes.PROMPTS[k] for k in LONG}
MIX_OUT = OUT.with_name("hf-mixer-graphs")
MIX_ANSWERS = ("4096-table", "4096-explain")
POLICIES = ("direct", "graph")
ANSWERS = ("conv", "prose")


MIX_SOURCES = SOURCES | {
    "torch-ext/gb10_qwen4_lowbit/mapped_grams.py",
    "torch-ext/gb10_qwen4_lowbit/gram_transfer.py",
}


def host_state(api):
    live = import_module(api.__name__ + ".mapped_grams")._LIVE
    if live is None:
        return None
    t = live[2]
    ev.check(not t._unused, "Prepared host slot was not captured")
    return {
        "capacity": t.storage.numel(),
        "used": t.used,
        "extra": [v.numel() for v in t._extra],
    }


def audit_host(mode, i, states):
    steps = ordered(i, True)
    ev.check(
        type(states) is list and len(states) == 1 + len(steps), "Missing host counters"
    )
    if mode == "w3-shared":
        ev.check(all(x is None for x in states), "Unexpected W3 host mapping")
        return
    ev.check(mode == "bf16", "Unexpected host precision")
    for v in states:
        ev.check(
            type(v) is dict
            and set(v) == {"capacity", "used", "extra"}
            and type(v["used"]) is int
            and type(v["capacity"]) is int
            and v["capacity"] == 16 << 20
            and 0 < v["used"] <= v["capacity"]
            and v["used"] % 256 == 0
            and type(v["extra"]) is list
            and all(
                type(s) is int and 0 < s <= _host_bytes(2048) and s % 256 == 0
                for s in v["extra"]
            )
            and sum(v["extra"]) <= 64 << 20,
            "Invalid host transfer budget",
        )
    ev.check(not states[0]["extra"], "Expected a fresh worker")
    for key, a, b in zip(steps, states[:-1], states[1:], strict=True):
        size = _host_bytes(MIXERS[key])
        if a["used"] + size <= a["capacity"]:
            ev.check(
                b["used"] == a["used"] + size and a["extra"] == b["extra"],
                "Incorrect base allocation",
            )
        else:
            ev.check(
                a["used"] == b["used"] and b["extra"] == [*a["extra"], size],
                "Incorrect extra allocation",
            )


def _host_bytes(n):
    return (n * 16 * (8 + 128 * 2) + 255) // 256 * 256


def schedule(i):
    p, q = routes.order(i, POLICIES)
    # For each order every policy sees both unrelated sequences. Each
    # replay of a captured graph must read its newly supplied token IDs.
    return [
        (policy, side)
        for _ in range(4)
        for first, second in (("a", "b"), ("b", "a"))
        for policy, side in ((p, first), (q, second), (q, first), (p, second))
    ]


def ordered(i, mix=False):
    return routes.order(i, MIXERS if mix else LENGTHS)


def clock(d, i, mix=False):
    answers = MIX_ANSWERS if mix else ANSWERS
    expected = [
        (key, policy, side) for key in ordered(i, mix) for policy, side in schedule(i)
    ]
    for (k, p, s), row in zip(expected, d["calls"], strict=True):
        ev.check(
            row["key"] == k
            and row["policy"] == p
            and row["input"] == s
            and row["id"] == d["prompt" if s == "a" else "tail"][k]["id"]
            and type(row["ns"]) is int
            and row["ns"] > 0,
            "Changed order, input, first token or time",
        )
    keys = [
        (k, p)
        for k in ordered(i, mix)
        if k in answers
        for p in routes.order(i, POLICIES)
    ]
    for (k, p), row in zip(keys, d["complete"], strict=True):
        ev.check(row["policy"] == p, "Wrong complete order")
        pf.timed(row, k, d["answer"][k])


def audit(d, inputs, i, git, mix=False):
    tails, lengths, answers = (
        (LONG, MIXERS, MIX_ANSWERS) if mix else (TAILS, LENGTHS, ANSWERS)
    )
    prior = ev.read(inputs / "hf-prompt-routes" / pf.filename(i))
    routes.audit(prior, inputs, i, git)
    common, ref = pf.environment(
        d,
        inputs,
        i,
        git,
        drivers=DRIVERS,
        options=OPTIONS,
        sources=MIX_SOURCES if mix else SOURCES,
        cli_reference=prior["prompt"] if mix else None,
    )
    if mix:
        audit_host(d["mode"], i, d["host"])
    cli = d["cli"]
    ev.check(
        cli["prefill_graph"] is True
        and cli["prompt_route_replay"] is True
        and cli["prompt_route_layers"] == 40,
        "Missing CLI replay",
    )
    ev.check(
        d["previous"] == prior["verified"]
        and all(
            set(d[field]) == set(tails)
            for field in ("prompt", "tail", "events", "graphs")
        )
        and set(d["answer"]) == set(answers),
        "Wrong reference or incomplete inputs",
    )
    for k, n in lengths.items():
        a = d["prompt"][k]
        b = d["tail"][k]
        ev.check(
            a == prior["prompt"][k]
            and b["input"] == tails[k] != a["input"]
            and a["routes"] != b["routes"]
            and b["logits"] != a["logits"]
            and a["cache"] != b["cache"],
            "Stale input or replay",
        )
        pf.histogram(b["layer17"], n)
        for key in ("routes", "logits"):
            ev.sha(b[key])
        ev.cache_size(b["cache"], n)
        ev.tokens([b["id"]], 1)
        g = d["graphs"][k]
        ev.check(
            type(g["prepare_ns"]) is int
            and g["prepare_ns"] > 0
            and type(g["bytes"]) is int
            and 0 < g["bytes"] < 2**32
            and g["layers"] == 40,
            "Missing graph or invalid preparation",
        )
        ev.check(
            d["events"][k].keys() == g["proof"].keys() == {"a", "b"},
            "Missing independent replay",
        )
        for label, x in (("a", a), ("b", b)):
            pf.dispatch(d["events"][k][label], n, d["arm"], direct=True)
            got = g["proof"][label]
            ev.check(
                got["replay"] == {"prefill_replay": 1, "job_transfer": 1}
                and got["logits"] == x["logits"]
                and got["cache"] == ev.fingerprint(x["cache"])
                and got["id"] == x["id"]
                and got["jobs"] == got["control"],
                "Different graph result",
            )
            ev.sha(got["jobs"])
    for k in answers:
        ev.check(
            d["answer"][k] == prior["answer"][k]
            and (mix or d["answer"][k] == ref["proof"][k]),
            "Changed complete answer",
        )
    clock(d, i, mix)
    return common


@contextmanager
def select(runner, plan, policy):
    n = plan.n
    ev.check(not runner._prefill_graphs, "Unexpected cached prompt")
    if policy == "graph":
        runner._prefill_graphs[n] = plan
    try:
        yield
    finally:
        runner._prefill_graphs.clear()


def replay_proof(api, runner, plan, x, p, control):
    from collections import Counter

    import record as r
    import torch

    pg = import_module(api.__name__ + ".prefill_graph")
    # Check that each verification record is overwritten. Compare the MTP
    # features as well as every cache entry and the complete first logits.
    expected = runner._raw_inputs(x)
    plan._pending_marker()
    with select(runner, plan, "graph"), api.front.observe() as hits:
        ids, _ = runner.generate(x, 1)
    pg._compare(plan._result, expected)
    out = plan._result[0]
    v = out.logits.float().reshape(-1)
    ev.check(ids == [p["id"]] == [v.argmax().item()], "Different first replay token")
    return {
        "replay": dict(Counter(hits)),
        "id": ids[0],
        "logits": r.checksum(v),
        "cache": ev.fingerprint(r.cache_stamp(r.cached(out.cache), plan.n)),
        "control": control,
        "jobs": ev.fingerprint(torch.stack(plan._pending).tolist()),
    }


def trial(api, runner, items, k, d, expected):
    from unittest.mock import patch

    import basalt_speed_run as base
    import record as r
    import torch

    n = routes.PROMPTS[k]
    i = d["index"]
    events = d["events"][k] = {}
    proof = {}
    original = api.front._check_pending
    controls = []

    def inspect(pending):
        checked = original(pending)
        if checked:
            ev.check(len(checked) == 40, "Incomplete direct summaries")
            controls.append(ev.fingerprint(checked))
        return checked

    for label, field in (("a", "prompt"), ("b", "tail")):
        tmp = {"prompt": d[field], "events": {}, "arm": d["arm"]}
        with patch.object(api.front, "_check_pending", inspect):
            p, hits = pf.first(runner, api, items[label], n, k, tmp, direct=True)
        events[label] = hits
        proof[label] = p
    ev.check(len(controls) == 2, "Incomplete controls")
    prior = torch.cuda.memory_allocated()
    t = r.clock()
    runner.prepare_prefill(n)
    elapsed = r.clock() - t
    plan = runner._prefill_graphs.pop(n)
    record = d["graphs"][k] = {
        "bytes": torch.cuda.memory_allocated() - prior,
        "prepare_ns": elapsed,
        "layers": plan.route_layers,
        "proof": {},
    }
    for (label, p), control in zip(proof.items(), controls, strict=True):
        record["proof"][label] = replay_proof(
            api, runner, plan, items[label], p, control
        )
    for policy, s in schedule(i):
        with select(runner, plan, policy):
            x = items[s]
            start = r.clock()
            ids, _ = runner.generate(x, 1)
            ns = r.clock() - start
            ev.check(ids == [proof[s]["id"]], "Timed token differs")
            d["calls"].append(
                {"key": k, "input": s, "policy": policy, "ns": ns, "id": ids[0]}
            )
    print(i, k, elapsed, record["bytes"], file=sys.stderr, flush=True)
    if expected is not None:
        limit = pf.kr.MAXIMUM[pf.ANSWERS[k][1]] if k in pf.ANSWERS else 1200
        for policy in routes.order(i, POLICIES):
            with select(runner, plan, policy):
                p = base.verify_generation(runner, items["a"], limit)
                ev.check(p == expected, "Changed full answer on " + k)
                d["answer"][k] = p
                row = base.time_generation(runner, items["a"], p, limit)
                d["complete"].append(dict(row, key=k, policy=policy))


def sweep(runner, tok, buf, d, raw, ref, targets, *, inputs, mix=False):
    import record as r
    import torch

    # The first CLI request used a captured 38-token graph. Rebuild on the
    # same warm worker to clock preparation separately, one length at a time.
    ev.check(set(runner._prefill_graphs) == {38}, "Missing CLI plan")
    runner.clear_prefill_graphs()
    api = pf.setup(runner, buf, d)
    prior = ev.read(inputs / "hf-prompt-routes" / pf.filename(d["index"]))
    d.update(tail={}, graphs={}, previous=prior["verified"])
    if mix:
        d["host"] = [host_state(api)]
    for k in ordered(d["index"], mix):
        n = routes.PROMPTS[k]
        expected = None
        if k in pf.ANSWERS:
            cap, name = pf.ANSWERS[k]
            x = r.q.encode(tok, pf.kr.prompt(cap, name)).input_ids
            expected = prior["answer"][k]
            if d["mode"] == "bf16":
                ev.check(expected == targets[k], "Changed native Korean answer")
        else:
            ids = raw[k] if k in raw else raw["pp1"][:n]
            x = torch.tensor([ids], device="cuda", dtype=torch.long)
            if k in ANSWERS:
                expected = ref["proof"][k]
        data = {
            "a": x,
            "b": torch.tensor([raw["pp1"][-n:]], device="cuda", dtype=torch.long),
        }
        trial(api, runner, data, k, d, expected)
        if mix:
            d["host"].append(host_state(api))


def aggregate(rows, mix=False):
    ev.check([d["index"] for d in rows] == list(routes.INDICES), "Wrong worker order")
    result = {}
    for mode in ("bf16", "w3-shared"):
        workers = [d for d in rows if d["mode"] == mode]
        a, b = workers
        for field in ("prompt", "tail", "events", "answer"):
            ev.check(a[field] == b[field], "Different proof after reversal")
        data = result[mode] = {}
        cases = data["cases"] = {}
        for k in MIXERS if mix else LENGTHS:
            x, y = [d["graphs"][k] for d in workers]
            ev.check(x["proof"] == y["proof"], "Different replay proof")
            cost = (x["prepare_ns"] + y["prepare_ns"]) / 2
            cell = cases[k] = {"prepare_ns": cost, "bytes": max(x["bytes"], y["bytes"])}
            for policy in POLICIES:
                samples = [
                    r["ns"]
                    for d in workers
                    for r in d["calls"]
                    if r["key"] == k and r["policy"] == policy
                ]
                ev.check(len(samples) == 32, "Missing measurement")
                cell[policy + "_ns"] = median(samples)
                cell[policy + "_by_worker_ns"] = [
                    median(samples[:16]),
                    median(samples[16:]),
                ]
                for s in ("a", "b"):
                    cell[policy + "_" + s + "_ns"] = median(
                        r["ns"]
                        for d in workers
                        for r in d["calls"]
                        if r["key"] == k and r["policy"] == policy and r["input"] == s
                    )
            saved = cell["direct_ns"] - cell["graph_ns"]
            cell["payback"] = ceil(cost / saved) if saved > 0 else None
        data["complete"] = {
            policy: sum(
                r["total_ns"]
                for d in workers
                for r in d["complete"]
                if r["policy"] == policy
            )
            / 2
            for policy in POLICIES
        }
        data["generated"] = sum(x["tokens"] for x in a["answer"].values())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", type=int, choices=routes.INDICES)
    p.add_argument("--mixers", action="store_true")
    p.add_argument("--folder", type=Path)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--root", type=Path)
    p.add_argument("--fixtures", type=Path)
    p.add_argument("--cached", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if not a.folder:
        a.folder = MIX_OUT if a.mixers else OUT
    validate = partial(audit, mix=a.mixers)
    if a.measure is not None:
        ev.check(
            a.folder.resolve() != (a.inputs / "hf-prompt-routes").resolve(),
            "Refusing overlapping outputs",
        )
        return pf.measure(
            a,
            probe=partial(sweep, inputs=a.inputs, mix=a.mixers),
            validate=validate,
            drivers=DRIVERS,
            options=OPTIONS,
            sources=MIX_SOURCES if a.mixers else SOURCES,
        )
    rows = []
    common = None
    for i in routes.INDICES:
        d = ev.read(a.folder / pf.filename(i))
        tag = validate(d, a.inputs, i, a.git)
        if common is None:
            common = tag
        ev.check(common == tag, "Mixed kernel packages")
        rows.append(d)
    result = aggregate(rows, a.mixers)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Different schedule summary")
    for mode, value in result.items():
        print(mode, value["complete"], [x["payback"] for x in value["cases"].values()])


if __name__ == "__main__":
    main()
