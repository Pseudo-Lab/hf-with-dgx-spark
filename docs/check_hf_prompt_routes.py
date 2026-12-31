"""Time stable expert scheduling on short Qwen 4 requests, keeping the decoder fixed."""

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_prefill as pf
from check_hf_prefill import ev

OUT = pf.OUT.parent / "hf-prompt-routes"
DRIVERS = (*pf.DRIVERS, Path(__file__).resolve())
SOURCES = pf.SOURCES | {
    "src/ranked_routes.rs",
    "src/prompt_routes.rs",
    "torch-ext/gb10_qwen4_lowbit/prompt_routes.py",
}
OPTIONS = ("--prompt-routes",)
INDICES = (0, 3, 4, 7)
POLICIES = ("ranked", "direct")
# Same raw fixture, sealed prefixes on both sides of each change in geometry.
PREFIXES = {
    13: "2ccbf11b04ce20f8de1ef97139d8f0af6197500f21019b122084e9baf4d69985",
    97: "bedbbf1e4c05f0be2fbdacc2cbdfeeef333f0badfed58490e451b334451fa65b",
    128: "f05c7f48400791b8d1669b8ed35095985c860da84c8e8ade6c881ec6648cbc63",
    129: "0a1aa87ad5bee25f2e6168f5462f2e3271d818631e1d66aa79924eb7f4fb3d58",
    255: "6599e92eba5e2dd3a42d2851babf680359cded49d44a3a7fca04db9c1d620ca0",
    256: "4e9d9b47bca273e2bdd5853e6467aaf9fef4864fa26b4bfe7a0243401f63ed03",
    257: "fd45ee2a0fbad0e967122fe10eec2ae968b163b54ef882620b13911abeeccf35",
    511: "001e72dd733459821c18ee42ffdfdf022805f2402fef049e80907b60f9cbd89c",
    512: "f288d9914420fb0df0ea0ec72aef69d19b86fbec4da6db70f111b84dd812edfc",
    513: "e4a7a88a52368443bc60c32207e9a3336c34f7db0af002a73683a64672e5cb8f",
    1023: "0786b31b741cd53a250ad43784ee0cd80e05499694fa12e2bff62a8420eb49dc",
    1024: "ad7f78d75a52899e3107a4fca8519d0a8e691bf9571d10fdd74f07a33d5b5fd8",
    1025: "4971e5e562642f025bcdcd04c1217982f9ab3416eb5f601ccc3c5101912947f4",
    2048: "5fc4e85e840b9c7d0d4a8900823241341d19e2afd93801606365944c5ad5b33f",
    2049: "2ca7b615066a872b1894df633910668a47037cbe45b776af4235d99a5657d96b",
}
PROMPTS = {
    "conv": 38,
    "struct": 98,
    "prose": 19,
    **{f"prefix{n}": n for n in PREFIXES},
    **{k: n for k, n in pf.LENGTHS.items() if k.startswith("4096-")},
}
ANSWERS = ("conv", "prose", "4096-table", "4096-explain")
ORIGINAL = {
    0: "ea2a8525531dd2773ab659262436a0203193f8d8d96481e39af47b93a4e26033",
    3: "03b9896e6083d688a390c356e2093c83a7bb19a025735ca1d0db9afba19c8cbe",
    4: "256fea2f4a61a3a02ff2076c543eb8030e57341f6a6819a4c2b3804dd8b77d82",
    7: "73f2f581b09e78d5ac8aeea2f46e3e54b032d8badf71fd74a27bfa90e3f6745b",
}


def order(i, keys):
    ev.check(type(i) is int and i in INDICES, "Unknown worker")
    return list(keys)[:: (1 if i in INDICES[:2] else -1)]


def schedule(i):
    """Three ABBA blocks per key. Reverse input and policy order in a fresh worker."""
    plans = order(i, POLICIES)
    return [(key, p) for key in order(i, PROMPTS) for p in (plans + plans[::-1]) * 3]


def full(i):
    return [(k, policy) for k in order(i, ANSWERS) for policy in order(i, POLICIES)]


def proof(d, ref, original):
    ev.check(
        set(d["prompt"]) == set(PROMPTS)
        and set(d["events"]) == set(POLICIES)
        and set(d["answer"]) == set(ANSWERS),
        "Missing proof",
    )
    for policy in POLICIES:
        ev.check(set(d["events"][policy]) == set(PROMPTS), "Missing launch counts")
    ev.check(
        d["matched"] == {k: ev.fingerprint(d[k]) for k in ("prompt", "answer")},
        "Different schedule outputs",
    )
    for k, n in PROMPTS.items():
        p = d["prompt"][k]
        if k.startswith("prefix"):
            digest = PREFIXES[n]
        elif k in pf.ANSWERS:
            digest = pf.kr.PINS[k]["ids"]
        else:
            digest = ref["fixtures"]["sha256"][k]
        ev.check(p["input"] == digest, "Changed input")
        if k in original["prompt"]:
            ev.check(p == original["prompt"][k], "Different historical prefill")
        pf.histogram(p["layer17"], n)
        ev.sha(p["routes"])
        ev.tokens([p["id"]], 1)
        ev.sha(p["logits"])
        ev.cache_size(p["cache"], n)
        for policy in POLICIES:
            pf.dispatch(
                d["events"][policy][k],
                n,
                d["arm"],
                direct=policy == "direct" and n <= 2048,
            )
        if n > 2048:
            ev.check(
                d["events"]["direct"][k] == d["events"]["ranked"][k],
                "Different fallback",
            )
    for k, p in d["answer"].items():
        expected = original["answer"][k] if k in pf.ANSWERS else ref["proof"][k]
        ev.check(p == expected, "Changed complete logits, tokens or cache")


def timings(d, i):
    for (k, policy), row in zip(schedule(i), d["calls"], strict=True):
        ev.check(
            row["key"] == k
            and row["policy"] == policy
            and row["id"] == d["prompt"][k]["id"]
            and type(row["ns"]) is int
            and row["ns"] > 0,
            "Wrong first token or clock",
        )
    for (k, policy), row in zip(full(i), d["complete"], strict=True):
        ev.check(row["policy"] == policy, "Changed complete order")
        pf.timed(row, k, d["answer"][k])


def audit(d, inputs, i, git):
    common, ref = pf.environment(
        d, inputs, i, git, drivers=DRIVERS, options=OPTIONS, sources=SOURCES
    )
    ev.check(
        d["cli"]["prompt_route_layers"] == 40 and d["cli"]["reuse_preflight"] is True,
        "Unverified CLI",
    )
    original = ev.read(inputs / "hf-prefill" / pf.filename(i))
    ev.check(original["verified"] == ORIGINAL[i], "Changed reference")
    pf.audit(original, inputs, i, git)
    proof(d, ref, original)
    timings(d, i)
    return common


@contextmanager
def session(module, policy):
    # JSONL only needs the CLI counters for its first call. Do not append to
    # that list under clocks. first() installs a fresh watcher for proof.
    ev.check(
        module._ACTIVE.get() is True and module._PENDING.get() is None,
        "Missing direct mode",
    )
    watch = module.front._WATCH.set(None)
    token = module._ACTIVE.set(policy == "direct")
    try:
        yield
    finally:
        module._ACTIVE.reset(token)
        module.front._WATCH.reset(watch)
    ev.check(module._PENDING.get() is None, "Leaked route checks")


def sweep(runner, tok, buf, d, raw, ref, targets):
    from importlib import import_module

    import basalt_speed_run as base
    import record as r
    import torch

    i = d["index"]
    api = pf.setup(runner, buf, d)
    module = import_module(api.__name__ + ".prompt_routes")
    items = {}
    for k, n in PROMPTS.items():
        if k in pf.ANSWERS:
            cap, name = pf.ANSWERS[k]
            items[k] = r.q.encode(tok, pf.kr.prompt(cap, name)).input_ids
        else:
            ids = raw["pp1"][:n] if k.startswith("prefix") else raw[k]
            items[k] = torch.tensor([ids], device="cuda", dtype=torch.long)

    def log(*args):
        print(i, d["arm"], *args, file=sys.stderr, flush=True)

    # Separate untimed verification. Retain one common proof plus the second
    # digest after requiring the entire dictionaries to match in memory.
    candidates = {}
    for policy in order(i, POLICIES):
        data = candidates[policy] = {
            "arm": d["arm"],
            "events": {},
            "prompt": {},
            "answer": {},
        }
        with session(module, policy):
            for k in order(i, PROMPTS):
                n = PROMPTS[k]
                p, events = pf.first(
                    runner,
                    api,
                    items[k],
                    n,
                    k,
                    data,
                    direct=policy == "direct" and n <= 2048,
                )
                log("proof", k, policy, ev.fingerprint(p), events["job_transfer"])
        d["events"][policy] = data["events"]
    d["prompt"] = candidates["ranked"]["prompt"]
    ev.check(d["prompt"] == candidates["direct"]["prompt"], "Different prompt")
    log("timing", len(schedule(i)))
    for k, policy in schedule(i):
        with session(module, policy):
            x = items[k]
            start = r.clock()
            ids, _ = runner.generate(x, 1)
            dt = r.clock() - start
            ev.check(ids == [d["prompt"][k]["id"]], "Different first token")
            d["calls"].append({"policy": policy, "key": k, "id": ids[0], "ns": dt})
    for k, policy in full(i):
        with session(module, policy):
            x = items[k]
            limit = pf.kr.MAXIMUM[pf.ANSWERS[k][1]] if k in pf.ANSWERS else 1200
            p = base.verify_generation(runner, x, limit)
            candidates[policy]["answer"][k] = p
            if k not in pf.ANSWERS:
                ev.check(p == ref["proof"][k], "Different full short answer")
            elif d["mode"] == "bf16":
                ev.check(p == targets[k], "Different native Korean answer")
            sample = base.time_generation(runner, x, p, limit)
            d["complete"].append(dict(sample, policy=policy, key=k))
            log("answer", k, policy, p["tokens"], sample["total_ns"])
    d["answer"] = candidates["ranked"]["answer"]
    ev.check(d["answer"] == candidates["direct"]["answer"], "Different answers")
    d["matched"] = {
        k: ev.fingerprint(candidates["direct"][k]) for k in ("prompt", "answer")
    }


def aggregate(rows):
    ev.check([d["index"] for d in rows] == list(INDICES), "Wrong worker order")
    result = {}
    for mode in ("w3-shared", "bf16"):
        workers = [d for d in rows if d["mode"] == mode]
        a, b = workers
        for key in ("prompt", "answer", "events"):
            ev.check(a[key] == b[key], "Changed result after reversing orders")
        values = result[mode] = {}
        for policy in POLICIES:
            times = {}
            for k, n in PROMPTS.items():
                samples = [
                    x["ns"]
                    for d in workers
                    for x in d["calls"]
                    if x["key"] == k and x["policy"] == policy
                ]
                times[k] = {
                    "median_ns": median(samples),
                    "min_ns": min(samples),
                    "max_ns": max(samples),
                    "by_worker_ns": [median(samples[:6]), median(samples[6:])],
                    "tokens_s": n * 1e9 / median(samples),
                }
            finished = [
                x for d in workers for x in d["complete"] if x["policy"] == policy
            ]
            total = sum(x["total_ns"] for x in finished) / 2
            generated = sum(p["tokens"] for p in a["answer"].values())
            # The 2,049-row control never selects the new kernel.
            active = [k for k, n in PROMPTS.items() if n <= 2048]
            values[policy] = {
                "cases": times,
                "active_ns": sum(times[k]["median_ns"] for k in active),
                "complete_ns": total,
                "generated": generated,
                "generation_tokens_s": generated * 1e9 / total,
            }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", type=int, choices=INDICES)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--root", type=Path)
    p.add_argument("--fixtures", type=Path)
    p.add_argument("--cached", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.measure is not None:
        ev.check(
            a.folder.resolve() != (a.inputs / "hf-prefill").resolve(),
            "Refusing overlapping outputs",
        )
        return pf.measure(
            a,
            probe=sweep,
            validate=audit,
            drivers=DRIVERS,
            options=OPTIONS,
            sources=SOURCES,
        )
    rows = []
    common = None
    for i in INDICES:
        d = ev.read(a.folder / pf.filename(i))
        tag = audit(d, a.inputs, i, a.git)
        if common is None:
            common = tag
        ev.check(common == tag, "Mixed kernel packages")
        rows.append(d)
    result = aggregate(rows)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Different schedule summary")
    for mode in result:
        for policy, v in result[mode].items():
            print(mode, policy, v["active_ns"], v["generation_tokens_s"])


if __name__ == "__main__":
    main()
