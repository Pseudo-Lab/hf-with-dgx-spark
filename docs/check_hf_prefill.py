"""Audit lossless expert prefill and answer generation through offline HF packages."""

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_hf_wide as wide
import ranked_inputs as kr
from check_hf_wide import ev, fixtures, retrieval_check, search_check, snapshot

OUT = ev.OUT.parent / "hf-prefill"
ORDER = ("w3", "default", "fused", "staged", "staged", "fused", "default", "w3")
NATIVE = {
    4096: "f748325256f75f8d7ed18c36dc36db5ea4a030d52cc3eff161679fc8bee98bac",
    8192: "4c6c34b2c31e11041c1f5746c556d281c3f6dc38cc4bf0f625c21d2354778ae9",
    16384: "37814b0c4afb9767ba794ceeb4af8530b076aec969feae1529a33d7b4634efb7",
    32768: "e666b403ef29078b7933d57b06422bd9b54f9fb0bd1834b9065d45b6b9c81388",
}
# The Korean prompts and their native answers were independent of tile tuning.
ANSWERS = {f"{cap}-{task}": (cap, task) for cap in NATIVE for task in kr.rows(cap)}
LENGTHS = {
    "conv": 38,
    "cut": 8154,
    "pp1": 16676,
    **{k: kr.LENGTH[c] for k, (c, _) in ANSWERS.items()},
}
CUT = "7362b02e166bad1074eed1f1b0f9eda80001185cd27e5e1f541da7564964d8fb"
SOURCES = wide.SOURCES | {
    "ranked_inputs.py",
    "src/exponent.rs",
    "src/exponent_stage.rs",
    "src/prefill.rs",
    "src/staged_prefill.rs",
    *{
        "torch-ext/gb10_qwen4_lowbit/" + n + ".py"
        for n in (
            "front",
            "kernels",
            "exponent",
            "exponent_stage",
            "prompt_mix",
            "decoder",
        )
    },
}
DRIVERS = (Path(__file__).resolve(), HERE / "check_hf_wide.py")
FLAGS = (
    "rust_scan",
    "fused_delta_prepare",
    "pipelined_qsa",
    "sparse_values",
    "fused_residual",
)


def config(i):
    arm = ORDER[i]
    mode = "w3-shared" if arm == "w3" else "bf16"
    return (
        mode,
        arm,
        wide.command(mode, "wide")
        + (["--bf16-prefill", arm] if arm in ("fused", "staged") else []),
    )


def order(i):
    keys = list(LENGTHS)
    if i >= len(ORDER) // 2:
        keys.reverse()
    return keys


def native(inputs):
    targets = {}
    for cap, digest in NATIVE.items():
        d = ev.read(inputs / "ranked-suffix" / f"{cap}-reference.json")
        ev.check(
            d["verified"]
            == digest
            == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
            "Changed native Korean record",
        )
        for name in kr.rows(cap):
            targets[f"{cap}-{name}"] = d["proof"]["reference"][name]
    return targets


def filename(i):
    return f"{i}-{ORDER[i]}.json"


def histogram(payload, n):
    encoded = bytes.fromhex(payload)
    ev.check(len(encoded) == 512 and payload == encoded.hex(), "Bad packed counts")
    counts = [int.from_bytes(encoded[i : i + 2], "little") for i in range(0, 512, 2)]
    ev.check(max(counts) <= n and sum(counts) == n * 8, "Invalid expert histogram")
    return counts


def dispatch(hits, n, arm, *, direct=False):
    ev.check(
        hits.get("routed") == 40
        and hits.get("residual") == 80
        and all(type(v) is int and 0 < v <= 80 for v in hits.values()),
        "Missing expert or residual",
    )
    staged = arm == "staged"
    w3 = arm == "w3"
    plans = {k: v for k, v in hits.items() if k.startswith("prompt_routes_")}
    if direct:
        ev.check((w3 or staged) and 13 <= n <= 2048, "Unsupported direct prompt")
        width = next(x for x in (128, 512, 1024, 2048) if x >= n)
        ev.check(plans == {f"prompt_routes_{width}": 40}, "Wrong route kernel")
    else:
        ev.check(not plans, "Unexpected direct schedule")
    ev.check(
        hits.get("exp_staged", 0) == 40 * staged
        and hits.get("w3_inverse", 0) == 40 * ((staged or w3) and not direct)
        and hits.get("w3_prompt_inverse", 0) == 40 * (w3 and direct)
        and hits.get("job_transfer", 0)
        == (1 if direct else 40 * (staged or w3 or n <= 8192))
        and hits.get("extended_w3", 0) == 40 * (w3 and n > 8192),
        "Wrong expert path",
    )
    for label, active in (("exp", staged), ("w3", w3)):
        names = {k: v for k, v in hits.items() if k.startswith(label + "_fused_")}
        ev.check(
            bool(names) == active and all(v <= 40 for v in names.values()),
            "Wrong fused gate",
        )
        if active:
            ev.check(
                sum(v for k, v in names.items() if k.endswith("_up")) >= 40,
                "Missing gate",
            )
            if n >= 2045 or direct:
                ev.check(
                    names.get(label + "_fused_long_up")
                    == names.get(label + "_fused_long_down")
                    == 40,
                    "Missing long tiles",
                )


def answer(p, k):
    n = p["tokens"]
    cap, task = ANSWERS[k]
    ev.check(
        type(n) is int
        and 2 <= n <= kr.MAXIMUM[task]
        and type(p["eos"]) is bool
        and (p["eos"] or n == kr.MAXIMUM[task]),
        "Wrong Korean stop",
    )
    for name in ("logits", "output"):
        ev.sha(p[name])
    ev.cache_size(p["cache"], kr.LENGTH[cap] + n - 1)


def timed(row, k, p):
    a, b, c = [row[t + "_ns"] for t in ("first", "last", "total")]
    ev.check(
        all(type(t) is int for t in (a, b, c))
        and 0 < a < b <= c
        and row["key"] == k
        and row["output"] == p["output"]
        and row["cache"] == ev.fingerprint(p["cache"]),
        "Changed timed answer",
    )


def environment(
    d,
    inputs,
    i,
    git,
    *,
    drivers=DRIVERS,
    options=(),
    sources=SOURCES,
    cli_reference=None,
    cli_key="conv",
    configuration=config,
):
    mode, arm, flags = configuration(i)
    flags.extend(options)
    ref = wide.anchor(inputs, mode)
    ev.check(
        d["index"] == i
        and d["arm"] == arm
        and d["command"] == flags
        and d["mode"] == mode
        and d["source"] == ref.get("source")
        and d["anchor"] == ref["verified"]
        and d["fixtures"] == ref["fixtures"],
        "Mismatched prefill arm",
    )
    retrieval_check.provenance(d, ref, sources, git, builds=search_check.BUILDS)
    common = snapshot.settings(d, mode, git)
    rev = d["hub"]["revision"]
    ev.check(
        all(t["kernel"]["commit"] == rev for t in d["build"].values())
        and set(d["drivers"]) == {path.name for path in drivers},
        "Mixed packages",
    )
    for path in drivers:
        s = d["drivers"][path.name]
        ev.sha(s)
        if git:
            ev.check(s == snapshot.summarize.historical(rev, path), "Changed driver")
    ev.check(0 < d["peak"] <= d["reserved"] < 100 * 2**30, "Bad memory")
    spec = d["cli"]
    # Most smoke tests start with the 38-token prompt. A long-only graph
    # study supplies the independently authenticated route panel.
    prompt = d["prompt"] if cli_reference is None else cli_reference
    ev.check(
        cli_key in prompt and cli_key in LENGTHS, "Missing CLI first-token reference"
    )
    ev.check(
        spec["prompt_tokens"] == LENGTHS[cli_key]
        and spec["engine"] == "stream"
        and spec["profile"] == ("lossless-plus" if mode == "bf16" else "user-cache")
        and spec["device_preflight"] is True
        and spec["linked_commit_plans"] == 8
        and spec["draft_graphs"] == 23
        and spec.get("bf16_prefill") == (arm if arm in ("staged", "fused") else None)
        and spec.get("bf16_expert_layers") == (40 if arm == "staged" else None)
        and all(spec.get(k + "_requested", False) is (arm != "default") for k in FLAGS)
        and spec["generated_ids"] == [prompt[cli_key]["id"]],
        "Incorrect first prompt",
    )
    return common, ref


def audit(d, inputs, i, git, *, drivers=DRIVERS, options=()):
    mode, arm, _ = config(i)
    common, ref = environment(d, inputs, i, git, drivers=drivers, options=options)
    target = native(inputs)
    ev.check(
        d.get("w3_answer")
        == (ev.fingerprint(ref["proof"]["pp1"]) if arm == "w3" else None),
        "Missing W3 pp1 check",
    )
    ev.check(
        set(d["prompt"]) == set(LENGTHS) and set(d["answer"]) == set(ANSWERS),
        "Missing test",
    )
    for k, n in LENGTHS.items():
        p = d["prompt"][k]
        histogram(p["layer17"], n)
        ev.sha(p["routes"])
        ev.tokens([p["id"]], 1)
        ev.sha(p["logits"])
        ev.cache_size(p["cache"], n)
        expected = (
            kr.PINS[k]["ids"]
            if k in ANSWERS
            else (CUT if k == "cut" else d["fixtures"]["sha256"][k])
        )
        ev.check(p["input"] == expected, "Wrong input IDs")
        dispatch(d["events"][k], n, arm)
    for k, p in d["answer"].items():
        answer(p, k)
        ev.check(
            mode != "bf16" or p == target[k],
            "Different native Korean answer, logit or state",
        )
    timing(d, i)
    return common


def timing(d, i):
    keys = order(i)
    ev.check([s["key"] for s in d["calls"]] == keys + keys[::-1], "Wrong repeat order")
    for s in d["calls"]:
        ev.check(
            s["id"] == d["prompt"][s["key"]]["id"]
            and type(s["ns"]) is int
            and s["ns"] > 0,
            "Wrong first token or clock",
        )
    ev.check(len(d["complete"]) == len(ANSWERS), "Missing answer")
    for k, s in zip((k for k in keys if k in ANSWERS), d["complete"], strict=True):
        timed(s, k, d["answer"][k])


def setup(runner, buf, d):
    from importlib import import_module

    api = import_module(type(runner).__module__.rsplit(".", 1)[0])
    (row,) = [
        json.loads(line) for line in buf.getvalue().splitlines() if line.startswith("{")
    ]
    ev.check(
        runner.head is None
        and runner.capacity == 32768
        and row["reuse_preflight"] is True
        and "prefix_reuse" not in row
        and not runner._prefill_graphs,
        "Wrong target",
    )
    wanted = {
        "prompt_tokens",
        "prompt_route_layers",
        "prefill_graph",
        "prompt_route_replay",
        "engine",
        "profile",
        "generated_ids",
        "bf16_prefill",
        "bf16_expert_layers",
        "device_preflight",
        "linked_commit_plans",
        "draft_graphs",
        "reuse_preflight",
        "prefill_dispatch",
        *{k + "_requested" for k in FLAGS},
    }
    d["cli"] = {k: v for k, v in row.items() if k in wanted}
    return api


def first(runner, api, x, n, k, d, *, direct=False, verify_launches=dispatch):
    """Hash the first logit vector and cache and all 40 decisions, outside clocks."""
    import hashlib
    from unittest.mock import patch

    import record as r
    import torch

    original = type(runner)._prefill
    routed = api.front.routed
    ev.check(x.shape == (1, n), "Bad prompt extent")
    p = {"input": r.digest(x[0].tolist())}

    def capture(self, ids, p=p, n=n, x=x):
        out = original(self, ids)
        ev.check("id" not in p and ids.shape == x.shape, "Repeated prefill")
        y = out.logits.float().reshape(-1)
        ev.check(y.numel() == ev.V and torch.isfinite(y).all().item(), "Bad score")
        p.update(
            id=y.argmax().item(),
            logits=r.checksum(y),
            cache=r.cache_stamp(r.cached(out.cache), n),
        )
        return out

    # Outside timers only. Retain all 40 route tensors until the
    # prefill finishes. Publish a digest and one set of counts only.
    choices = []

    def observe(x, ids, gates, *args, choices=choices):
        choices.append((ids.clone(), gates.clone()))
        return routed(x, ids, gates, *args)

    with (
        patch.object(api.front, "routed", observe),
        patch.object(type(runner), "_prefill", capture),
        api.front.observe() as hits,
    ):
        ids, _ = runner.generate(x, 1)
    ev.check(
        ids == [p["id"]] and len(choices) == 40, "Greedy mismatch or missing routes"
    )
    h = hashlib.sha256()
    for level, (selected, gates) in enumerate(choices):
        ev.check(
            selected.shape == gates.shape == (n, 8)
            and selected.dtype == torch.int64
            and gates.dtype == torch.bfloat16,
            "Bad routing",
        )
        h.update(r.bits(selected).cpu().numpy())
        h.update(r.bits(gates).cpu().numpy())
        if level == 17:
            counts = selected.flatten().cpu().bincount(minlength=256).tolist()
            p["layer17"] = b"".join(
                value.to_bytes(2, "little") for value in counts
            ).hex()
            histogram(p["layer17"], n)
    p["routes"] = h.hexdigest()
    choices.clear()
    del selected, gates
    d["prompt"][k] = p
    events = d["events"][k] = dict(Counter(hits))
    verify_launches(events, n, d["arm"], direct=direct)
    return p, events


def run(runner, tok, buf, d, raw, ref, targets):
    import basalt_speed_run as base
    import record as r
    import torch

    api = setup(runner, buf, d)
    items = {
        k: torch.tensor(
            [raw["pp1"][:8154] if k == "cut" else raw[k]],
            device="cuda",
            dtype=torch.long,
        )
        for k in ("conv", "cut", "pp1")
    }
    for k, (cap, name) in ANSWERS.items():
        items[k] = r.q.encode(tok, kr.prompt(cap, name)).input_ids
    keys = order(d["index"])

    def log(*args):
        print(d["index"], d["arm"], *args, file=sys.stderr, flush=True)

    for k in keys:
        p, events = first(runner, api, items[k], LENGTHS[k], k, d)
        log("prompt", k, ev.fingerprint(p), events.get("exp_staged", 0))

    for k in keys + keys[::-1]:
        x = items[k]
        a = r.clock()
        ids, _ = runner.generate(x, 1)
        dt = r.clock() - a
        ev.check(ids == [d["prompt"][k]["id"]], "Different timed first token")
        d["calls"].append({"key": k, "id": ids[0], "ns": dt})
        log("one", k, round(LENGTHS[k] * 1e9 / dt, 2))

    for k in keys:
        if k not in ANSWERS:
            continue
        x = items[k]
        limit = kr.MAXIMUM[ANSWERS[k][1]]
        p = d["answer"][k] = base.verify_generation(runner, x, limit)
        answer(p, k)
        if d["mode"] == "bf16":
            ev.check(p == targets[k], "Different complete BF16 generation " + k)
        sample = base.time_generation(runner, x, p, limit)
        sample["key"] = k
        d["complete"].append(sample)
        log("answer", k, p["tokens"], round(sample["total_ns"] / 1e9, 4))
    if d["mode"] == "w3-shared":
        ev.check(
            base.verify_generation(runner, items["pp1"], 32) == ref["proof"]["pp1"],
            "Changed W3 answer on pp1",
        )
        d["w3_answer"] = ev.fingerprint(ref["proof"]["pp1"])


def measure(
    a,
    *,
    probe=run,
    validate=audit,
    drivers=DRIVERS,
    options=(),
    sources=SOURCES,
    extra_prompts=(),
    configuration=config,
    prompt_factory=None,
    generate_tokens=1,
):
    """Build one verified worker, allowing a matched within-worker comparison."""
    ev.check(
        "kernels" not in sys.modules and "huggingface_hub" not in sys.modules,
        "Use a fresh process",
    )
    i = a.measure
    mode, arm, flags = configuration(i)
    flags.extend(options)
    ev.check(
        a.root and a.fixtures and ((a.cached is None) == (mode == "bf16")),
        "Expected matching snapshot, cache and fixtures",
    )
    path = a.folder / filename(i)
    pending = path.with_suffix(".pending")
    ev.check(not path.exists() and not pending.exists(), "Use fresh paths")
    a.folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp).resolve() / "hub"
        snapshot.hub.offline(tmp, cache)
        staged = snapshot.hub.stage(snapshot.hub.PACKAGES, cache)
        rev = staged[snapshot.ORDER[0]][1].name
        counts = snapshot.metadata(staged, rev)
        import generate
        import record as r
        import study
        import torch

        import kernels

        r.setup()
        ref = wide.anchor(a.inputs, mode)
        targets = native(a.inputs)
        raw = fixtures.tokens(a.fixtures)
        load = snapshot.Loader(staged, snapshot.PINS[mode], kernels.get_kernel)
        d = r.named_environment({k: retrieval_check.source(k) for k in sorted(sources)})
        d.update(
            index=i,
            mode=mode,
            arm=arm,
            command=flags,
            anchor=ref["verified"],
            fixtures=fixtures.manifest(raw),
            source=study.file_hash(a.cached) if a.cached else None,
            build={
                p.name: study.experiment.check_build(p) for p in search_check.BUILDS
            },
            drivers={p.name: study.file_hash(p) for p in drivers},
            prompt={},
            events={},
            answer={},
            calls=[],
            complete=[],
        )
        ev.check(
            d["source"] == ref.get("source") and d["fixtures"] == ref["fixtures"],
            "Invalid inputs",
        )
        buf = io.StringIO()

        startup = (
            prompt_factory(a)
            if prompt_factory
            else [raw[k] for k in ("conv", *extra_prompts)]
        )

        def after(runner, tok, inputs):
            ev.check(
                [x.flatten().tolist() for x in inputs] == startup,
                "Different first input",
            )
            probe(runner, tok, buf, d, raw, ref, targets)

        sys.argv = [
            "generate.py",
            str(a.root),
            *flags,
            *(["--cached", str(a.cached)] if a.cached else []),
            "--jsonl",
            "--prompt-ids",
            "--max-new-tokens",
            str(generate_tokens),
            *(",".join(map(str, ids)) for ids in startup),
        ]
        torch.cuda.reset_peak_memory_stats()
        with contextlib.redirect_stdout(buf):
            generate.main(loader=load, after_requests=after)
        d["hub"] = {
            "pin": snapshot.PINS[mode],
            "loaded": load.calls,
            "namespace": snapshot.hub.ORG,
            "offline": os.environ.get("HF_HUB_OFFLINE") == "1",
            "preflight": d["cli"]["reuse_preflight"],
            "revision": rev,
            "counts": counts,
            "sources": snapshot.files(),
        }
        d.update(
            peak=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
        )
        d["verified"] = ev.fingerprint(d)
        r.save(pending, d)
        validate(ev.read(pending), a.inputs, i, True)
        pending.rename(path)
        print(arm, d["verified"])


def aggregate(rows):
    ev.check(len(rows) == len(ORDER), "Missing fresh worker")
    common = {}
    for i, d in enumerate(rows):
        mode, arm, _ = config(i)
        ev.check(d["arm"] == arm and d["index"] == i, "Wrong order")
        value = ev.fingerprint([d["prompt"], d["answer"]])
        ev.check(
            common.setdefault(mode, value) == value,
            "Changed prompt or complete answer within a precision",
        )
    out = {"proof": common, "cases": {}}
    for k, n in LENGTHS.items():
        table = {}
        for arm in dict.fromkeys(ORDER):
            pair = [d for d in rows if d["arm"] == arm]
            elapsed = [s["ns"] for d in pair for s in d["calls"] if s["key"] == k]
            t = median(elapsed)
            stats = table[arm] = {
                "median_ms": t / 1e6,
                "min_ms": min(elapsed) / 1e6,
                "max_ms": max(elapsed) / 1e6,
                "input_tps": n * 1e9 / t,
                "workers": [
                    median(s["ns"] for s in d["calls"] if s["key"] == k) / 1e6
                    for d in pair
                ],
            }
            if k in ANSWERS:
                p = pair[0]["answer"][k]
                events = [s for d in pair for s in d["complete"] if s["key"] == k]
                stats.update(
                    tokens=p["tokens"],
                    first_ms=median(s["first_ns"] for s in events) / 1e6,
                    total_ms=median(s["total_ns"] for s in events) / 1e6,
                )
        out["cases"][k] = {
            "length": n,
            "arms": table,
            "bf16_from_default": table["default"]["median_ms"]
            / table["staged"]["median_ms"],
            "bf16_from_fused": table["fused"]["median_ms"]
            / table["staged"]["median_ms"],
        }
    out["suite"] = {}
    for arm in dict.fromkeys(ORDER):
        subset = [d for d in rows if d["arm"] == arm]
        out["suite"][arm] = {
            m + "_s": sum(s[m + "_ns"] for d in subset for s in d["complete"]) / 2e9
            for m in ("first", "total")
        }
    out["equality"] = {
        k: {
            t: rows[0]["answer"][k][t] == rows[1]["answer"][k][t]
            for t in ("eos", "output", "cache", "logits", "tokens")
        }
        for k in ANSWERS
    }
    return out


def report(a):
    rows = []
    common = None
    for i in range(len(ORDER)):
        d = ev.read(a.folder / filename(i))
        x = audit(d, a.inputs, i, a.git)
        if common is None:
            common = x
        ev.check(common == x, "Different packages across workers")
        rows.append(d)
    results = aggregate(rows)
    out = a.folder / "summary.json"
    if a.write:
        out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    ev.check(results == ev.read(out), "Changed aggregate")
    print(len(rows), "workers", len(ANSWERS), "native comparisons", results["suite"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", type=int, choices=range(len(ORDER)))
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--inputs", type=Path, default=OUT.parent)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--cached", type=Path)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.measure is None:
        report(args)
    else:
        measure(args)
