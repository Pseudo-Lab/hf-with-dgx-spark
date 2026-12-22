"""Measure how input/output length affects a GB10 speculative speedup.

Public VQ figures are reported aggregates with no matching prompt IDs. They
are used for a separate sensitivity calculation, never as control times.
Run each --reference and --measure in a fresh process. Report with Python -BES.
"""

import argparse
import contextlib
import itertools
import json
import sys
from pathlib import Path

DRIVER = Path(__file__).resolve()
sys.path.insert(0, str(DRIVER.parent))
import check_hf_wide as wide
import evidence as ev
import retrieval_check
import search_check

OUT = wide.OUT.parent / "hf-lengths"
MODES = ("bf16", "w3-shared")
SOURCES = wide.SOURCES | {
    "benchmark_model.py",
    "quality.py",
    "dash_run.py",
    "search_check.py",
    "trace_check.py",
    "evidence.py",
}
INPUTS = {
    48: "3306ca2b626e02a2522a5321887c398a98369a011499262b865516680fc95d4c",
    512: "c4c4ad64f665828a98b8c6753912ad0b61f3f71fae00e00b690504e73a0da5e2",
    2048: "bddd4b1e0607b019cb81c877ede5bd40f41cfa4c9feb1f09d40c0800eccdba81",
}
# Alternate lengths. All six possible permutations balance each method's
# first, second, third positions and each possible within-triplet transition.
CASES = ((48, 32), (2048, 256), (512, 32), (48, 256), (2048, 32), (512, 256))
ARMS = ("serial", "mtp2", "auto")
ORDERS = tuple(itertools.permutations(ARMS))


def work():
    for run, order in enumerate(ORDERS):
        for k, n in CASES if run % 2 == 0 else CASES[::-1]:
            for arm in order:
                yield run, k, n, arm


def encode(tok, k):
    prompt = "Write a Python function to merge overlapping intervals. Explain correctness, complexity and boundary cases. Include an example and a unit test."
    prefix = []
    for j in range({48: 0, 512: 43, 2048: 183}[k]):
        left = 100 + (251 * j + 13) % 840
        right = left + 7 + (j * 19) % 49
        if j < 9 or 43 <= j < 47:
            left = 10 + (31 * j + 49) % 90
            right = 100 + (29 * j + 33) % 65
        prefix.append(f"({left}, {right})\n")
    return tok.apply_chat_template(
        [{"role": "user", "content": "".join(prefix) + prompt}],
        enable_thinking=False,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )


def prompts(tok):
    import accuracy

    out = {}
    for k, digest in INPUTS.items():
        x = encode(tok, k)
        ev.check(
            x.input_ids.shape == (1, k)
            and accuracy.digest(x.input_ids[0].tolist()) == digest
            and x.attention_mask.bool().all().item(),
            "Changed length fixture",
        )
        out[k] = x.to("cuda")
    return out


def cache(runner, length):
    import record as r

    ev.check(
        runner.length == length and int(runner.position.item()) == length,
        "Incomplete target cache",
    )
    return r.cache_stamp(r.from_runner(runner, length), length)


def proof(model, runner, x, n):
    import accuracy
    import record as r
    import torch

    k = x.input_ids.size(1)
    length = k + n - 1
    if runner is None:
        ids, raw, target, state = r.native(model, x, n, fixed=True, inspect=True)
        stamp = r.cache_stamp(r.cached(state), length)
    else:
        ids, parts = runner.generate(x.input_ids, n, fixed=True, output_logits=True)
        raw = torch.cat(parts).view(n, ev.V).float()
        target = None
        stamp = cache(runner, length)
    ev.check(
        raw.shape == (n, ev.V)
        and raw.dtype == torch.float32
        and torch.isfinite(raw).all().item(),
        "Non-finite or partial logits",
    )
    scores = raw.clone()
    scores[:, list(r.EOS)] = -torch.inf
    if target is not None:
        ev.check(
            torch.equal(scores.view(torch.int32), target.view(torch.int32)),
            "Unknown greedy postprocessing",
        )
    ev.check(len(ids) == n and scores.argmax(-1).tolist() == ids, "Wrong generated IDs")
    eos = next(
        (i for i, t in enumerate(raw.argmax(-1).tolist(), 1) if t in r.EOS), None
    )
    return {
        "prefix": k,
        "tokens": n,
        "input": INPUTS[k],
        "output": accuracy.digest(ids),
        "logits": accuracy.checksum(raw),
        "scores": accuracy.checksum(scores),
        "cache": stamp,
        "shape": list(raw.shape),
        "first_unmasked_eos": eos,
    }


def validate_proofs(entries):
    ev.check(len(entries) == len(CASES), "Missing lengths")
    cache_elements = 0
    for (k, n), rec in zip(CASES, entries, strict=True):
        ev.check(
            rec["prefix"] == k
            and rec["input"] == INPUTS[k]
            and rec["tokens"] == n
            and rec["shape"] == [n, ev.V],
            "Different input or output shape",
        )
        for key in ("output", "logits", "scores"):
            ev.sha(rec[key])
        eos = rec["first_unmasked_eos"]
        ev.check(
            eos is None or type(eos) is int and 1 <= eos <= n,
            "Invalid stopping boundary",
        )
        cache_elements += ev.cache_size(rec["cache"], k + n - 1)
    tokens = sum(n for _, n in CASES)
    return {
        "tokens": tokens,
        "logits": tokens * ev.V,
        "scores": tokens * ev.V,
        "cache": cache_elements,
    }


def source(d, git):
    rev = d["build"][ev.HERE.name]["kernel"]["commit"]
    ev.sha(d["length_driver_sha256"])
    ev.check(
        all(v["kernel"]["commit"] == rev for v in d["build"].values())
        and (
            not git
            or d["length_driver_sha256"]
            == wide.snapshot.summarize.historical(rev, DRIVER)
        ),
        "Mixed length drivers",
    )
    return rev


def reference_file(folder, mode):
    return folder / f"{mode}-reference.json"


def reference(d, mode, inputs, git):
    ref = wide.spark.gold(inputs, mode)
    retrieval_check.provenance(d, ref, SOURCES, git, builds=search_check.BUILDS)
    source(d, git)
    ev.check(
        mode in MODES
        and d["mode"] == mode
        and d["method"] == ("transformers" if mode == "bf16" else "scalar")
        and d["source"] == ref.get("source")
        and d["control"] == ref["verified"]
        and type(d["peak"]) is int
        and 0 < d["peak"] < (93 << 30),
        "Wrong target",
    )
    return validate_proofs(d["proof"])


def reference_run(a):
    mode = a.reference
    ev.check(
        a.root and (a.cached is None) == (mode == "bf16"),
        "Choose checkpoint and corresponding cache",
    )
    a.folder.mkdir(parents=True, exist_ok=True)
    dst = reference_file(a.folder, mode)
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Use a fresh reference path")
    from contextlib import ExitStack

    import dash_run as dash
    import record as r
    import study
    import torch
    from transformers import AutoTokenizer

    r.setup()
    controls = wide.spark.gold(a.inputs, mode)
    d = r.named_environment({k: retrieval_check.source(k) for k in sorted(SOURCES)})
    native = mode == "bf16"
    d.update(
        mode=mode,
        method="transformers" if native else "scalar",
        control=controls["verified"],
        source=study.file_hash(a.cached) if a.cached else None,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        length_driver_sha256=study.file_hash(DRIVER),
        proof=[],
    )
    ev.check(
        d["source"] == wide.spark.gold(a.inputs, mode).get("source"), "Wrong W3 weights"
    )
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), ExitStack() as stack:
        tok = AutoTokenizer.from_pretrained(
            a.root / "tokenizer-compat", local_files_only=True
        )
        jobs = prompts(tok)
        if native:
            model = r.b.load_model(a.root)
            runner = None
        else:
            api, _, att, rms = dash.modules()
            model = api.load_cache(a.root, a.cached)
            api.prepare_(model, rust_w3=True)
            cfg = wide.speed.policy()
            stack.enter_context(att.rust_window(False))
            stack.enter_context(api.fused_residual())
            runner = stack.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    accelerated=True,
                    capacity=cfg["capacity"],
                    retain_prefill=True,
                    draft=None,
                    window_limit=0,
                    **cfg["settings"],
                )
            )
            stack.enter_context(api.fused_residual(False))
            ev.check(runner.head is None, "Expected full vocabulary")
        for k, n in CASES:
            d["proof"].append(proof(model, runner, jobs[k], n))
            print(d["method"], k, n, flush=True)
        if a.recipe:
            import check_hf_recipe as recipe

            d["recipe"] = recipe.reference(a.recipe, model, runner, tok)
        d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(reference(ev.read(pending), mode, a.inputs, True))
    pending.rename(dst)


@contextlib.contextmanager
def choose(runner, arm):
    p = runner.predictor
    ev.check(
        arm in ARMS and p is not None and p.depth == 7 and runner.head is None,
        "Wrong default policy",
    )
    if arm == "auto":
        yield
    elif arm == "serial":
        runner.predictor = None
        try:
            yield
        finally:
            runner.predictor = p
    else:
        # A local K<=2 policy. No suffix guesses. Use a second candidate if
        # the first passes 0.65. Both must pass the joint threshold to be
        # verified together. The other project's exact rule isn't assumed.
        original = p.propose
        saved = {
            key: vars(p)[key] for key in ("thresholds", "propose") if key in vars(p)
        }

        def two(take, room, continuation=()):
            return original(take, min(room, 3), ())

        try:
            p.thresholds = (0.65, 0.65)
            p.propose = two
            yield
        finally:
            for key in ("thresholds", "propose"):
                if key in saved:
                    setattr(p, key, saved[key])
                else:
                    delattr(p, key)


def trace(runner, arm):
    if arm == "serial":
        ev.check(
            runner.drafted is None and not runner.checked and not runner.accepted,
            "Unexpected drafts",
        )
        return None
    import cycle_width_run as cycle

    return cycle.trace(runner)


def schedule(history, n, arm):
    if arm == "serial":
        ev.check(history is None, "Serial with verifier steps")
        return None
    ev.check(arm in ARMS and history["history"], "Missing draft data")
    route = wide.check_path(wide.route(history), n, "wide")
    for proposals, checked, accepted, copies in history["history"]:
        limit = 2 if arm == "mtp2" else 7
        ev.check(
            all(type(v) is int for v in (proposals, checked, accepted, copies))
            and 1 <= checked <= proposals
            and (proposals == checked == copies + 1 if copies else proposals <= limit)
            and 0 <= accepted <= checked
            and 0 <= copies < checked,
            "Invalid verification round",
        )
        if arm == "mtp2":
            ev.check(
                not copies and checked <= 2 and not history["cycles"],
                "Suffix in MTP2 arm",
            )
    return route | {
        "mtp_calls": sum(t[0] - t[3] for t in history["history"]),
        "copied": sum(t[3] for t in history["history"]),
    }


def measure(runner, k, n, x, arm, run, proof_rec, history):
    import accuracy
    import record as r
    import study

    timer = r.b.TokenTimer()
    start = r.clock()
    ids, _ = runner.generate(x.input_ids, n, fixed=True, streamer=timer)
    end = r.clock()
    ev.check(len(ids) == n and len(timer.times) == n + 1, "Missing streamed tokens")
    output = accuracy.digest(ids)
    state = cache(runner, k + n - 1)
    actual = trace(runner, arm)
    study.equal(output, proof_rec["output"], "Changed timed IDs")
    study.equal(state, proof_rec["cache"], "Changed timed state")
    study.equal(actual, history, "Different verification schedule")
    return {
        "run": run,
        "prefix": k,
        "tokens": n,
        "arm": arm,
        "output": output,
        "cache": ev.fingerprint(state),
        "schedule": ev.fingerprint(actual),
        "first_ns": timer.times[1] - start,
        "last_ns": timer.times[-1] - start,
        "total_ns": end - start,
    }


def record(runner, tok, d, expected):
    import study
    import torch

    d["length_driver_sha256"] = study.file_hash(DRIVER)
    data = d["lengths"] = {"control": expected["verified"], "proofs": [], "runs": []}
    records = {}
    with torch.inference_mode():
        prompts_by_size = prompts(tok)
        for (k, n), target in zip(CASES, expected["proof"], strict=True):
            for arm in ARMS:
                with choose(runner, arm):
                    result = proof(None, runner, prompts_by_size[k], n)
                    study.equal(result, target, "Changed logits, scores, IDs or cache")
                    history = trace(runner, arm)
                    schedule(history, n, arm)
                    data["proofs"].append(
                        {"arm": arm, "result": result, "schedule": history}
                    )
                    records[k, n, arm] = (result, history)
                    print("exact", d["mode"], k, n, arm, file=sys.stderr, flush=True)
        for run, k, n, arm in work():
            with choose(runner, arm):
                row = measure(
                    runner, k, n, prompts_by_size[k], arm, run, *records[k, n, arm]
                )
                data["runs"].append(row)
                print(
                    "length",
                    d["mode"],
                    run,
                    k,
                    n,
                    arm,
                    round(row["total_ns"] / 1e9, 4),
                    file=sys.stderr,
                    flush=True,
                )


# wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF
# docs/QWEN4_TECHNICAL.md at a0f2c6bfa95ad34dd189d9ea2a4d8f099999341e, lines 36–48.
# Load times and prefill rates are MTP first. Decode rates are serial first.
YOUNG = [
    [48, 4.822, 4.697, 244, 298.6, 64.56, 84.34],
    [512, 4.804, 4.724, 1279.4, 1691.5, 68.67, 89.24],
    [2048, 4.722, 4.721, 1713.5, 2490.3, 62.73, 103],
    [48, 4.688, 4.717, 241.6, 300.3, 65.99, 76.96],
    [2048, 4.773, 4.638, 1733.6, 2554.4, 67.57, 109.37],
]


def projections():
    out = []
    for i, (k, lm, ls, fm, fs, s, m) in enumerate(YOUNG):
        overhead = k / fm - k / fs
        saved = 1 / s - 1 / m

        def speed(n, cold=False, row=YOUNG[i]):
            k, lm, ls, fm, fs, s, m = row
            return (k / fs + n / s + (ls if cold else 0)) / (
                k / fm + n / m + (lm if cold else 0)
            )

        out.append(
            {
                "stack": "Full" if i < 3 else "Bare",
                "prefix": k,
                "serial": s,
                "mtp": m,
                "decode": m / s,
                "prefill_extra_ms": 1000 * overhead,
                "break_even": overhead / saved,
                "warm32": speed(32),
                "warm255": speed(255),
                "warm256": speed(256),
                "cold256": speed(256, True),
            }
        )
    return out


def compare(a, b):
    ev.check(len(a) == len(b) == len(ORDERS), "Missing paired run")
    metrics = {}
    for name in ("total", "decode", "first"):
        x = [r[name] for r in a]
        y = [r[name] for r in b]
        pairs = [s / t for s, t in zip(x, y, strict=True)]
        metrics[name] = {
            "ratio": sum(x) / sum(y),
            "pairs": pairs,
            "wins": sum(p > 1 for p in pairs),
        }
    return metrics


def recap(data, ref):
    ev.check(data["control"] == ref["verified"], "Mixed reference")
    cases = {}
    for row, ((k, n), arm) in zip(
        data["proofs"], itertools.product(CASES, ARMS), strict=True
    ):
        result = ref["proof"][CASES.index((k, n))]
        ev.check(
            row["result"] == result and row["arm"] == arm, "Different target or route"
        )
        cases[k, n, arm] = {
            "result": result,
            "trace": schedule(row["schedule"], n, arm),
            "schedule": ev.fingerprint(row["schedule"]),
            "samples": [],
        }
    for row, (run, k, n, arm) in zip(data["runs"], work(), strict=True):
        record = cases[k, n, arm]
        expected = record["result"]
        ev.check(
            (row["run"], row["prefix"], row["tokens"], row["arm"]) == (run, k, n, arm)
            and row["cache"] == ev.fingerprint(expected["cache"])
            and row["output"] == expected["output"]
            and row["schedule"] == record["schedule"],
            "Unpaired timing",
        )
        first, last, total = (row[t + "_ns"] for t in ("first", "last", "total"))
        ev.check(
            all(type(v) is int for v in (first, last, total))
            and 0 < first < last <= total,
            "Bad latency",
        )
        record["samples"].append(
            {"first": first, "total": total, "decode": last - first}
        )
    report = []
    for k, n in CASES:
        rows = {}
        policies = {}
        for arm in ARMS:
            entry = cases[k, n, arm]
            t = rows[arm] = entry["samples"]
            count = len(t)
            ev.check(count == len(ORDERS), "Unbalanced runs")
            first = sum(r["first"] for r in t) / count
            duration = sum(r["total"] for r in t) / count
            decode = sum(r["decode"] for r in t) / count
            policies[arm] = {
                "first_ms": first / 1e6,
                "total_ms": duration / 1e6,
                "all": n * 1e9 / duration,
                "decode": (n - 1) * 1e9 / decode,
                "trace": entry["trace"],
            }
        report.append(
            {
                "prefix": k,
                "tokens": n,
                "first_unmasked_eos": cases[k, n, "serial"]["result"][
                    "first_unmasked_eos"
                ],
                "rates": policies,
                "mtp_over_serial": compare(rows["serial"], rows["mtp2"]),
                "auto_over_serial": compare(rows["serial"], rows["auto"]),
                "auto_over_mtp": compare(rows["mtp2"], rows["auto"]),
            }
        )
    return report


def validate(d, mode, ref, inputs, git):
    wide.audit(d, inputs, mode, 1, git)
    rev = source(d, git)
    ev.check(
        d["arm"] == "wide"
        and ref["length_driver_sha256"] == d["length_driver_sha256"]
        and ref["build"] == d["build"]
        and rev == d["hub"]["revision"],
        "Mixed workers",
    )
    return recap(d["lengths"], ref)


def summary(a):
    out = {"projection": projections(), "workers": {}}
    rev = None
    for mode in MODES:
        ref = ev.read(reference_file(a.folder, mode))
        info = reference(ref, mode, a.inputs, a.git)
        d = ev.read(a.folder / wide.filename(mode, 1))
        report = validate(d, mode, ref, a.inputs, a.git)
        sha = d["hub"]["revision"]
        ev.check(rev is None or sha == rev, "Different kernels")
        rev = sha
        out["workers"][mode] = {
            "control": ref["verified"],
            "verified": d["verified"],
            "peak": d["peak"],
            "reserved": d["reserved"],
            "exact": info,
            "runs": len(d["lengths"]["runs"]),
            "cases": report,
        }
    return {"revision": rev, **out}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--reference", choices=MODES)
    action.add_argument("--measure", choices=MODES)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument(
        "--recipe", type=Path, help="Pinned checkout for two raw HTTP prompts"
    )
    p.add_argument(
        "--repeat-recipe",
        action="store_true",
        help="Second launch for raw requests only",
    )
    for name in ("root", "fixtures", "cached"):
        p.add_argument("--" + name, type=Path)
    a = p.parse_args()
    if a.repeat_recipe and not (a.recipe and a.measure):
        p.error("--repeat-recipe requires --recipe and --measure")
    if a.reference:
        return reference_run(a)
    if a.measure:
        expected = ev.read(reference_file(a.folder, a.measure))
        reference(expected, a.measure, a.inputs, True)
        a.short = None
        a.index = 2 if a.repeat_recipe else 1
        if a.recipe:
            import check_hf_recipe as recipe

            recipe.control(expected, source(expected, True), True)

            def raw_requests(r, t, d):
                if not a.repeat_recipe:
                    record(r, t, d, expected)
                else:
                    import study

                    d["length_driver_sha256"] = study.file_hash(DRIVER)
                recipe.record(a.recipe, r, t, d, expected)

            def check_requests(d):
                if not a.repeat_recipe:
                    validate(d, a.measure, expected, a.inputs, True)
                recipe.audit(d, a.measure, a.index, expected, a.inputs, True)

            return wide.measure(a, extend=raw_requests, validate=check_requests)
        return wide.measure(
            a,
            extend=lambda r, t, d: record(r, t, d, expected),
            validate=lambda d: validate(d, a.measure, expected, a.inputs, True),
        )
    out = summary(a)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == out, "Changed length report")
    for mode, worker in out["workers"].items():
        print(mode, worker["exact"])
        for row in worker["cases"]:
            print(
                row["prefix"],
                row["tokens"],
                *(round(row["rates"][a]["all"], 2) for a in ARMS),
            )


if __name__ == "__main__":
    main()
