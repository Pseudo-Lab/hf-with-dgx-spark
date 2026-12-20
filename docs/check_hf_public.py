"""Match the GPUwerk C=1 panel to Spark with exact per-model targets.

Run each --reference or --measure invocation in a fresh process. The
--reference records use plain Transformers or the W3 scalar decoder.
Generate the public summary from checked digests only with Python -BES.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_hf_wide as wide
import draft_public_check as check
import evidence as ev
import public_panel as panel
import public_suite as suite
import retrieval_check
import search_check

OUT = wide.OUT.parent / "hf-public"
DRIVER = Path(__file__).resolve()
FILES = {
    "benchmark_model.py",
    "quality.py",
    "trace_check.py",
    "evidence.py",
    "public_original.py",
    "draft_public_run.py",
    "draft_public_check.py",
    "dash_run.py",
    "public_suite.py",
    "public_panel.py",
    "public_local.py",
    "matchup.py",
    "community_summary.py",
    "search_check.py",
}
SOURCES = wide.SOURCES | FILES
MODES = ("bf16", "w3-shared")
WORKERS = (("bf16", 0), ("w3-shared", 1), ("w3-shared", 0), ("bf16", 1))


def stock(inputs):
    base = ev.read(inputs / "public-reference.json")
    panel.fingerprint(base)
    ev.check(base["verified"] == check.STOCK, "Unexpected public control")
    panel.matchup.community.public(base["public"])
    panel.prompts(base["public"]["samples"])
    return base


def reference_file(folder, mode):
    return folder / f"{mode}-reference.json"


def reference(d, mode, inputs, git):
    ev.check(
        mode in MODES and d["mode"] == mode and d["limit"] == check.N,
        "Wrong public reference",
    )
    control = stock(inputs)
    retrieval_check.provenance(d, control, SOURCES, git, builds=search_check.BUILDS)
    commit = d["build"][wide.snapshot.ORDER[0]]["kernel"]["commit"]
    ev.sha(d["public_driver_sha256"])
    ev.check(
        all(s["kernel"]["commit"] == commit for s in d["build"].values())
        and (
            not git
            or d["public_driver_sha256"]
            == wide.snapshot.summarize.historical(commit, DRIVER)
        ),
        "Mixed public builds",
    )
    ev.check(
        d["control"] == control["verified"]
        and d["source"] == wide.spark.gold(inputs, mode).get("source")
        and d["method"] == ("transformers" if mode == "bf16" else "scalar")
        and type(d["peak"]) is int
        and 0 < d["peak"] < 93 << 30,
        "Different target",
    )
    proof = d["proof"]
    ev.check(len(proof) == 24, "Incomplete public scores")
    return check.validate_proof(proof, control["public"], mode == "bf16")


def reference_record(env, mode, control, source, build, script):
    """Keep the GPU driver version available for environment matching."""
    ev.sha(script)
    return {
        **env,
        "mode": mode,
        "limit": check.N,
        "method": "transformers" if mode == "bf16" else "scalar",
        "control": control,
        "source": source,
        "build": build,
        "public_driver_sha256": script,
        "proof": [],
    }


def reference_run(a):
    mode = a.reference
    ev.check(
        a.bench and a.root and (a.cached is None) == (mode == "bf16"),
        "Choose checkpoint, public prompts and corresponding cache",
    )
    a.folder.mkdir(parents=True, exist_ok=True)
    dst = reference_file(a.folder, mode)
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Use a fresh reference path")
    from contextlib import ExitStack

    import dash_run as dash
    import draft_public_run as work
    import record as r
    import study
    import torch
    from transformers import AutoTokenizer

    r.setup()
    controls = stock(a.inputs)
    native = mode == "bf16"
    d = reference_record(
        r.named_environment({k: retrieval_check.source(k) for k in sorted(SOURCES)}),
        mode,
        controls["verified"],
        study.file_hash(a.cached) if a.cached else None,
        {p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        study.file_hash(DRIVER),
    )
    ev.check(
        d["source"] == wide.spark.gold(a.inputs, mode).get("source"), "Wrong W3 weights"
    )
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), ExitStack() as stack:
        tok = AutoTokenizer.from_pretrained(
            a.root / "tokenizer-compat", local_files_only=True
        )
        jobs = work.render(tok, a.bench, controls["public"])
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
        for (tag, x), ref in zip(jobs, controls["public"]["samples"], strict=True):
            proof = dash.proof(model, runner, x, check.N, native)
            proof.update(tag=tag, input=ref["ids_sha256"])
            if native:
                ev.check(
                    proof["output"] == ref["output_sha256"], "Changed original IDs"
                )
            d["proof"].append(proof)
            print(d["method"], tag, proof["tokens"], flush=True)
        d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(reference(ev.read(pending), mode, a.inputs, True))
    pending.rename(dst)


def record(runner, tok, d, a, expected):
    import basalt_speed_run as base
    import cycle_width_run as cycle
    import draft_public_run as work
    import study

    jobs = work.render(tok, a.bench, stock(a.inputs)["public"])
    proof = expected["proof"]
    p = d["public"] = {
        "control": expected["verified"],
        "proof": ev.fingerprint(proof),
        "public_driver_sha256": study.file_hash(DRIVER),
        "sources": {
            k: study.file_hash(retrieval_check.source(k)) for k in sorted(FILES)
        },
        "verified": [],
        "paths": [],
        "trials": [],
    }
    for (tag, x), gold in zip(jobs, proof, strict=True):
        actual = base.verify_generation(runner, x.input_ids, check.N)
        actual.update(tag=tag, input=suite.ids_sha(x.input_ids[0].tolist()))
        study.equal(actual, gold, "All IDs, raw logits and cache " + tag)
        p["verified"].append(ev.fingerprint(actual))
        p["paths"].append(wide.route(cycle.trace(runner)))
        print("proof", tag, actual["tokens"], file=sys.stderr, flush=True)
    # Both passes retain identical tokenization and timing boundaries.
    # Token hashing, cache checks and proposal accounting occur after
    # the timer. Preserve the observed order and pair by tag in the audit.
    for order in ("forward", "reverse"):
        items = []
        for i in range(24) if order == "forward" else reversed(range(24)):
            tag, x = jobs[i]
            row = base.time_generation(runner, x.input_ids, proof[i], check.N)
            path = wide.route(cycle.trace(runner))
            study.equal(path, p["paths"][i], "Dispatch changed after proof " + tag)
            row.update(tag=tag, tokens=proof[i]["tokens"], route=ev.fingerprint(path))
            items.append(row)
            print(
                order, tag, round(row["total_ns"] / 1e9, 4), file=sys.stderr, flush=True
            )
        p["trials"].append({"order": order, "samples": items})
    runs(p, expected, stock(a.inputs)["public"], d["arm"])


def runs(p, expected, base, arm):
    proof = expected["proof"]
    ev.check(
        p["control"] == expected["verified"]
        and p["proof"] == ev.fingerprint(proof)
        and p["verified"] == [ev.fingerprint(v) for v in proof]
        and len(proof) == len(p["paths"]) == 24
        and [t["order"] for t in p["trials"]] == ["forward", "reverse"],
        "Bad original, score or trial order",
    )
    for path, v in zip(p["paths"], proof, strict=True):
        wide.check_path(path, v["tokens"], arm)
    results = []
    for t in p["trials"]:
        records = []
        items = t["samples"]
        if t["order"] == "reverse":
            items = items[::-1]
        for x, gold, ref, path in zip(
            items, proof, base["samples"], p["paths"], strict=True
        ):
            ev.check(x["route"] == ev.fingerprint(path), "Mismatched proposal trace")
            records.append(check.sample(x, gold, ref))
        results.append(
            {"source": suite.SOURCE, "sha256": suite.BENCH_SHA, "samples": records}
        )
    return results


def verify_worker(d, mode, i, expected, inputs, git):
    wide.audit(d, inputs, mode, i, git)
    revision = d["hub"]["revision"]
    p = d["public"]
    ev.sha(p["public_driver_sha256"])
    ev.check(
        set(p["sources"]) == FILES
        and d["build"] == expected["build"]
        and p["public_driver_sha256"] == expected["public_driver_sha256"]
        and all(expected["sources"][k] == v for k, v in p["sources"].items())
        and (
            not git
            or p["public_driver_sha256"]
            == wide.snapshot.summarize.historical(revision, DRIVER)
        ),
        "Public verifier or source drift",
    )
    return runs(p, expected, stock(inputs)["public"], d["arm"])


def external():
    # Reuse measurements on this same GB10 and require the same prompt IDs.
    # The existing peer checks cover model and server provenance separately.
    control = stock(OUT.parent)["public"]
    modes = ev.read(OUT.parent / "matchup.json")["modes"]
    rows = {}
    for key, meta in modes.items():
        if meta["kind"] != "external":
            continue
        path = meta["file"]
        ev.check(
            path
            in {
                f"{p}/{k}.json"
                for k in panel.matchup.LABELS
                for p in ("community", "velo")
            },
            "Unexpected external file",
        )
        samples, s = panel.scores(
            control,
            [ev.read(OUT.parent / path)["public"]],
            vllm=path.startswith("community/vllm"),
            pieces=path.startswith("velo/"),
        )
        ev.check(
            s["matching_ids"] == meta["same_ids"]
            and s["decode_median"] == meta["decode"]
            and abs(s["end_to_end"] - meta["wall"]) < 1e-6,
            "Incomplete matched peer",
        )
        rows[key] = (samples, s, path)
    ev.check(
        len(rows) == 15 and "Hibana fast W3" in rows, "Missing community measurements"
    )
    d = ev.read(OUT.parent / "public-isolated.json")
    panel.fingerprint(d)
    pooled, s = panel.scores(control, [d["public"]])
    ev.check(s["matching_ids"] == 24, "Unpaired isolated native control")
    rows[panel.ISOLATED] = (pooled, s, "public-isolated.json")
    return rows


def paired(control, variant):
    def decode(x):
        return search_check.aggregate(x)["decode_tok_s"]

    return {
        name: panel.contrasts(variant, control, metric=metric)
        | {"other_eight": list(panel.other_eight(control, variant, metric))}
        for name, metric in (("total", panel.rate), ("decode", decode))
    }


def summary(a):
    original = stock(a.inputs)["public"]
    peers = external()
    out = {
        "peers": {k: dict(s, record=path) for k, (_, s, path) in peers.items()},
        "workers": {},
    }
    for mode in MODES:
        expected = ev.read(reference_file(a.folder, mode))
        info = reference(expected, mode, a.inputs, a.git)
        by_arm = {}
        rows = {}
        for i in (0, 1):
            d = ev.read(a.folder / wide.filename(mode, i))
            clocks = verify_worker(d, mode, i, expected, a.inputs, a.git)
            arm = d["arm"]
            pool, rates = panel.scores(original, clocks)
            rows[arm] = pool
            ev.check(mode != "bf16" or rates["matching_ids"] == 48, "Changed exact IDs")
            by_arm[arm] = {
                "summary": rates,
                "passes": [search_check.aggregate(x["samples"]) for x in clocks],
                "pairs": {
                    key: paired(other, pool) for key, (other, _, _) in peers.items()
                },
                "wide_blocks": sum(t["cycles1024"] for t in d["public"]["paths"]),
                "max_width": max(t["largest"] for t in d["public"]["paths"]),
            }
        out["workers"][mode] = {
            "exact": info,
            "arms": by_arm,
            "wide_over_base": paired(rows["base"], rows["wide"]),
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--reference", choices=MODES)
    action.add_argument("--measure", choices=MODES)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--index", type=int, choices=(0, 1))
    for name in ("bench", "root", "fixtures", "cached"):
        p.add_argument("--" + name, type=Path)
    a = p.parse_args()
    if a.reference:
        return reference_run(a)
    if a.measure:
        ev.check(
            a.bench and (a.measure, a.index) in WORKERS,
            "Missing public prompts or index",
        )
        expected = ev.read(reference_file(a.folder, a.measure))
        reference(expected, a.measure, a.inputs, True)
        a.short = None

        def extend(runner, tok, d):
            record(runner, tok, d, a, expected)

        def validate(d):
            verify_worker(d, a.measure, a.index, expected, a.inputs, True)

        return wide.measure(a, extend=extend, validate=validate)
    out = summary(a)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == out, "Changed public summary")
    for mode, group in out["workers"].items():
        print(mode, group["exact"])
        for k, arm in group["arms"].items():
            print(k, arm["summary"])


if __name__ == "__main__":
    main()
