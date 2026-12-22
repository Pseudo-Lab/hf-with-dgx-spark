"""Replay the twelve Qwen4 product requests with three target selection paths."""

import argparse
import io
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def study(a):
    sys.path.insert(0, str(a.engine / "experiments/qwen4-products"))

    import edit_plan as edit
    import pick_plan as plan
    import run as bench
    import tasks
    from run_edits import history

    bench.r.setup()
    check = plan.check
    check(
        a.engine.is_absolute()
        and a.engine == bench.ROOT == edit.ROOT
        and git(a.engine, "rev-parse", "HEAD") == plan.ENGINE
        and not git(a.engine, "status", "--porcelain")
        and not git(plan.ROOT, "status", "--porcelain"),
        "Use the clean pinned engine and experiment",
    )
    dest = a.folder / (a.profile + ".json")
    check(
        not dest.exists()
        and a.root.name == tasks.REV
        and a.root.is_dir()
        and bool(a.cached) == (a.profile != "bf16"),
        "Output exists or wrong weights",
    )
    a.folder.mkdir(parents=True, exist_ok=True)
    examples, weights = edit.fixtures(a.profile, a.source, a.updates)
    old = edit.read(a.edits / dest.name)
    traces = plan.evidence(old, a.profile, examples, weights)
    check(
        (bench.study.file_hash(a.cached) if a.cached else None) == weights,
        "Target changed",
    )
    tok = bench.AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    warm = tasks.encode(tok, tasks.WARM)
    env = bench.r.environment(())
    check(
        warm == old["warm_input"]
        and old["warm_tokens"] == 32
        and old["limit"] == tasks.LIMIT
        and all(old[k] == v for k, v in env.items() if k != "sources"),
        "Environment changed",
    )
    build = {
        p.name: bench.study.experiment.check_build(p) for p in bench.search_check.BUILDS
    }
    check(
        set(build) == set(old["build"])
        and all(
            v["kernel"] == {"commit": plan.ENGINE, "dirty": False}
            and v["kernel-builder"] == old["build"][k]["kernel-builder"]
            for k, v in build.items()
        ),
        "Wrong build",
    )
    flags = [*edit.FLAGS[a.profile], "--rust-choice"]
    report = {
        **env,
        "arm": a.profile,
        "engine": plan.ENGINE,
        "flags": flags,
        "commit": git(plan.ROOT, "rev-parse", "HEAD"),
        "build": build,
        "sources": {k: tasks.digest((plan.HERE / k).read_bytes()) for k in plan.STUDY},
        "limit": tasks.LIMIT,
        "cache_sha256": weights,
        "inputs": old["inputs"],
        "warm_input": warm,
        "warm_tokens": 32,
        "timed": [],
        "proofs": [],
        "finished": False,
    }

    def measure(runner, _tokenizer, inputs):
        bank = runner._rust_choice
        check(
            bank is not None
            and len(inputs) == 1
            and inputs[0].flatten().tolist() == warm
            and runner.head is None
            and runner._code_lookup
            and runner._prompt_lookup
            and sorted(runner.blocks) == old["widths"],
            "Wrong preparation",
        )
        report["prepare_ns"] = time.perf_counter_ns() - start
        report["matrices"] = sorted(len(t.source) for t in bank.entries.values())
        report["scratch_with_ids"] = bank.nbytes
        bench.save(dest, report)
        modes = {"float32": None, "bfloat16": plan.Direct(bank), "rust": bank}
        edit.set_rule(runner, a.profile, "code")

        def trial(i, name, proof):
            check(not runner.busy and not runner.closed, "Runner is not idle")
            runner._rust_choice = selected = modes[name]
            before = selected.hits if selected else 0
            x = examples[i]
            item = {"index": i, "mode": name}
            ids = bench.tensor(x["prompt"])
            raw_start = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
            begin = time.perf_counter_ns()
            if proof:
                values = bench.check.verify_generation(runner, ids, tasks.LIMIT)
                span = time.perf_counter_ns() - begin
                check(values == x["gold"], "Full vocabulary, output or cache changed")
                item.update(proof=values, audit_ns=span)
            else:
                result, timing, state = bench.stream(runner, ids, tasks.LIMIT)
                span = time.perf_counter_ns() - begin
                raw = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) - raw_start
                check(
                    result == x["ids"] and state == x["gold"]["cache"],
                    "Timed output changed",
                )
                item.update(
                    **timing,
                    outer_ns=span,
                    raw_ns=raw,
                    output=bench.accuracy.digest(result),
                    cache=edit.digest(state),
                )
                plan.check_window(item)
            details = history(runner)
            calls = selected.hits - before if selected else 0
            plan.check_count(name, details, calls)
            stamp = edit.digest(details)
            check(stamp == traces[i], "Proposal or acceptance changed")
            item.update(trace=stamp, calls=calls)
            return item

        try:
            for proof, key in [(False, "timed"), (True, "proofs")]:
                order = plan.order(proof)
                for j, (i, name) in enumerate(order, 1):
                    print(
                        "begin",
                        a.profile,
                        key,
                        j,
                        len(order),
                        i,
                        name,
                        file=sys.stderr,
                        flush=True,
                    )
                    entry = trial(i, name, proof)
                    report[key].append(entry)
                    if proof or j % 3 == 0:
                        bench.save(dest, report)
                    print(
                        "ok",
                        a.profile,
                        key,
                        j,
                        len(order),
                        i,
                        name,
                        entry["calls"],
                        entry.get("total_ns", entry.get("audit_ns")),
                        file=sys.stderr,
                        flush=True,
                    )
        finally:
            runner._rust_choice = bank
        report["peak"] = bench.torch.cuda.max_memory_allocated()
        report["finished"] = True
        bench.save(dest, report)

    argv = [
        "generate.py",
        str(a.root),
        *flags,
        *(["--cached", str(a.cached)] if a.cached else []),
        "--prompt-ids",
        "--max-new-tokens",
        "32",
        ",".join(map(str, warm)),
    ]
    bench.torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
        bench.generate.main(after_requests=measure)
    check(report["finished"], "Missing result")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=("w3", "bf16", "channel4"))
    for name in ("root", "cached", "source", "updates", "edits", "folder", "engine"):
        p.add_argument("--" + name, type=Path, required=name != "cached")
    study(p.parse_args())
