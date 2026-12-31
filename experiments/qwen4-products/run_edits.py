"""Run actual greedy generation for three proposal policies. No token forcing."""

import argparse
import io
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import edit_plan as plan
import run as bench
import tasks

check = plan.check
r = bench.r
ROOT = plan.ROOT


def history(runner):
    starts = dict(runner.prompt_spans)
    check(
        len(starts) == len(runner.prompt_spans)
        and all(0 <= i < len(runner.checked) for i in starts),
        "Untracked prompt offer",
    )
    return [
        [proposed, checked, taken, copied, starts.get(i)]
        for i, (proposed, checked, taken, copied) in enumerate(
            zip(
                runner.drafted,
                runner.checked,
                runner.accepted,
                runner.copied,
                strict=True,
            )
        )
    ]


def study(a):
    r.setup()
    check(a.root.name == tasks.REV and a.root.is_dir(), "Wrong model")
    check(
        a.profile in plan.PROFILES and bool(a.cached) == (a.profile != "bf16"),
        "Wrong weight source",
    )
    check(
        not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT),
        "Clean tree required",
    )
    dest = a.folder / (a.profile + ".json")
    check(not dest.exists(), "New result file required")
    a.folder.mkdir(parents=True, exist_ok=True)
    examples, weights = plan.fixtures(a.profile, a.source, a.updates)
    check(
        (bench.study.file_hash(a.cached) if a.cached else None) == weights,
        "Different packed target",
    )
    tok = bench.AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    warm = tasks.encode(tok, tasks.WARM)
    for x in examples:
        check(
            0 < len(x["prompt"]) <= 32768 - tasks.LIMIT
            and 0 < len(x["ids"]) <= tasks.LIMIT,
            "Overlong request",
        )
    low = ROOT / "kernels/gb10-qwen4-lowbit"
    files = [
        plan.HERE / name
        for name in ("edit_plan.py", "run_edits.py", "tasks.py", "run.py")
    ]
    files += [
        low / name
        for name in (
            "record.py",
            "generate.py",
            "spark_profile.py",
            "basalt_speed_run.py",
            "accuracy.py",
        )
    ]
    files += [
        low / "torch-ext/gb10_qwen4_lowbit" / name
        for name in (
            "prompt_lookup.py",
            "draft.py",
            "stream.py",
            "target.py",
            "wide_suffix.py",
        )
    ]
    files.append(ROOT / "kernels/gb10-rmsnorm-gated/benchmark_model.py")
    report = r.named_environment({str(path.relative_to(ROOT)): path for path in files})
    check(report["revision"] == tasks.REV, "Checkpoint mismatch")
    report.update(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        build={
            p.name: bench.study.experiment.check_build(p)
            for p in bench.search_check.BUILDS
        },
        arm=a.profile,
        flags=plan.FLAGS[a.profile],
        limit=tasks.LIMIT,
        warm_input=warm,
        warm_tokens=32,
        cache_sha256=weights,
        inputs=[plan.dimensions(x) for x in examples],
        timed=[],
        proofs=[],
        finished=False,
    )
    bench.torch.cuda.reset_peak_memory_stats()
    ready = perf_counter_ns()

    def measure(runner, _tok, inputs):
        check(
            len(inputs) == 1
            and inputs[0].flatten().tolist() == warm
            and runner.head is None
            and runner._code_lookup
            and runner._prompt_lookup
            and max(runner.blocks) == plan.LIMITS[a.profile],
            "Wrong warmup, target or prepared policy",
        )
        report["prepare_ns"] = perf_counter_ns() - ready
        report["widths"] = sorted(runner.blocks)
        bench.save(dest, report)
        traces = {}

        def attempt(i, rule, proof):
            x = examples[i]
            plan.set_rule(runner, a.profile, rule)
            labels = {"index": i, "rule": rule}
            # The runner receives only the original prompt, never the expected IDs.
            inputs = bench.tensor(x["prompt"])
            outer = perf_counter_ns()
            if proof:
                raw = bench.check.verify_generation(runner, inputs, tasks.LIMIT)
                elapsed = perf_counter_ns() - outer
                check(raw == x["gold"], "Different output, raw FP32 logits or state")
                out = {**labels, "proof": raw, "audit_ns": elapsed}
            else:
                ids, timing, state = bench.stream(runner, inputs, tasks.LIMIT)
                outer = perf_counter_ns() - outer
                check(
                    ids == x["ids"] and state == x["gold"]["cache"],
                    "Different timed output or state",
                )
                check(
                    0
                    < timing["first_ns"]
                    <= timing["last_ns"]
                    <= timing["total_ns"]
                    <= outer,
                    "Clock order",
                )
                out = {
                    **labels,
                    **timing,
                    "outer_ns": outer,
                    "output": bench.accuracy.digest(ids),
                    "cache": plan.digest(state),
                }
            details = history(runner)
            stamp = plan.digest(details)
            check(
                stamp == traces.setdefault((i, rule), stamp), "Proposal history changed"
            )
            if proof:
                out["history"] = details
            else:
                out["trace"] = stamp
            return out

        for proof, order, key in (
            (False, plan.order(), "timed"),
            (True, plan.proof_order(), "proofs"),
        ):
            for j, (i, rule) in enumerate(order, 1):
                print(
                    "begin",
                    a.profile,
                    key,
                    j,
                    len(order),
                    i,
                    rule,
                    flush=True,
                    file=sys.stderr,
                )
                row = attempt(i, rule, proof)
                report[key].append(row)
                if proof or j % 3 == 0:
                    bench.save(dest, report)
                print(
                    "ok",
                    a.profile,
                    key,
                    j,
                    len(order),
                    i,
                    rule,
                    row.get("total_ns", row.get("audit_ns")),
                    flush=True,
                    file=sys.stderr,
                )
        report["peak"] = bench.torch.cuda.max_memory_allocated()
        report["finished"] = True
        bench.save(dest, report)

    argv = [
        "generate.py",
        str(a.root),
        *plan.FLAGS[a.profile],
        *(["--cached", str(a.cached)] if a.cached else []),
        "--prompt-ids",
        "--max-new-tokens",
        "32",
        ",".join(map(str, warm)),
    ]
    with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
        bench.generate.main(after_requests=measure)
    check(report["finished"], "Missing result")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=plan.PROFILES)
    for name in ("root", "cached", "source", "updates", "folder"):
        p.add_argument("--" + name, type=Path, required=name != "cached")
    study(p.parse_args())
