"""Collect real GNU time and full-line delivery times from the unmodified CLI."""

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import launch_plan as plan
from launch_plan import CHECK, tasks


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def stamp():
    return [
        time.perf_counter_ns(),
        time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW),
        time.time_ns(),
    ]


def observe(argv, cwd, stderr):
    """Read bytes only in the timed window. No token checks or parsing on its path."""
    with tempfile.TemporaryDirectory() as log:
        clock = Path(log) / "process.time"
        args = ["/usr/bin/time", "-f", plan.FORMAT, "-o", str(clock), *argv]
        env = dict(os.environ, LC_ALL="C", PYTHONUTF8="1")
        env.pop("TIME", None)
        reads = []
        with stderr.open("xb") as err:
            stamps = [stamp()]
            with subprocess.Popen(
                args,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=err,
            ) as proc:
                for line in proc.stdout:
                    stamps.append(stamp())
                    reads.append(line)
                rc = proc.wait()
                stamps.append(stamp())
        CHECK(rc == 0, "CLI exited unsuccessfully. Keep stderr for diagnosis.")
        return b"".join(reads), stamps, clock.read_text()


def settings(a, cap, chosen, weights):
    info = plan.manifest(a.profile, cap, chosen, weights)
    info["commit"] = git(plan.ROOT, "rev-parse", "HEAD")
    info["sources"] = {
        n: tasks.digest((plan.HERE / n).read_bytes()) for n in plan.STUDY
    }
    return info


def session(a, chosen, weights):
    cap = plan.CAPS[a.index]
    argv = plan.command(a.profile, cap, a.root, a.cached, [q["prompt"] for q in chosen])
    stem = f"{a.profile}-{a.index}"
    stderr = a.logs / (stem + ".stderr")
    output = a.folder / (stem + ".jsonl")
    clocks = a.folder / (stem + ".json")
    CHECK(
        not any(p.exists() for p in (stderr, output, clocks)), "Use a new output path"
    )
    report = settings(a, cap, chosen, weights)
    raw, stamps, gnu = observe(
        [sys.executable, "-Bu", *argv], a.engine / "kernels/gb10-qwen4-lowbit", stderr
    )
    with output.open("xb") as f:
        f.write(raw)
    report.update(index=a.index, stdout=tasks.digest(raw), stamps=stamps, gnu=gnu)
    with clocks.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    rows = [json.loads(line) for line in raw.splitlines()]
    windows = plan.verify_times(stamps, gnu, rows)
    for x, r in zip(chosen, rows, strict=True):
        plan.verify_line(r, x, a.profile, cap)
    print(a.profile, a.index, cap, [v[0] for v in windows], gnu.split()[0], flush=True)


def proof(a, chosen, weights):
    # This process is never used to measure startup or delivery.
    CHECK(
        tasks.HERE == a.engine / "experiments/qwen4-products",
        "For independent checks put the engine first on PYTHONPATH and run with -P",
    )
    import run as bench
    from run_edits import history

    cap = a.proof
    dest = a.folder / f"{a.profile}-proof-{cap}.json"
    CHECK(not dest.exists(), "Use a new proof path")
    bench.r.setup()
    CHECK(bench.ROOT == a.engine, "Different runtime")
    report = settings(a, cap, chosen, weights)
    report["env"] = bench.r.environment(())
    report["build"] = {
        p.name: bench.study.experiment.check_build(p) for p in bench.search_check.BUILDS
    }
    CHECK(
        all(
            v["kernel"] == {"commit": plan.ENGINE, "dirty": False}
            for v in report["build"].values()
        ),
        "Engine build mismatch",
    )
    tok = bench.AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    warm = tasks.encode(tok, tasks.WARM)
    report.update(warm_input=warm, warm_tokens=32, proofs=[])

    def verify(runner, _tok, inputs):
        widths = sorted(runner.blocks)
        CHECK(
            len(inputs) == 1
            and inputs[0].flatten().tolist() == warm
            and runner.head is None
            and runner._code_lookup
            and runner._prompt_lookup
            and runner._rust_choice
            and widths[-1] == cap,
            "Wrong model, verifier or warmup",
        )
        report.update(widths=widths, scratch=runner._rust_choice.nbytes)
        for i, ex in enumerate(chosen):
            old = runner._rust_choice.hits
            full = bench.check.verify_generation(
                runner, bench.tensor(ex["prompt"]), tasks.LIMIT
            )
            trace = history(runner)
            plan.pick.check_count("rust", trace, runner._rust_choice.hits - old)
            CHECK(full == ex["gold"], "Changed ID, logits or final state")
            report["proofs"].append({"index": i, "proof": full, "history": trace})
            print("proof", a.profile, cap, i, len(trace), file=sys.stderr, flush=True)

    argv = plan.command(a.profile, cap, a.root, a.cached, [warm], 32)
    with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
        bench.generate.main(after_requests=verify)
    CHECK(len(report["proofs"]) == len(chosen), "Missing proof")
    with dest.open("x") as f:
        json.dump(report, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=plan.PROFILES)
    for field in ("engine", "root", "folder", "logs", "source", "updates", "cached"):
        p.add_argument("--" + field, type=Path, required=field != "cached")
    v = p.add_mutually_exclusive_group(required=True)
    v.add_argument("--index", type=int, choices=range(len(plan.CAPS)))
    v.add_argument("--proof", type=int, choices=sorted(set(plan.CAPS)))
    a = p.parse_args()
    CHECK(
        all(
            path.is_absolute()
            for path in (a.engine, a.root, a.folder, a.logs, a.source, a.updates)
        )
        and (not a.cached or a.cached.is_absolute()),
        "Use absolute paths",
    )
    CHECK(
        git(a.engine, "rev-parse", "HEAD") == plan.ENGINE
        and all(not git(r, "status", "--porcelain") for r in (plan.ROOT, a.engine)),
        "Use clean pinned source and build trees",
    )
    chosen, weights = plan.fixtures(a.profile, a.source, a.updates)
    CHECK(
        (a.cached is None) == (a.profile == "bf16") and a.root.name == tasks.REV,
        "Wrong model",
    )
    if a.cached:
        with a.cached.open("rb") as f:
            CHECK(
                hashlib.file_digest(f, "sha256").hexdigest() == weights,
                "Different W3 weights",
            )
    a.folder.mkdir(parents=True, exist_ok=True)
    a.logs.mkdir(parents=True, exist_ok=True)
    (proof if a.proof else session)(a, chosen, weights)


if __name__ == "__main__":
    main()
