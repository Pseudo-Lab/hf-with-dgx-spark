"""Optional extra peer. Keep tokenizer, test runner and feedback in the host process."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter_ns

import run
import tasks


def worker(a):
    impl = a.work / "preston-hibana"
    base = a.work / "hibana"
    for dep in ("pyproject.toml", "uv.lock"):
        if (impl / dep).read_bytes() != (base / dep).read_bytes():
            raise ValueError("Use matching upstream environments")
    bin_dir = base / ".venv/bin"
    hf = a.hf / "hub"
    experts = (
        hf
        / "models--prestonlogan--Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana/snapshots"
        / run.engines.FAST_WEIGHTS
    )
    draft = (
        hf / "models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots" / run.engines.HDRAFT
    )
    args = [
        str(bin_dir / "python"),
        "-Bu",
        str(tasks.HERE / "fast_worker.py"),
        "--draft",
        str(draft),
        "--experts",
        str(experts),
        "--recipe",
        str(a.work / "hibana-fast.env"),
    ]
    if a.verify_only:
        args.append("--verify-only")
    environment = {
        k: v
        for k, v in os.environ.items()
        if k
        in {
            "LANG",
            "HOME",
            "USER",
            "TMPDIR",
            "CUDA_HOME",
            "CUDA_PATH",
            "XDG_CACHE_HOME",
        }
    }
    environment.update(
        PYTHONPATH=str(impl),
        PATH=str(bin_dir) + ":" + os.environ["PATH"],
        HF_HOME=str(a.hf),
        HIBANA_HF_CACHE=str(a.hf),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",
    )
    return subprocess.Popen(
        args,
        cwd=impl,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=environment,
    )


def main(a):
    run.r.setup()
    a.arm = "hibana"
    run.ensure(
        a.root.name == tasks.REV and not (a.folder / a.arm).exists(),
        "Choose a new destination",
    )
    run.ensure(
        not subprocess.check_output(["git", "status", "--porcelain"], cwd=run.ROOT),
        "Use a clean checkout",
    )
    tok = run.AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    warm = tasks.encode(tok, tasks.WARM)
    files = {
        str(f.relative_to(run.ROOT)): f
        for f in (
            *tasks.HERE.glob("*.py"),
            tasks.HERE / "browser.sh",
            run.LOW / "engines.py",
        )
    }
    record = run.r.named_environment(files)
    record.update(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=run.ROOT, text=True
        ).strip(),
        arm=a.arm,
        limit=tasks.LIMIT,
        warm_input=warm,
        warm_tokens=32,
        cache_sha256=None,
        flags=["fast", "12"],
    )
    with worker(a) as proc:

        def recv():
            for s in proc.stdout:
                if s.startswith("PRODUCT "):
                    return json.loads(s[len("PRODUCT ") :])
            raise RuntimeError("Hibana failed before the expected result")

        try:
            record["peer"] = recv()["verified"]
            if a.verify_only:
                run.ensure(proc.wait(timeout=90) == 0, "Preflight did not exit")
                print("Verified the extended fast profile")
                return
            ready = perf_counter_ns()
            print(json.dumps(warm), file=proc.stdin, flush=True)
            run.ensure(recv()["warm"] == run.engines.digest(warm), "Warmup mismatch")

            def answer(src):
                print("ANSWER", json.dumps(src), sep="\n", file=proc.stdin, flush=True)
                d = recv()
                run.ensure(d["input"] == run.engines.digest(src), "Changed prompt")
                ids = d.pop("output")
                run.stop(ids, tasks.LIMIT)
                d.update(
                    output_sha256=run.engines.digest(ids),
                    ids_sha256=d.pop("input"),
                    prompt_tokens=len(src),
                    output_tokens=len(ids),
                )
                return ids, d, None

            run.exercise(a, tok, answer, None, record, ready)
            print("DONE", file=proc.stdin, flush=True)
            record["peak"] = recv()["peak"]
            run.ensure(proc.wait(timeout=150) == 0, "Worker did not exit")
            run.save(a.folder / a.arm / "run.json", record)
        finally:
            if proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "browser-python", "work", "hf"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--verify-only", action="store_true")
    main(p.parse_args())
