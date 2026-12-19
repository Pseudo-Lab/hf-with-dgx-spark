"""Replace only the gated norm in four Qwen4 decoder instances on one GB10."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import torch
from kernels import get_local_kernel
from transformers import AutoTokenizer

import contract

ORDER = "ABBA"
REPEATS = 4
TOKENS = 128
NAMES = (
    "gb10-qwen4-lowbit",
    "gb10-binary-draft",
    "gb10-qwen4-attention",
    "gb10-rmsnorm-gated",
)
SOURCES = (
    "Cargo.toml",
    "Cargo.lock",
    "build.toml",
    "rust-git-hashes.json",
    "src/lib.rs",
    "tvm-ffi-ext/krew_oxide_gated/__init__.py",
    "build-local.sh",
    "rustc-remap.sh",
    "compare.py",
    "contract.py",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def watch(stack, mod, old):
    # Instrument launches during setup and proof only. Graph replay does
    # not re-enter Python. Reject unexpected eager fallback even in control.
    parent = mod.single if old else mod
    fn = parent._launch
    calls = Counter()

    def launch(*args):
        x = args[int(old)]
        phase = "capture" if torch.cuda.is_current_stream_capturing() else "host"
        calls[f"{phase}-{x.numel() // 128}"] += 1
        return fn(*args)

    stack.enter_context(patch.object(parent, "_launch", launch))
    if old:

        def reject(*args, **kw):
            raise RuntimeError("Unplanned eager gate")

        stack.enter_context(patch.object(parent, "_reference", reject))
    return calls


def benchmark(a):
    packages = a.packages.resolve()
    sys.path.insert(0, str(packages / NAMES[0]))
    import accelerated
    import block_run
    import evidence as ev
    import record as r
    import study

    ev.check(not a.out.exists(), "Choose a new output file")
    root = a.model.resolve()
    control = ev.read(r.REPORT / "reference.json")
    ev.validate(control, control)
    r.setup()
    provenance = {k: study.experiment.check_build(packages / k) for k in NAMES}
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
    ).strip()
    for src in SOURCES:
        content = subprocess.check_output(
            ["git", "show", f"{commit}:{(HERE / src).relative_to(REPO)}"], cwd=HERE
        )
        ev.check(content == (HERE / src).read_bytes(), "Uncommitted measurement source")
    files = list(a.build.glob("*/*.so"))
    ev.check(
        len(files) == 1
        and sha(files[0].with_name("__init__.py"))
        == sha(HERE / "tvm-ffi-ext/krew_oxide_gated/__init__.py"),
        "Unexpected build",
    )
    env = r.environment([HERE / k for k in SOURCES])
    env.update(
        commit=commit,
        packages=provenance,
        shared_library=sha(files[0]),
        apache_tvm_ffi=version("apache-tvm-ffi"),
    )
    api, binary, att, old = [
        get_local_kernel(packages / name / "build") for name in NAMES
    ]
    oxide = get_local_kernel(a.build.resolve())
    op = contract.run(old, oxide)
    r.setup()
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    items = r.inputs(tok)
    model = api.load_lossless(root, dense="extended")
    api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    print("Loaded full model", flush=True)
    runs = []
    same = {}
    for idx, method in enumerate("BAAB" if a.reverse else ORDER):
        draft = api.load_mtp(
            root, depth=7, adaptive=True, binary=binary, projection_bits=(8, 4)
        )
        mod = old if method == "A" else oxide
        row = {"method": method, "samples": []}
        with torch.inference_mode(), ExitStack() as decoder:
            with ExitStack() as proof:
                calls = watch(proof, mod, mod is old)
                runner = decoder.enter_context(
                    api.decoder(
                        model,
                        att,
                        rms=mod,
                        router=True,
                        accelerated=True,
                        draft=draft,
                        screen_head=True,
                        screen_bits=4,
                        retain_prefill=True,
                        rust_gate_kv=True,
                        capacity=2048,
                    )
                )
                row["trace"], row["screened"] = block_run.traces(
                    runner, tok, control, 7
                )
                row["launches"] = dict(calls)
                ev.check(
                    sum(v for k, v in calls.items() if k.startswith("capture-")) >= 30,
                    "No Qwen4 gate capture",
                )
                print(idx, method, row["launches"], flush=True)
            row["before"] = r.hardware()
            for repeat in range(REPEATS):
                for name in list(items)[:: 1 if repeat % 2 == 0 else -1]:
                    ids, timing = r.stream_runner(runner, items[name], TOKENS)
                    ev.check(
                        ids == control["traces"][name]["output"], "Changed timed IDs"
                    )
                    props = [
                        list(v)
                        for v in (runner.checked, runner.drafted, runner.accepted)
                    ]
                    ev.check(
                        props == same.setdefault(name, props),
                        "Different draft decisions",
                    )
                    row["samples"].append(
                        {
                            "case": name,
                            "ids": ev.fingerprint(ids),
                            "steps": ev.fingerprint(props),
                            **timing,
                        }
                    )
            row["after"] = r.hardware()
        del runner, draft
        accelerated.release()
        runs.append(row)
        print(
            idx,
            method,
            round(sum(s["total_ms"] for s in row["samples"]), 3),
            flush=True,
        )
    data = {"env": env, "operator": op, "model": runs, "decisions": same}
    with a.out.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("build", type=Path)
    p.add_argument("--reverse", action="store_true", help="Run BAAB in a fresh process")
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--packages", type=Path, default=contract.DEFAULT)
    p.add_argument("--out", type=Path, required=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    benchmark(p.parse_args())
