"""CUPTI windows around Qwen4 W3 prefill and verification on one GB10."""

import argparse
import subprocess
from pathlib import Path

import torch
from kernels import get_local_kernel
from transformers import AutoTokenizer

import accelerated
import evidence as ev
import kernel_time as timing
import kernel_time_check as base
import record as r
import study
import w3_time_check as audit


def benchmark(a):
    ev.check(
        not a.folder.exists() or not (a.folder / "time.json").exists(),
        "Choose a new output",
    )
    a.folder.mkdir(exist_ok=True, parents=True)
    r.setup()
    control = audit.reference(a, True)
    path = a.private / (control["profile"] + ".safetensors")
    sha = study.file_hash(path)
    ev.check(sha == control["cache"]["sha256"], "Changed W3 file")
    pkg = a.packages.resolve()
    env = r.environment([base.HERE / p for p in audit.SOURCES])
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=base.HERE, text=True
    ).strip()
    env.update(
        commit=rev,
        packages={k: study.experiment.check_build(pkg / k) for k in base.PACKAGES},
    )
    audit.environment(env, control, True)
    api, att, rms, binary = [get_local_kernel(pkg / k / "build") for k in base.PACKAGES]
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    data = {"env": env, "cache": sha, "profiles": {}}
    for tag in ("mtp7", "greedy"):
        draft = (
            api.load_mtp(
                a.root, depth=7, adaptive=True, binary=binary, projection_bits=(8, 4)
            )
            if tag == "mtp7"
            else None
        )
        with (
            torch.inference_mode(),
            api.decoder(
                model,
                att,
                rms=rms,
                router=True,
                accelerated=True,
                draft=draft,
                retain_prefill=True,
                rust_ple=True,
                rust_gate_kv=True,
                rust_delta=True,
                rust_int8=True,
                capacity=2048,
            ) as runner,
        ):
            print(tag, flush=True)
            ev.check(runner.head is None, "Unexpected vocabulary screening")
            data["profiles"][tag] = timing.profile(runner, tok, control, a.folder)
        del runner, draft
        accelerated.release()
    data["verified"] = ev.fingerprint(data)
    r.save(a.folder / "time.pending", data)
    audit.check(data, control, True)
    (a.folder / "time.pending").rename(a.folder / "time.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "packages", "private", "folder"):
        p.add_argument(name, type=Path)
    audit.args(p)
    benchmark(p.parse_args())
