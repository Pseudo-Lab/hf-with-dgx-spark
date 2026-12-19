"""Profile Channel4 and expert-level switches on the very same MTP7 decoder."""

import argparse
import subprocess
from pathlib import Path

import torch
from kernels import get_local_kernel
from transformers import AutoTokenizer

import evidence as ev
import expert_cost_check as check
import kernel_time
import record as r
import study


@torch.inference_mode()
def run(a):
    path = a.folder / (a.profile + ".json")
    ev.check(not path.exists(), "Use a new report")
    a.folder.mkdir(parents=True, exist_ok=True)
    r.setup()
    ref, ctrl, sha = check.reference(a.inputs, a.profile, True)
    source = a.private
    if a.profile != "channel4":
        source = source / "expert-cache"
    cache = source / (a.profile + ".safetensors")
    study.equal(study.file_hash(cache), sha, "Unverified input")
    pkg = a.packages.resolve()
    env = r.environment([ev.HERE / n for n in sorted(check.SOURCES)])
    env.update(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ev.HERE, text=True
        ).strip(),
        packages={
            k: study.experiment.check_build(pkg / k) for k in check.base.PACKAGES
        },
    )
    check.environment(env, ref, True)
    api, att, rms, binary = [
        get_local_kernel(pkg / k / "build") for k in check.base.PACKAGES
    ]
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    model = api.load_cache(a.root, cache)
    api.prepare_(model)
    policy = check.policy()
    predictor = api.load_mtp(
        a.root,
        depth=7,
        adaptive=True,
        binary=binary,
        projection_bits=(8, 4),
        **policy["draft"],
    )
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        accelerated=True,
        draft=predictor,
        retain_prefill=True,
        capacity=2048,
        **policy["settings"],
    ) as runner:
        cases = kernel_time.profile(runner, tok, ctrl, a.folder)
    data = {
        "profile": a.profile,
        "policy": policy,
        "env": env,
        "cache": sha,
        "timing": cases,
    }
    data["verified"] = ev.fingerprint(data)
    r.save(path.with_suffix(".pending"), data)
    check.validate(data, a.profile, (ref, ctrl, sha), True)
    path.with_suffix(".pending").rename(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("root", "private", "inputs", "packages", "folder"):
        p.add_argument(item, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    run(p.parse_args())
