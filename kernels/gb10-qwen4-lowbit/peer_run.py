"""Time hash-pinned public text prompts, keeping raw generations private."""

import argparse
import subprocess
from pathlib import Path

import torch
from transformers import AutoTokenizer

import evidence as ev
import grid_check as grid
import grid_run
import peer_check as check
import public_local
import record as r
import study
import summarize


@torch.inference_mode()
def measure(a):
    r.setup()
    name = check.key(a.profile, a.method)
    target = check.control(a.profile, a.method)
    private = a.private / "scenarios"
    dest = a.out / (name + ".json")
    raw = private / (name + ".json")
    ev.check(not dest.exists() and not raw.exists(), "Use new output paths")
    native = a.profile == check.REFERENCE
    files = [summarize.SOURCES.get(f, ev.HERE) / f for f in sorted(check.SOURCES)]
    base = ev.read(a.records / "reference.json")
    control = ev.read(a.records / (a.profile + ".json"))
    ev.validate(control, base)
    data = r.environment(files)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ev.ROOT, text=True
    ).strip()
    for f in files:
        ev.check(
            summarize.historical(revision, f) == data["sources"][f.name],
            "Commit the experiment before measuring",
        )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    jobs, published = check.source(a.inputs, tok)
    old = None if name == target else ev.read(a.out / (target + ".json"))
    if old is not None:
        check.audit(old, old, ev.read(a.records / (old["profile"] + ".json")), git=True)
        study.equal(old["sources"], data["sources"], "Changed benchmark implementation")
    data.update(
        key=name,
        profile=a.profile,
        method=a.method,
        measured_at=revision,
        traces_sha256=ev.fingerprint(control["traces"]),
        draft=None,
        prompts=[row[-1] for row in jobs],
        published=published,
        baseline=old["verified"] if old else None,
        runs=[],
    )
    depth = grid.METHODS[a.method]
    ctx = grid_run.contexts(a, native, data, tok, control)
    answers = []
    with ctx(2048) as runner:
        grid_run.record_binary(data, runner)
        if not native:
            study.equal(
                r.runner_stamp(runner, tok), control["traces"], "Different target"
            )
        for i in (1, 2):
            public_local.measure(
                runner, tok, f"[request krew-w{i}]\nCount from one to fifty.", 128
            )
        for trial in range(1 if native else 3):
            samples, outputs = [], []
            for pos, job in enumerate(jobs):
                shot, output = grid_run.one(runner, tok, job, depth, 2048, trial)
                shot["amount"] = check.grade(shot, output, tok, job[-1]["task"])
                compare = old or data
                if compare["runs"]:
                    ref = compare["runs"][0][pos]
                    for k in ("output_tokens", "output_sha256", "stop", "amount"):
                        study.equal(shot[k], ref[k], job[-1]["name"] + " " + k)
                samples.append(shot)
                outputs.append(output)
                print(
                    name,
                    trial,
                    shot["name"],
                    len(output),
                    shot["stop"],
                    shot["amount"],
                    round((len(output) - 1) * 1e9 / shot["decode_ns"], 2),
                    flush=True,
                )
            data["runs"].append(samples)
            answers.append(outputs)
    data["verified"] = ev.fingerprint(data)
    check.audit(data, old or data, control, git=True)
    r.save(raw, answers)
    check.regrade(data, private, tok)
    r.save(dest, data)
    print("verified", name, data["verified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "records", "private", "inputs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("profile")
    p.add_argument("method", choices=grid.METHODS)
    p.add_argument("--dflash-root", type=Path)
    a = p.parse_args()
    if a.method.endswith("dfauto") and a.dflash_root is None:
        p.error("Supply the pinned draft")
    measure(a)
