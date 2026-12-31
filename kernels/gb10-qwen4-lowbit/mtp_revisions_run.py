"""Run an old and current MTP layer against one pinned, fully verified W3 model."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accelerated
import adaptive_window_run as existing
import context_run as context
import dash_run as bench
import evidence as ev
import mtp_revisions_check as check
import record as r
import retrieval_check
import search_check
import study

ctx, peer = check.w.ctx, check.w.peer


@torch.inference_mode()
def run(a):
    r.setup()
    a.git = True
    a.profile = check.w.staged.base.W3
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / (a.band + ".json")
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Use fresh results")
    _, ctrl, sha = check.w.staged.base.identity(a, a.profile)
    path = a.private / (a.profile + ".safetensors")
    study.equal(study.file_hash(path), sha, "Unexpected W3 cache")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts, meta = context.render(a, tok)
    stock = peer.audit(ev.read(a.peer))
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    cfg = check.policy(a.band)
    control = check.w.anchor(a, a.band)
    roots = {check.weights.PUBLIC: a.previous, check.weights.LOCAL: a.root}
    required = check.hashes(ev.read(a.revisions))
    for rev, files in required.items():
        for f, sha256 in files.items():
            study.equal(
                study.file_hash(roots[rev] / f), sha256, "Wrong draft file " + f
            )
    d.update(
        config=cfg,
        hashes=required,
        prompts=meta,
        rounds=[],
        anchor=control["verified"],
        stock=peer.digest(stock),
        capacity=cfg["capacity"],
        target=ev.fingerprint(ctrl["traces"]),
        cache=sha,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    torch.cuda.reset_peak_memory_stats()
    packages = bench.modules()
    api, binary, _, _ = packages
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    d["proof"] = control["proof"]
    proposals = {
        rev: api.load_mtp(
            roots[rev],
            depth=7,
            adaptive=True,
            binary=binary,
            projection_bits=tuple(cfg["bits"]),
            **cfg["draft"],
        )
        for rev in check.REVS
    }
    for j, rev in enumerate(check.ORDER):
        existing.trial(
            model, packages, tok, prompts, d, proposals[rev], check.MODE, j >= 2
        )
        d["rounds"][-1]["revision"] = rev
        accelerated.release()
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    summary = check.audit(ev.read(pending), a, a.band)
    print(a.band, summary["verified"], flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--band", choices=ctx.BANDS, required=True)
    p.add_argument("--previous", type=Path, required=True)
    check.options(p)
    run(p.parse_args())
