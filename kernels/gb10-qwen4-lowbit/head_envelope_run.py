"""Test both sides of each screening interval, including discarded vocabulary rows."""

import argparse
import gc
import hashlib
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run
import dflux_check as duo
import dflux_run as small
import draft_tiers_run as prev
import evidence as ev
import head_envelope_check as check
import record as r
import retrieval_check
import search_check
import study


def stress():
    j = torch.arange(2048)
    sign = (j % 2 * 2 - 1).float()
    seq = (
        torch.stack(
            [
                torch.zeros_like(sign),
                sign * 0.0,
                sign * 2.0**-120,
                sign * 2.0**32,
                (j == 2031).float() * 2.0**32,
                sign * torch.exp2((j % 151).float() - 119),
                sign * ((j * 29) % 127).float() / 127,
                sign * 2.0**34,
            ]
        )
        .bfloat16()
        .cuda()
    )
    return [seq[:n].contiguous() for n in range(1, 9)]


def test_bounds(index, x, gold):
    est, radius = index.filter(x)
    n = x.numel() // 2048
    ev.check(
        gold.shape == est.shape == radius.shape == (n, ev.V)
        and torch.isfinite(gold).all()
        and torch.isfinite(est).all()
        and (radius > 0).all(),
        "Bad full or screened projection",
    )
    high = (est + radius).bfloat16()
    low = (est - radius).bfloat16()
    free = gold.max(1, keepdim=True)
    approximate = est.argmax(1)
    altered = (est.bfloat16().view(torch.int16) != gold.view(torch.int16)).sum()
    est[:, list(accuracy.EOS)] = -torch.inf
    seed = est.argmax(1, keepdim=True)
    floor = gold.gather(1, seed)
    fixed = gold.clone()
    fixed[:, list(accuracy.EOS)] = -torch.inf
    fallback = (x.view(n, 2048).abs() > 2.0**32).any(1)
    ev.check(
        torch.equal(radius.isposinf(), fallback[:, None].expand_as(radius)),
        "Incorrect fallback",
    )
    return {
        "positions": n,
        "scores": gold.numel(),
        "kept": int((high >= floor).sum()),
        "changed": int(altered),
        "unmasked": int((approximate != free.indices[:, 0]).sum()),
        "without_eos": int((seed[:, 0] != fixed.argmax(1)).sum()),
        "bad_upper": int((high < gold).sum()),
        "bad_lower": int((low > gold).sum()),
        "tie": int(((gold == free.values).sum(1) > 1).sum()),
        "forced": int(fallback.sum()),
    }


def scan(samples, w, lanes, indices):
    digest = hashlib.sha256()
    log = {k: [] for k in indices}
    for x in samples:
        gold = lanes.gemv(x, w).view(-1, ev.V)
        digest.update(accuracy.bits(gold).cpu().numpy())
        for k, index in indices.items():
            out = test_bounds(index, x, gold)
            ev.check(
                out["bad_lower"] == out["bad_upper"] == 0,
                "Missed a full vocabulary score",
            )
            log[k].append(out)
    return {
        **log,
        "activations": accuracy.checksum(torch.cat(samples)),
        "reference": digest.hexdigest(),
    }


def actual(runner, q, target):
    samples = []
    host = runner.head
    choose = host.select

    def observe(x):
        samples.append(x.clone())
        return choose(x)

    with patch.object(host, "select", observe):
        replay = small.timed(runner, q)
    study.equal(replay["output"], target["output"], "Changed ID during capture")
    study.equal(replay["cache"], ev.fingerprint(target["cache"]), "Changed cache")
    return samples


@torch.inference_mode()
def run(a):
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / "result.json"
    tmp = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not tmp.exists(), "Use a new folder")
    r.setup()
    _, _, sha, serial, base = check.head.sources(a.inputs, True)
    prev_data = check.priors(a.inputs, True)
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        checkpoint=sha,
        serial=serial["verified"],
        baseline=base["verified"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        stress=list(check.STRESS),
        cases={},
        priors={k: v[0]["verified"] for k, v in prev_data.items()},
    )
    path = a.private / "channel4.safetensors"
    study.equal(study.file_hash(path), sha, "Changed checkpoint")
    api, rust, att, rms = dash_run.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts = prev.inputs(tok, a.prompts)
    win = import_module(api.__name__ + ".winner")
    lanes = import_module(api.__name__ + ".lanes")
    w = model.lm_head.packed
    gain = model.model.language_model.hyper_connection_mixer.hc_norm.weight
    grouped = win.Index(w, gain=gain)
    for arm in "AC":
        cfg = duo.policy(arm)
        if arm == "A":
            draft = api.load_mtp(
                a.root,
                binary=rust,
                **{**cfg, "projection_bits": tuple(cfg["projection_bits"])},
            )
        else:
            draft = api.load_dflux(a.root, a.draft, rust=rust, block_bits=4)
        with api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            capacity=2048,
            accelerated=True,
            draft=draft,
            retain_prefill=True,
            **check.head.settings("S", native=True),
        ) as runner:
            indices = dict(
                zip(check.METHODS, [grouped, runner.head.index], strict=True)
            )
            if arm == "A":
                d["cases"]["stress"] = scan(stress(), w, lanes, indices)
                print("stress passed", flush=True)
            for name, q in prompts.items():
                xs = actual(runner, q, serial["blocks"][name]["target"])
                label = arm + "-" + name
                d["cases"][label] = scan(xs, w, lanes, indices)
                print(
                    "covered",
                    label,
                    len(xs),
                    sum(len(x) for x in xs) * ev.V,
                    flush=True,
                )
        del indices, runner, draft
        gc.collect()
        torch.cuda.empty_cache()
    d["after"] = study.file_hash(path)
    d["verified"] = ev.fingerprint(d)
    check.verify(d, a.inputs, True)
    r.save(tmp, d)
    tmp.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "inputs", "prompts", "draft", "folder"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
