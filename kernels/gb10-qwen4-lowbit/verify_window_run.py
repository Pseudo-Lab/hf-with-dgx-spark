"""Benchmark deferred DeltaNet records and full-model verification graphs on GB10."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import accelerated
import dash_run as dash
import evidence as ev
import record as r
import retrieval_check
import search_check
import short_mixer_run as prior
import study
import torch
import verify_window_check as check
from transformers import AutoTokenizer


def isolated(att):
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(check.SEED)

    def bf(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=gen)

    sigmoid = att.tables.lookup(device)[1]
    fs = att.membership._loaded(device)
    assert att.verify.qualified("rust_window", device)

    def launch(arm, x, ab, state, out, records, coeff):
        if arm == "A":
            att.window._advance[(256,)](
                x,
                ab,
                state,
                out,
                records,
                *coeff,
                sigmoid,
                16,
                len(x),
                True,
                num_warps=1,
                enable_fp_fusion=False,
            )
        else:
            att.verify._launch(fs, x, ab, state, out, records, *coeff, sigmoid)

    def trial(n):
        pool = [
            (
                bf(n, 1, 8192),
                bf(n, 2, 32),
                torch.randn((1, 32, 128, 128), device=device, generator=gen),
                torch.empty((n, 32, 128), device=device, dtype=torch.bfloat16),
                torch.empty((n, 32, 260), device=device),
                att.decay._make(bf(32), bf(32)),
            )
            for _ in range(check.LAYERS)
        ]

        def words():
            return (
                torch.stack([p[3] for p in pool]),
                torch.stack([p[4][:, :, :257] for p in pool]),
            )

        graphs = {}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for arm in "AB":
                for args in pool:
                    launch(arm, *args)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    for args in pool:
                        launch(arm, *args)
                graphs[arm] = graph
        torch.cuda.current_stream().wait_stream(stream)
        digests = {}
        for arm in "AB":
            for args in pool:
                args[3].fill_(float("nan"))
                args[4].fill_(float("nan"))
            graphs[arm].replay()
            y, rec = words()
            ev.check(
                bool(torch.isfinite(y).all()) and bool(torch.isfinite(rec).all()),
                "Incomplete graph writes",
            )
            digests[arm] = [r.checksum(t) for t in (y, rec)]
        study.equal(digests["A"], digests["B"], "Deferred records")
        refill = torch.empty(64 * 1024 * 1024, dtype=torch.int8, device=device)
        us = {"A": [], "B": []}
        for j in range(check.BLOCKS + 1):
            for arm in "ABBA" if j % 2 else "BAAB":
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                refill.zero_()
                begin.record()
                graphs[arm].replay()
                end.record()
                end.synchronize()
                if j:
                    us[arm].append(1000 * begin.elapsed_time(end) / check.LAYERS)
        return {"us": us, "digests": digests}

    return {str(n): trial(n) for n in check.WIDTHS}


def generation(runner, inputs, d, ctrl):
    """Save one proof per prompt and validate every timed replay, including its proposals."""
    proofs = {}
    events = {}
    for name, x in inputs.items():
        t = r.trace_runner(runner, x)
        if name in ctrl["traces"]:
            study.equal(t, ctrl["traces"][name], "fixed traces")
        proofs[name] = prior.check.mask(t)
        events[name] = prior.schedule(runner)
    study.equal(proofs, d.setdefault("proof", proofs), "Token, logit or cache mismatch")
    ledger = ev.fingerprint(events)
    study.equal(ledger, d.setdefault("schedule", ledger), "Different proposal trace")
    study.equal(
        events, d.setdefault("decisions", events), "Different verification widths"
    )
    timed = []
    for name in [*inputs, *reversed(inputs)]:
        ids, row = r.stream_runner(runner, inputs[name], 128)
        row.update(case=name, output_sha256=ev.fingerprint(ids))
        prior.check.clock(row, proofs[name])
        study.equal(
            prior.schedule(runner), events[name], "Different timed proposal trace"
        )
        timed.append(row)
    return {"proof": ev.fingerprint(proofs), "schedule": ledger, "timed": timed}


def model_trial(a, arm, packages, model, inputs, d, ctrl):
    api, rust, att, rms = packages
    cfg = dict(check.source.settings(a.profile, "rust"), rust_short_mixer=False)
    print("capture", arm, flush=True)
    torch.cuda.reset_peak_memory_stats()
    draft = api.load_mtp(
        a.root,
        depth=7,
        adaptive=True,
        binary=rust,
        projection_bits=(8, 4),
        wide_suffix=True,
    )
    with ExitStack() as stack:
        with att.rust_window(arm == "B") as calls:
            runner = stack.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    capacity=2048,
                    draft=draft,
                    retain_prefill=True,
                    accelerated=True,
                    **cfg,
                )
            )
        observed = dict(calls)
        study.equal(observed, check.names(arm), "Captured verification kernels")
        measured = generation(runner, inputs, d, ctrl)
        print("timed", arm, prior.check.rates(measured["timed"]), flush=True)
        return {
            "arm": arm,
            **measured,
            "settings": cfg,
            "calls": observed,
            "peak": torch.cuda.max_memory_allocated(),
        }


@torch.inference_mode()
def run(a):
    r.setup()
    dst = a.folder / (a.profile + ".json")
    ev.check(not dst.exists(), "Choose new output")
    refs = check.source.references(a, a.profile)
    _, ctrl, _, sha = refs
    old = check.control(a.panel.parent, a.profile, refs, True)
    d = r.environment([retrieval_check.source(name) for name in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        control=ev.fingerprint(ctrl),
        cache=sha,
        input_seed=check.SEED,
        passes=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    packages = dash.modules()
    api, _, att, _ = packages
    d["isolated"] = isolated(att)
    print("graphs", check.graphs(d), flush=True)
    accelerated.release()
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    inputs = prior.prompts(tok, a.panel.parent)
    if a.profile == "channel4":
        path = a.private / "channel4.safetensors"
        study.equal(study.file_hash(path), sha, "Packed checkpoint")
        model = api.load_cache(a.root, path)
        api.prepare_(model)
    else:
        model = api.load_lossless(a.root, dense="extended")
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    for arm in check.ORDER:
        d["passes"].append(model_trial(a, arm, packages, model, inputs, d, ctrl))
        r.save(dst.with_suffix(".pending"), d)
        accelerated.release()
    d["verified"] = ev.fingerprint(d)
    print(check.audit(d, a.profile, refs, old, True)["model"]["change_pct"], flush=True)
    r.save(dst.with_suffix(".pending"), d)
    dst.with_suffix(".pending").rename(dst)
    print("verified", a.profile, d["verified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.source.q.args(p)
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.MODELS)
    p.set_defaults(git=True)
    run(p.parse_args())
