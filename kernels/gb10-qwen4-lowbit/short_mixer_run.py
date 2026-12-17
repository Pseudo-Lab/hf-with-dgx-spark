"""Time short CUDA Rust mixer graphs for the lossless and channel4 Qwen4 targets."""

import argparse
import importlib
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accelerated
import dash_run as dash
import evidence as ev
import mixer_panel_run as bench
import public_suite
import record as r
import retrieval_check
import search_check
import short_mixer_check as check
import study


def projections(root, profile, api, att):
    mod = importlib.import_module(api.__name__ + ".mixer")
    frag = importlib.import_module(api.__name__ + ".loss_frag")
    device = torch.device("cuda:0")
    table = att.tables.lookup(device)[0]
    binding = mod.front.qualify(device)
    layers = {}
    for n in check.WIDTHS:
        rng = torch.Generator(device=device).manual_seed(check.panels.SEED)
        reader = api.loader._Shards(root)
        layers[str(n)] = [
            bench.inspect(
                mod,
                binding,
                reader,
                i,
                rng,
                frag,
                table,
                int8=profile == "channel4",
                rows=n,
            )
            for i in range(81)
        ]
    return layers


def prompts(tok, out):
    inputs = r.inputs(tok)
    for i, (tag, kind, text) in enumerate(
        public_suite.standard_inputs(out / "gpuwerk-bench.txt", 1)
    ):
        if i in (0, 4, 8, 10):
            encoded = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
            inputs[kind + "-" + tag] = encoded

    study.equal(
        {k: x.input_ids.shape[-1] for k, x in inputs.items()},
        check.CASES,
        "input lengths",
    )
    return inputs


def schedule(runner):
    return list(zip(runner.drafted, runner.checked, runner.accepted, strict=True))


def generation(runner, inputs, d, ctrl):
    """Save one proof per prompt and validate every timed replay, including its proposals."""
    proofs = {}
    events = {}
    for name, x in inputs.items():
        t = r.trace_runner(runner, x)
        if name in ctrl["traces"]:
            study.equal(t, ctrl["traces"][name], "fixed traces")
        proofs[name] = check.mask(t)
        events[name] = schedule(runner)
    study.equal(proofs, d.setdefault("proof", proofs), "Token, logit or cache mismatch")
    ledger = ev.fingerprint(events)
    study.equal(ledger, d.setdefault("schedule", ledger), "Different proposal trace")
    timed = []
    for name in [*inputs, *reversed(inputs)]:
        ids, row = r.stream_runner(runner, inputs[name], 128)
        row.update(case=name, output_sha256=ev.fingerprint(ids))
        check.clock(row, proofs[name])
        study.equal(schedule(runner), events[name], "Different timed proposal trace")
        timed.append(row)
    return {"proof": ev.fingerprint(proofs), "schedule": ledger, "timed": timed}


def model_trial(a, arm, packages, model, inputs, d, ctrl):
    api, rust, att, rms = packages
    cfg = dict(check.source.settings(a.profile, "rust"), rust_short_mixer=arm == "B")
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
        with api.front.observe(graph_only=True) as calls:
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
        observed = [k for k in calls if k.startswith("mixer_")]
        study.equal(
            observed, check.names(a.profile, arm == "B"), "Captured mixer kernels"
        )
        measured = generation(runner, inputs, d, ctrl)
        print("timed", arm, check.rates(measured["timed"]), flush=True)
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
    ref, ctrl, _, sha = refs
    prior = check.inputs(a.panel.parent, ref, True)
    d = r.environment([retrieval_check.source(name) for name in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        control=ev.fingerprint(ctrl),
        cache=sha,
        input_seed=check.panels.SEED,
        passes=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    packages = dash.modules()
    api, _, att, _ = packages
    d["layers"] = projections(a.root, a.profile, api, att)
    for n in check.WIDTHS:
        print(
            "projection",
            n,
            check.audit_width(
                d["layers"][str(n)], n, prior[int(a.profile == "channel4")], prior[0]
            ),
            flush=True,
        )
    accelerated.release()
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    inputs = prompts(tok, a.panel.parent)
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
    print(
        check.audit(d, a.profile, refs, prior, True)["model"]["change_pct"], flush=True
    )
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
