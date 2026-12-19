"""Compare native lane-order INT8 attention against the lane and vector baselines."""

import argparse
import importlib
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

import accelerated
import byte_attention_check as check
import dash_run as dash
import evidence as ev
import record as r
import retrieval_check
import search_check
import short_mixer_run as bench
import signed_probe
import study


def trial(a, arm, packages, model, inputs, d, ctrl):
    api, rust, att, rms = packages
    cfg = check.settings(a.profile, arm)
    print("capture", arm, flush=True)
    torch.cuda.reset_peak_memory_stats()
    draft = api.load_mtp(
        a.root, depth=7, adaptive=True, binary=rust, projection_bits=(8, 4)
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
        observed = [s for s in calls if s.startswith(("sq_", "z_sq_", "byte_"))]
        check.names(arm, observed)
        live = torch.cuda.memory_allocated()
        result = bench.generation(runner, inputs, d, ctrl)
        print("timed", arm, check.common.rates(result["timed"]), flush=True)
        return {
            **result,
            "arm": arm,
            "calls": observed,
            "settings": cfg,
            "peak": torch.cuda.max_memory_allocated(),
            "live": live,
            "signed_bytes": runner.signed_bytes,
            "prefill_bytes": runner.prefill_bytes,
            "delta_bytes": runner.delta_bytes,
            "gate_kv_bytes": runner.gate_kv_bytes,
        }


def micro(api, model):
    device = torch.device("cuda:0")
    text = model.model.language_model
    signed = importlib.import_module(api.__name__ + ".signed")
    byte = importlib.import_module(api.__name__ + ".byteproj")
    byte.qualify(text)
    runner = SimpleNamespace(
        text=text,
        front=api.front.qualify(device),
        signed=signed.Tables(text),
        device=device,
        # signed_probe.cold prepares inputs on this stream, then hands them
        # to an independent stream for direct execution and CUDA capture.
        stream=torch.cuda.current_stream(device),
    )
    rows = []
    for k in (2048, 4096):
        rows.extend(signed_probe.cold(api, runner, range(1, 9), k, experiment=check))
    return rows


@torch.inference_mode()
def run(a):
    r.setup()
    dst = a.folder / (a.profile + ".json")
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Choose new output")
    refs = check.common.source.references(a, a.profile)
    _, ctrl, _, sha = refs
    d = r.environment([retrieval_check.source(name) for name in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        control=ev.fingerprint(ctrl),
        cache=sha,
        seed_cold=check.SEED,
        passes=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    packages = dash.modules()
    api = packages[0]
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    inputs = bench.prompts(tok, a.panel.parent)
    path = a.private / (a.profile + ".safetensors")
    study.equal(study.file_hash(path), sha, "Packed checkpoint")
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=a.profile == "ring-mid")
    d["cold"] = micro(api, model)
    accelerated.release()
    for arm in check.ORDER:
        d["passes"].append(trial(a, arm, packages, model, inputs, d, ctrl))
        r.save(pending, d)
        accelerated.release()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    s = check.audit(d, a.profile, refs, a.git)
    print("verified", a.profile, s["model"]["gain_pct"], flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.common.source.q.args(p)
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.set_defaults(git=True)
    run(p.parse_args())
