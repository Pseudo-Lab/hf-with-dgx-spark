"""Fit cyclic W3 and parity P4 to a four-bit budget using Qwen4 weights alone."""

import argparse
import importlib
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import blend_check as check
import blend_plan as plan
import evidence as ev
import h16_distortion as proxy
import h16_run as audit
import micro_run
import record as r
import retrieval_check
import search_check
import study
import wiki_trace


def scores(api, reader, i, a, b, slab, *, channels=False):
    gain = a.mlp_hyper_connection.hc_norm.weight
    prior = api.canonical.moments.incoming(gain)
    w3, p4 = a.mlp.experts, b.mlp.experts
    row = {
        "layer": i,
        "prior": wiki_trace.digest(prior, slab),
        "original": [],
        "decoded": [[], []],
    }

    def matrices(key, left, right):
        raw = reader.tensor(
            f"{api.loader.PREFIX}{i}.mlp.experts.{key}", left.shape, torch.bfloat16
        )
        ref = raw.clone().to(left.low.device)
        row["original"].append(wiki_trace.digest(ref, slab))
        pair = [api.kernels.unpack(v) for v in (left, right)]
        for j, values in enumerate(pair):
            row["decoded"][j].append(wiki_trace.digest(values, slab))
        return [ref, *pair]

    up = matrices("gate_up_proj", w3.up, p4.up)
    down = matrices("down_proj", w3.down, p4.down)
    if channels:
        row["channels"] = [
            [plan.row_score(group[0], x) for x in group[1:]] for group in (up, down)
        ]
    losses = []
    for offset in range(0, 256, 8):
        sl = slice(offset, offset + 8)
        losses.append(
            proxy.distortions([v[sl] for v in up], [v[sl] for v in down], prior[sl])
        )
    row["scores"] = proxy.integers(torch.cat(losses), plan.SCALE)
    return row


def select(api, root, private, hashes, *, channels=False):
    """No examples, labels or activation traces enter the selection."""
    paths = [private / (k + ".safetensors") for k in ("ring-mid", "microscale")]
    for path, expected in zip(paths, hashes, strict=True):
        study.equal(study.file_hash(path), expected, "Calibration-free source file")
    models = [api.load_cache(root, path) for path in paths]
    reader = api.loader._Shards(root)
    slab = torch.empty(8 * 2**20, dtype=torch.uint8, device="cpu")
    rows = []
    for i, (a, b) in enumerate(
        zip(*(m.model.language_model.layers for m in models), strict=True)
    ):
        rows.append(scores(api, reader, i, a, b, slab, channels=channels))
        if (i + 1) % 5 == 0:
            print(i + 1, "layers", flush=True)
    costs = [[sum(v) for v in zip(*item["scores"], strict=True)] for item in rows]
    policies = plan.plans(costs)
    if channels:
        policies.update(plan.channel_plans(rows))
    for p, stats in policies.items():
        print(p, stats["model_bpw"], stats["mask"], flush=True)
    return {"rows": rows, "plans": policies, "scale": plan.SCALE, "limit": plan.LIMIT}


def convert(api, root, path, layout, *, assemble=None):
    if path.exists() or not path.parent.is_dir():
        raise ValueError("Choose an empty private cache path")
    torch.cuda.reset_peak_memory_stats()
    bits = plan.widths(layout["mask"])
    if assemble is None:
        model, elapsed = audit.clock(lambda: api.load_microscale(root, bits=bits))
    else:
        model, elapsed = audit.clock(lambda: assemble(api, root, bits))
    data = {
        "convert_s": elapsed,
        "peak": torch.cuda.max_memory_allocated(),
        "model_bytes": sum(v.nbytes for v in model.state_dict().values()),
        "bits": [w.bits for w in audit.matrices(model)],
        "matrices": [w.nbytes for w in audit.matrices(model)],
        "tables": sum(
            v.nbytes
            for v in api.microscale.tables(
                torch.device("cuda", torch.cuda.current_device())
            )
        ),
    }
    print("converted", elapsed, data["model_bytes"], flush=True)
    data["before"] = audit.decoded(api, model, independent=True)
    _, data["save_s"] = audit.clock(lambda: api.save_cache(model, path))
    del model
    accelerated.release()
    data["cache"] = study.file_hash(path)
    data["file_bytes"] = path.stat().st_size
    data["non_expert"] = micro_run.non_experts(path)
    model, data["load_s"] = audit.clock(lambda: api.load_cache(root, path))
    data["after"] = audit.decoded(api, model, independent=False)
    return data


def evaluate(a, api, rust, att, rms, w, t, refs, *, sources=check.SOURCES):
    study.equal(study.file_hash(a.path), t["cache"], "Portable cache")
    model = api.load_cache(a.root, a.path)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    if a.mode == "classic":
        return micro_run.classic(a, api, att, rms, model, tok)
    c = ev.read(a.folder / "classic.json")
    check.classic(c, refs, w, t, a.profile, git=True, sources=sources)
    result = micro_run.evaluate(
        a, api, att, rms, rust, model, tok, c, refs["original"], profile=a.profile
    )
    w3 = importlib.import_module(api.__name__ + ".w3")
    result["restored"] = audit.matrix_digests(
        audit.matrices(model),
        lambda v: (api.microscale if v.bits == 4 else w3).audit_weights(v),
    )
    return result


@torch.inference_mode()
def run(a):
    r.setup()
    ev.check(
        (a.mode == "weights") == (a.profile is None), "Use a profile only after fitting"
    )
    ev.check(
        not a.channels or a.mode == "weights",
        "Use --channels only when scoring weights",
    )
    a.folder = a.out if a.profile is None else a.out / a.profile
    dst = a.folder / (a.mode + ".json")
    ev.check(not dst.exists(), "Use a fresh result path")
    refs = check.references(a.inputs, True)
    data = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    data.update(
        profile=a.profile or "weights",
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    api, rust, att, rms = [
        kernels.get_local_kernel(p / "build") for p in search_check.BUILDS
    ]
    if a.mode == "weights":
        left, right = refs["w3"], refs["p4"]
        chosen, data["seconds"] = audit.clock(
            lambda: select(
                api,
                a.root,
                a.private,
                (left["cache"], right["cache"]),
                channels=a.channels,
            )
        )
        data.update(
            chosen,
            non_expert=right["non_expert"],
            sources_w3_p4=[left["verified"], right["verified"]],
        )
    else:
        w = ev.read(a.out / "weights.json")
        policies = check.weights(w, refs, git=True)
        data["weights"] = w["verified"]
        a.path = a.private / (a.profile + ".safetensors")
        if a.mode == "target":
            data.update(convert(api, a.root, a.path, policies[a.profile]))
        else:
            t = ev.read(a.folder / "target.json")
            check.target(t, refs, w, a.profile, git=True)
            data["target"] = t["verified"]
            data.update(evaluate(a, api, rust, att, rms, w, t, refs))
    data["verified"] = ev.fingerprint(data)
    trial = dst.with_suffix(".pending")
    r.save(trial, data)
    if a.mode == "weights":
        check.weights(data, refs, git=True)
    elif a.mode == "target":
        check.target(data, refs, w, a.profile, git=True)
    elif a.mode == "classic":
        check.classic(data, refs, w, t, a.profile, git=True)
    else:
        c = ev.read(a.folder / "classic.json")
        check.answers(data, refs, w, t, c, a.profile, git=True)
    trial.replace(dst)
    print("verified", data["profile"], a.mode, data["verified"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "private", "out"):
        parser.add_argument(n, type=Path)
    parser.add_argument("mode", choices=("weights", "target", "classic", "answers"))
    parser.add_argument("profile", choices=(*check.PROFILES, "channel4"), nargs="?")
    parser.add_argument("--inputs", type=Path, default=check.OUT.parent)
    parser.add_argument("--channels", action="store_true")
    run(parser.parse_args())
