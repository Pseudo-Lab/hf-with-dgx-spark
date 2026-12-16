"""One full Qwen4 experiment. Never run two instances on the same GB10."""

import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accuracy
import budgets
import plans
import record as r
import verify_weights
from plans import EXACT, MIXED, UNIFORM, layout

ATTENTION = r.HERE.parent / "gb10-qwen4-attention"
# Only the shared setup lives in the sibling package. Leaving its path
# first also shadows this directory's summarize.py and long_context.py.
sys.path.insert(0, str(ATTENTION))
try:
    import experiment
finally:
    sys.path.remove(str(ATTENTION))


def equal(actual, expected, section):
    if actual == expected:
        return
    if (
        isinstance(actual, dict)
        and isinstance(expected, dict)
        and actual.keys() == expected.keys()
    ):
        for key in actual:
            equal(actual[key], expected[key], f"{section}.{key}")
    if (
        isinstance(actual, list)
        and isinstance(expected, list)
        and len(actual) == len(expected)
    ):
        for i, (a, e) in enumerate(zip(actual, expected)):
            equal(a, e, f"{section}[{i}]")
    raise RuntimeError(
        f"Mismatch at {section}: {str(actual)[:96]} vs {str(expected)[:96]}"
    )


def signature(section):
    return hashlib.sha256(
        json.dumps(section, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def paired(data, reference):
    audit = {}
    for key in ("traces", "quality", "wiki"):
        audit[key] = signature(reference[key])
        equal(data[key], reference[key], key)
    return audit


def environment(api):
    files = [
        __file__,
        r.__file__,
        accuracy.__file__,
        budgets.__file__,
        plans.__file__,
        verify_weights.__file__,
        experiment.__file__,
        r.q.__file__,
        r.b.__file__,
    ]
    data = r.environment([Path(f) for f in files])
    data["build"] = {
        path.name: experiment.check_build(path) for path in [r.HERE, ATTENTION]
    }
    if api.loader.PARAMETERS != budgets.PARAMETERS or api.loader.ROWS != budgets.ROWS:
        raise RuntimeError("Incompatible checkpoint layout")
    return data


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def strip_h16(api, root, files, private, data):
    """Reuse the exact expert bases, dense layers and PLE from a verified run."""
    path = private / "parity-h16.safetensors"
    paired_run = json.loads((files / "parity-h16.json").read_text())
    equal(paired_run["options"], layout("parity-h16", files)[0], "conversion")
    if paired_run["profile"] != "parity-h16" or not paired_run.get("verified"):
        raise ValueError("Verify the coded model before removing its residuals")
    digest = file_hash(path)
    equal(digest, paired_run["cache"]["sha256"], "paired file")
    model = api.load_cache(root, path)
    layers = model.model.language_model.layers
    if len(layers) != 40:
        raise ValueError("Incomplete parity control")
    removed = 0
    for layer in layers:
        ex = layer.mlp.experts
        for name in ("up", "down"):
            w = getattr(ex, name)
            if w.scheme != "h16" or w.bits != 3 or not w.base.cyclic:
                raise ValueError("Unexpected expert data")
            removed += w.code.nbytes
            setattr(ex, name, w.base)
        ex._storage = ex._signature()
    equal(removed, 12 * budgets.EXPERTS // 128, "removed parity data")
    data["stripped"] = {"source": digest, "bytes": removed}
    return model


def _packed(api, root, profile, files, private, data, cache, *, from_h16=False):
    options, budget = layout(profile, files)
    data.update(options=options, storage=budget)
    if from_h16:
        if profile != "ring-mid" or not cache:
            raise ValueError("Use --from-h16 only with ring-mid and --cache")
        model = strip_h16(api, root, files, private, data)
    else:
        model = api.load_quantized(root, **options)
    if cache:
        path = private / (profile + ".safetensors")
        t = r.clock()
        api.save_cache(model, path)
        save = (r.clock() - t) / 1e9
        del model
        gc.collect()
        torch.cuda.empty_cache()
        t = r.clock()
        model = api.load_cache(root, path)
        data["cache"] = {
            "bytes": path.stat().st_size,
            "save_s": save,
            "reload_s": (r.clock() - t) / 1e9,
        }
        if profile in plans.CORRECTION:
            data["cache"]["sha256"] = file_hash(path)
    return model


def load(api, root, profile, files, private, data, cache, *, from_h16=False):
    t = r.clock()
    if profile == "bf16-graph":
        model = r.b.load_model(root)
    elif profile in ("lossless", "lossless-plus"):
        model = api.load_lossless(
            root, dense="extended" if profile == "lossless-plus" else "all"
        )
    else:
        model = _packed(
            api, root, profile, files, private, data, cache, from_h16=from_h16
        )
    if profile not in ("bf16-graph", "lossless"):
        api.interleave_(model)
    torch.cuda.empty_cache()
    data.update(
        load_s=(r.clock() - t) / 1e9,
        model_bytes=sum(x.nbytes for x in model.state_dict().values()),
        load_peak=torch.cuda.max_memory_allocated(),
    )
    if "storage" in data:
        equal(
            data["model_bytes"],
            data["storage"]["model_bytes"] + 280,
            "state_dict bytes",
        )
    if profile in ("lossless", "lossless-plus"):
        modules = [w for w in model.modules() if isinstance(w, api.lossless.Verbatim)]
        data["encoding"] = {
            "values": sum(w.low.numel() for w in modules),
            "literal_values": sum(w.literals.numel() for w in modules),
            "bytes": sum(w.nbytes for w in modules),
        }
    print("loaded", profile, data["load_s"], data["model_bytes"], flush=True)
    return model


@torch.inference_mode()
def candidate(api, attn, model, tok, controls, data, output, private, repeats):
    options = {}
    if data["profile"] not in ("bf16-graph", "lossless"):
        rms = experiment.RMS
        data["build"][rms.name] = experiment.check_build(rms)
        options = {"rms": kernels.get_local_kernel(rms / "build"), "router": True}
        data["interleaved"] = sum(
            getattr(module, "lane_words", False) for module in model.modules()
        )
    start = r.clock()
    with api.decoder(model, attn, **options) as runner:
        data["capture_s"] = (r.clock() - start) / 1e9
        print("captured", data["capture_s"], flush=True)
        data["traces"] = r.runner_stamp(runner, tok)
        r.save(output, data)
        if data["profile"] in EXACT:
            equal(data["traces"], controls["traces"], "traces")

        def generate(x, n, f):
            return r.stream_runner(runner, x, n, f)

        data["timing"] = r.timings(tok, generate, data["traces"], repeats)
        if data["profile"] not in EXACT:
            data["forced"] = r.timings(
                tok,
                generate,
                data["traces"],
                repeats,
                replay=controls["traces"],
                counts=(128,),
            )
        r.save(output, data)
        data["quality"] = r.runner_quality(runner, tok)
        r.save(output, data)
        if data["profile"] in EXACT:
            equal(data["quality"], controls["quality"], "quality")
        torch.cuda.empty_cache()
        data["wiki"] = accuracy.wikitext(model, tok, private / "wiki")
        print("wiki", accuracy.distribution(data["wiki"]["blocks"]), flush=True)
        r.save(output, data)


@torch.inference_mode()
def reconstructed(model, tok, private, data):
    native = {"traces": r.native_stamp(model, tok)}
    equal(data["traces"], native["traces"], "traces")
    print("native traces exact", flush=True)
    native["quality"] = accuracy.run_quality(tok, lambda x, n: r.native(model, x, n))
    equal(data["quality"], native["quality"], "quality")
    torch.cuda.empty_cache()
    native["wiki"] = accuracy.wikitext(model, tok, private / "wiki")
    return native


def measure(root, profile, files, private, *, repeats, cache, from_h16=False):
    if from_h16 and (not cache or profile != "ring-mid"):
        raise ValueError("Use --from-h16 only with ring-mid and --cache")
    if repeats < 1 or (cache and profile in EXACT):
        raise ValueError("Check repeats and cache mode")
    r.setup()
    output = files / (profile + ".json")
    controls = json.loads((files / "reference.json").read_text())
    if len(controls["wiki"]["blocks"]) != 146:
        raise RuntimeError("Finish the baseline first")
    experiment.check_build(r.HERE)
    api = kernels.get_local_kernel(r.HERE / "build")
    attn = experiment.kernel()
    data = environment(api)
    equal(
        {k: v for k, v in data.items() if k in controls and k != "sources"},
        {k: controls[k] for k in data if k in controls and k != "sources"},
        "environment",
    )
    data["profile"] = profile
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    model = load(api, root, profile, files, private, data, cache, from_h16=from_h16)
    candidate(api, attn, model, tok, controls, data, output, private, repeats)
    if profile != "bf16-graph":
        data["weights"] = verify_weights.verify(
            api, model, root, private, lossless=profile in EXACT
        )
        print("checked", data["weights"], flush=True)
        r.save(output, data)
    reference = (
        controls if profile in EXACT else reconstructed(model, tok, private, data)
    )
    data["reference"] = "original" if profile in EXACT else "eager-restored"
    data["verified"] = paired(data, reference)
    r.save(output, data)
    print("verified", profile, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("profile", choices=[*EXACT, *MIXED, *UNIFORM])
    parser.add_argument("files", type=Path)
    parser.add_argument("private", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument(
        "--from-h16",
        action="store_true",
        help="Make the ring-mid control by dropping only residuals from the verified private parity-h16 cache",
    )
    args = parser.parse_args()
    measure(
        args.root,
        args.profile,
        args.files,
        args.private,
        repeats=args.repeats,
        cache=args.cache,
        from_h16=args.from_h16,
    )
