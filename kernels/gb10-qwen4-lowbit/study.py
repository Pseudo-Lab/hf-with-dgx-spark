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
import record as r
import verify_weights

ATTENTION = r.HERE.parent / "gb10-qwen4-attention"
sys.path.insert(0, str(ATTENTION))
import experiment

EXACT = ("bf16-graph", "lossless")
# Layouts are selected from weights and capacity alone. gamma keeps the
# balanced allocation and quantizes dense paths without reusing freed bits.
MIXED = {
    "balanced": (True, 3, None),
    "experts_first": (False, 2, None),
    "delta": (True, 3, "delta"),
    "head": (True, 3, "head"),
    "fast": (True, 3, "all"),
    "fast_ple4": (True, 4, "all"),
    "gamma": (True, 3, "all"),
}
UNIFORM = {
    # expert width, group, compact, PLE width
    "rtn3": (3, 128, False, 3),
    "w3": (3, 128, False, 3),
    "compact3": (3, 64, True, 3),
    "w2": (2, 128, True, 2),
    "w2g32": (2, 32, True, 2),
    "w4": (4, 64, False, 4),
}


def layout(profile, files):
    if profile in MIXED:
        compact, ple, dense = MIXED[profile]
        group = 64
        scores = json.loads((files / "spectra.json").read_text())
        key = "balanced" if profile == "gamma" else profile
        plan = scores[key]["plan"]
        recomputed = budgets.mixed(scores["rows"], *MIXED[key])
        if recomputed != scores[key]:
            raise ValueError("The recorded mixed plan is inconsistent")
    else:
        bits, group, compact, ple = UNIFORM[profile]
        plan = [[bits, bits] for _ in range(40)]
        dense = None
    it, steps, starts = (0, 0, 1) if profile == "rtn3" else (3, 8, 4)
    options = {
        "bits": plan,
        "ple_bits": ple,
        "dense": dense,
        "compact": compact,
        "group": group,
        "iterations": it,
        "steps": steps,
        "starts": starts,
    }
    return options, budgets.storage(plan, group, compact, ple, dense)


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


def _packed(api, root, profile, files, private, data, cache):
    options, budget = layout(profile, files)
    data.update(options=options, storage=budget)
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
    return model


def load(api, root, profile, files, private, data, cache):
    t = r.clock()
    if profile == "bf16-graph":
        model = r.b.load_model(root)
    elif profile == "lossless":
        model = api.load_lossless(root)
    else:
        model = _packed(api, root, profile, files, private, data, cache)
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
    if profile == "lossless":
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
    start = r.clock()
    with api.decoder(model, attn) as runner:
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


def measure(root, profile, files, private, *, repeats, cache):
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
    model = load(api, root, profile, files, private, data, cache)
    candidate(api, attn, model, tok, controls, data, output, private, repeats)
    if profile != "bf16-graph":
        data["weights"] = verify_weights.verify(
            api, model, root, private, lossless=profile == "lossless"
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
    args = parser.parse_args()
    measure(
        args.root,
        args.profile,
        args.files,
        args.private,
        repeats=args.repeats,
        cache=args.cache,
    )
