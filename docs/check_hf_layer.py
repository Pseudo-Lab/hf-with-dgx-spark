"""Rehearse the RMSNormGated Hub mapping on an offline, unmodified Qwen4.

No publication or remote code download. Use python -IB with --model and
--out on GB10, or python -BES with no options to audit the public record.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_hf_snapshot as hub

require = hub.require
NAME = "gb10-rmsnorm-gated"
KEY = "RMSNormGated"
LAYER = KEY + "GB10"
DEST = HERE.parent / "reports/qwen4-gb10/gb10-01/hf-mapping.json"
CACHE = {
    "conv": 32,
    "recurrent": 30,
    "length": 30,
    "keys": 10,
    "values": 10,
    "groups": 10,
    "tail": 10,
}
MODES = ("original", "version", "revision")


SOURCES = (
    "gb10-qwen4-lowbit/verify_example.py",
    "gb10-qwen4-lowbit/record.py",
    "gb10-qwen4-lowbit/accuracy.py",
    "gb10-rmsnorm-gated/quality.py",
    "gb10-rmsnorm-gated/check_qwen4.py",
    "gb10-rmsnorm-gated/benchmark_model.py",
    "gb10-rmsnorm-gated/torch-ext/gb10_rmsnorm_gated/layers.py",
    "gb10-rmsnorm-gated/torch-ext/gb10_rmsnorm_gated/single.py",
    "gb10-rmsnorm-gated/torch-ext/gb10_rmsnorm_gated/op.py",
)


def sources(root, commit=None):
    def get(path):
        if commit is None:
            return (root / path).read_bytes()
        require(re.fullmatch("[0-9a-f]{40}", commit), "Invalid commit")
        return subprocess.check_output(
            ["git", "show", f"{commit}:kernels/{path}"], cwd=root
        )

    return {path: hashlib.sha256(get(path)).hexdigest() for path in SOURCES}


def stamp(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def check(data, card):
    require(
        data["verified"] == stamp({k: v for k, v in data.items() if k != "verified"}),
        "Changed evidence",
    )
    require(
        data["repo"] == f"{hub.ORG}/{NAME}"
        and data["layer"] == LAYER
        and data["key"] == KEY
        and data["version"] == 1
        and data["kernels"] == "0.19.1"
        and data["revision"] == "c93e56b88723044caa5fb44d752795e41f7a0cc8"
        and data["model"] == "Qwen/Qwen4-35B-A3B"
        and data["gpu"] == "NVIDIA GB10"
        and data["layers"] == 40
        and data["gates"] == 30
        and re.fullmatch("[0-9a-f]{40}", data["build"])
        and set(data["runs"]) == set(MODES)
        and set(data["sources"]) == set(SOURCES)
        and all(re.fullmatch("[0-9a-f]{64}", v) for v in data["sources"].values()),
        "Wrong model, package or scope",
    )
    original = data["runs"]["original"]["trace"]
    hidden = (len(card.CARD_INPUT) + card.LIMIT - 1) * 4096 * data["gates"]
    require(
        (original["ids"], original["logits"]) == card.EXPECTED
        and original["tokens"] == card.LIMIT
        and original["logits_count"] == card.LIMIT * 248320
        and original["hidden_count"] == hidden
        and original["calls"] == data["gates"] * card.LIMIT
        and re.fullmatch("[0-9a-f]{64}", original["hidden"])
        and re.fullmatch("[0-9a-f]{64}", original["scores"]),
        "Different original generation or gated norm coverage",
    )
    cache = original["cache"]
    require(
        cache.keys() == CACHE.keys()
        and all(
            cache[k]["tensors"] == n
            and type(cache[k]["elements"]) is int
            and cache[k]["elements"] > 0
            and re.fullmatch("[0-9a-f]{64}", cache[k]["sha256"])
            for k, n in CACHE.items()
        ),
        "Incomplete cache",
    )
    for mode in MODES:
        row = data["runs"][mode]
        require(
            row["trace"] == original,
            "Changed layer outputs, logits, scores, IDs or cache",
        )
        require(
            row["launches"] == (0 if mode == "original" else original["calls"])
            and row["reference_calls"] == 0
            and row["mapped"] == (0 if mode == "original" else 30),
            "Wrong dispatch or fallback",
        )
    return original


@contextmanager
def mapping(norms, repo, package):
    """Restore instance overrides as well as the temporary mapping."""
    import kernels

    old = [
        (mod, {k: vars(mod)[k] for k in ("forward", "_kernel_repo") if k in vars(mod)})
        for mod in norms
    ]
    require(not any(saved for _, saved in old), "Expected unmodified norm instances")
    try:
        with kernels.use_kernel_mapping({KEY: {"cuda": repo}}):
            for norm in norms:
                kernels.kernelize(norm, mode=kernels.Mode.INFERENCE, use_fallback=False)
                require(
                    norm.forward.__func__ is getattr(package.layers, LAYER).forward,
                    "Did not select the GB10 implementation",
                )
        yield
    finally:
        for norm, saved in old:
            for name in ("forward", "_kernel_repo"):
                vars(norm).pop(name, None)
            vars(norm).update(saved)


def trace(model, norms, record, card, torch):
    from transformers import BatchEncoding

    values = []

    def observe(mod, args, out):
        require(
            mod is norms[len(values) % len(norms)] and out.dtype == torch.bfloat16,
            "Unexpected layer order or dtype",
        )
        values.append(out.detach().contiguous().view(-1).clone())

    prompt = BatchEncoding(
        {"input_ids": torch.tensor([card.CARD_INPUT], device="cuda", dtype=torch.long)}
    )
    with ExitStack() as stack:
        for norm in norms:
            handle = norm.register_forward_hook(observe)
            stack.callback(handle.remove)
        ids, logits, scores, cache = record.native(
            model, prompt, card.LIMIT, inspect=True
        )
    require(
        torch.isfinite(logits).all() and logits.argmax(dim=-1).tolist() == ids,
        "Bad raw generation",
    )
    hashes = card.fingerprints(ids, logits.cpu())
    hidden = torch.cat(values)

    def raw(x):
        return hashlib.sha256(
            x.contiguous().view(torch.uint8).cpu().numpy()
        ).hexdigest()

    return {
        "calls": len(values),
        "tokens": len(ids),
        "logits_count": logits.numel(),
        "hidden_count": hidden.numel(),
        "hidden": raw(hidden),
        "ids": hashes[0],
        "logits": hashes[1],
        "scores": raw(scores),
        "cache": record.cache_stamp(
            record.cached(cache), len(card.CARD_INPUT) + len(ids) - 1
        ),
    }


def evaluate(model_root, staged, card):
    import record
    import torch

    import kernels

    record.setup()
    repo, snapshot, _ = staged[NAME]
    model = record.b.load_model(model_root)
    layers = model.model.language_model.layers
    norms = [m.linear_attn.norm for m in layers if hasattr(m, "linear_attn")]
    require(len(layers) == 40 and len(norms) == 30, "Different architecture")
    data = {
        "repo": repo,
        "build": snapshot.name,
        "sources": sources(Path(card.__file__).resolve().parents[1]),
        "version": 1,
        "key": KEY,
        "layer": LAYER,
        "model": record.b.MODEL,
        "revision": record.b.REVISION,
        "kernels": kernels.__version__,
        "gpu": torch.cuda.get_device_name(),
        "layers": len(layers),
        "gates": len(norms),
        "runs": {},
    }
    old = [n.forward for n in norms]
    with torch.inference_mode():
        data["runs"]["original"] = {
            "trace": trace(model, norms, record, card, torch),
            "mapped": 0,
            "launches": 0,
            "reference_calls": 0,
        }
        for mode, selector in [
            ("version", {"version": 1}),
            ("revision", {"revision": snapshot.name}),
        ]:
            kernel = kernels.get_kernel(repo, **selector, trust_remote_code=[repo])
            require(
                Path(kernel.__file__).resolve()
                == snapshot / "build" / hub.VARIANT / "__init__.py",
                "Unexpected binary source",
            )
            implementation = kernels.LayerRepository(
                repo, **selector, layer_name=LAYER, trust_remote_code=[repo]
            )
            api = kernel.single
            require(
                api._plan(norms[0].weight.device) is not None,
                "GB10 specialization unavailable",
            )
            calls = 0
            launch = api._launch

            def count(*args, _fn=launch):
                nonlocal calls
                calls += 1
                return _fn(*args)

            def reject(*_args, **_kwargs):
                raise RuntimeError("Unexpected per-call eager execution")

            with (
                mapping(norms, implementation, kernel),
                patch.object(api, "_reference", reject),
                patch.object(api, "_launch", count),
            ):
                result = trace(model, norms, record, card, torch)
            require(old == [n.forward for n in norms], "Mapping leaked")
            data["runs"][mode] = {
                "trace": result,
                "mapped": len(norms),
                "launches": calls,
                "reference_calls": 0,
            }
            print(mode, calls, "launches", flush=True)
    data["verified"] = stamp(data)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--record", type=Path, default=DEST)
    p.add_argument("--packages", type=Path, default=hub.PACKAGES)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(a.packages.resolve() / "gb10-qwen4-lowbit"))
    import verify_example as card

    if a.model:
        require(
            a.out and not a.out.exists() and a.model.is_dir(),
            "Expected a local model and a fresh output",
        )
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp).resolve() / "hub"
            staged = hub.stage(a.packages.resolve(), cache)
            hub.offline(tmp, cache)
            data = evaluate(a.model, staged, card)
            check(data, card)
        with a.out.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        require(a.out is None, "Use --out only with --model")
        data = json.loads(a.record.read_text())
    result = check(data, card)
    if a.git:
        require(
            sources(a.packages.resolve(), data["build"]) == data["sources"],
            "Mismatched sources",
        )
    print(
        "Version and revision agree with Transformers:",
        result["tokens"],
        "IDs,",
        result["logits_count"],
        "logits,",
        result["hidden_count"],
        "gated outputs",
    )


if __name__ == "__main__":
    main()
