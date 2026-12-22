"""Two checkpoint-free witnesses for BF16 conversion order in a Qwen4 gate."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from unittest.mock import patch

import evidence as ev
import fla_package

# The same input x consists of 64 ones followed by 64 twos. The cases below
# change one intermediate rounding at a time. Outputs are raw BF16 words.
CASES = (
    (0.640625, 0.0, (0x3E50, 0x3E50, 0x3E4F, 0x3E4F)),
    (0.5390625, 1.0, (0x3E80, 0x3E7F, 0x3E80, 0x3E7F)),
)
MODES = ("both", "norm_only", "weight_only", "late")


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def word(x):
    # Positive normal numbers only. Round ties to even at bit 16.
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    return (u + 0x7FFF + ((u >> 16) & 1)) >> 16


def bf(x):
    return struct.unpack("<f", struct.pack("<I", word(x) << 16))[0]


def scalar(weight, g):
    # All sums of the 128 squared inputs are exact in FP32 in any order.
    norm = f32(1 / math.sqrt(f32(2.5 + 1e-6)))
    gate = f32(1 / (1 + math.exp(-g)))
    values = (
        bf(bf(norm) * weight),
        f32(bf(norm) * weight),
        bf(norm * weight),
        f32(norm * weight),
    )
    return tuple(word(v * gate) for v in values)


def example(w, g, device, modules=None):
    import torch
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRMSNormGated,
    )

    def gate():
        m = (
            Qwen4MoeTextRMSNormGated(128, 1e-6, "sigmoid")
            .to(device=device, dtype=torch.bfloat16)
            .eval()
        )
        m.weight.fill_(w)
        return m

    with torch.inference_mode():
        m = gate()
        x = torch.ones(32, 128, dtype=torch.bfloat16, device=device)
        x[:, 64:] = 2
        z = torch.full_like(x, g)
        v = x.float()
        v = v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6)
        c = z.float().sigmoid()
        rounded = v.bfloat16().float() * m.weight.float()
        scaled = v * m.weight.float()
        values = (
            rounded.bfloat16().float(),
            rounded,
            scaled.bfloat16().float(),
            scaled,
        )
        out = {k: (a * c).bfloat16() for k, a in zip(MODES, values, strict=True)}
        out["transformers"] = m(x, z)
        if modules is not None:
            kernels, local, build = modules
            ev.check(
                local.single._plan(x.device) is not None, "Unsupported GB10 backend"
            )
            remote = kernels.LayerRepository(
                "kernels-community/fla", version=3, layer_name="FusedRMSNormGated"
            )
            ours = kernels.LocalLayerRepository(
                build.resolve(), layer_name="RMSNormGatedGB10"
            )
            for name, repo in (("fla", remote), ("krew", ours)):
                candidate = gate()
                old = candidate.forward
                with kernels.use_kernel_mapping({"RMSNormGated": {"cuda": repo}}):
                    kernels.kernelize(
                        candidate, mode=kernels.Mode.INFERENCE, use_fallback=False
                    )
                ev.check(candidate.forward != old, "No forward replacement")
                if name == "krew":
                    ev.check(
                        candidate.forward.__func__
                        is local.layers.RMSNormGatedGB10.forward,
                        "Wrong KREW layer",
                    )
                with patch.object(
                    local.single,
                    "_reference",
                    side_effect=RuntimeError("Unexpected fallback"),
                ):
                    out[name] = candidate(x, z)
        pairs = {}
        for name, a in out.items():
            ev.check(
                a.shape == x.shape and a.dtype == torch.bfloat16, "Wrong layer output"
            )
            u = a.view(torch.int16)
            ev.check(
                torch.equal(u[:, :64], u[:1, :1].expand(32, 64))
                and torch.equal(u[:, 64:], u[:1, 64:65].expand(32, 64)),
                "Nonuniform half-row",
            )
            pairs[name] = [int(u[0, 0]), int(u[0, 64])]
        return pairs


def check(results, gpu):
    for (w, g, expected), record in zip(CASES, results, strict=True):
        ev.check(scalar(w, g) == expected, "Scalar witness changed")
        raw = dict(zip(MODES, expected, strict=True))
        raw["transformers"] = raw["both"]
        if gpu:
            raw.update(krew=raw["both"], fla=raw["late"])
        ev.check(
            record == {k: [x, x + 128] for k, x in raw.items()}, "Unexpected BF16 word"
        )


def file_digest():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path(fla_package.__file__))
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--gpu", type=Path, metavar="PACKAGES")
    group.add_argument(
        "--verify",
        type=Path,
        nargs="?",
        const=ev.OUT.parent / "hf-fla/witness.json",
        metavar="RECORD",
    )
    p.add_argument(
        "--rms", type=Path, default=ev.HERE.parent / "gb10-rmsnorm-gated/build"
    )
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.verify:
        data = ev.read(a.verify)
        ev.check(
            data["pin"] == fla_package.PINS
            and data["sources"] == file_digest()
            and data["gpu"] == "NVIDIA GB10"
            and data["torch"] == "2.14.1+cu130"
            and data["transformers"] == "5.27.1"
            and data["kernels"] == "0.19.1",
            "Unexpected package or source",
        )
        check(data["results"], True)
    else:
        modules = None
        if a.gpu:
            fla_package.configure(a.gpu)
            import kernels

            mod = kernels.get_kernel("kernels-community/fla", version=3, backend="cuda")
            ev.check(
                Path(mod.__file__).samefile(a.gpu / "fla/build/torch-cuda/__init__.py"),
                "Unexpected FLA build",
            )
            modules = kernels, kernels.get_local_kernel(a.rms.resolve()), a.rms
        from importlib.metadata import version

        import torch

        results = [
            example(w, g, "cuda" if a.gpu else "cpu", modules) for w, g, _ in CASES
        ]
        check(results, bool(a.gpu))
        data = {
            "results": results,
            "torch": str(torch.__version__),
            "transformers": version("transformers"),
        }
        if a.gpu:
            data.update(
                gpu=torch.cuda.get_device_name(0),
                kernels=version("kernels"),
                pin=fla_package.PINS,
                sources=file_digest(),
            )
    raw = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if a.out:
        ev.check(a.gpu and not a.out.exists(), "Use a new output path for a GPU run")
        a.out.write_text(raw)
    print(raw, end="")


if __name__ == "__main__":
    main()
