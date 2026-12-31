"""Run the reviewed RMSNorm preview with just Torch, kernels and their dependencies.

Run with the GB10 project Python. This reuses installed distributions and
does not install or download anything. The child uses no site directory.
"""

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_hf_snapshot as snap
from check_krew_release import preview

NAME = "gb10-rmsnorm-gated"


def expose_dependencies(folder):
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    seen = set()
    pending = ["torch", "kernels"]
    while pending:
        name = canonicalize_name(pending.pop())
        if name in seen:
            continue
        seen.add(name)
        dist = distribution(name)
        for file in dist.files or ():
            root = file.parts[0]
            if root in (".", "..", "bin", "__pycache__") or root.endswith(".pth"):
                continue
            src = dist.locate_file(root)
            dest = folder / root
            if src.exists() and not dest.exists():
                dest.symlink_to(src, target_is_directory=src.is_dir())
        for raw in dist.requires or ():
            req = Requirement(raw)
            if req.marker is None or req.marker.evaluate({"extra": ""}):
                pending.append(req.name)


def run(packages, revision):
    for name in ("transformers", "safetensors", "tokenizers", "numpy", "pyarrow"):
        snap.require(importlib.util.find_spec(name) is None, f"Unexpected {name}")
    repo, refs = preview(packages / NAME, revision)
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp) / "hub"
        snap.offline(tmp, cache)
        target = (
            cache / ("kernels--" + repo.replace("/", "--")) / "snapshots" / revision
        )
        for key, data in refs["v1"].items():
            file = target / key
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)

        import torch

        from kernels import get_kernel

        with torch.inference_mode():
            kernel = get_kernel(repo, revision=revision, trust_remote_code=[repo])
            snap.require(
                Path(kernel.__file__).resolve().is_relative_to(target), "Wrong build"
            )
            torch.manual_seed(42)
            device = torch.device("cuda", torch.cuda.current_device())
            api = kernel.single
            snap.require(api._plan(device) is not None, "No GB10 specialization")
            with (
                patch.object(api, "_reference", side_effect=AssertionError("Fallback")),
                patch.object(api, "_launch", wraps=api._launch) as calls,
            ):
                count = 0
                for tokens in (1, 49, 256, 847):
                    x = torch.randn(
                        tokens * 32, 128, device=device, dtype=torch.bfloat16
                    )
                    gate, w = torch.randn_like(x), torch.randn_like(x[0])
                    y = kernel.rms_norm_gated_gb10(x, gate, w)
                    z = x.float()
                    norm = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)
                    ref = (w * norm.to(x.dtype) * gate.float().sigmoid()).to(x.dtype)
                    snap.require(
                        y.dtype == ref.dtype
                        and torch.equal(y.view(torch.int16), ref.view(torch.int16)),
                        f"BF16 mismatch at {tokens} tokens",
                    )
                    count += y.numel()
                snap.require(calls.call_count == 4, "Wrong launch count")
                print(f"4 launches, {count} BF16 values matched")


if __name__ == "__main__":
    if sys.flags.no_site:
        deps, packages, revision = sys.argv[1:]
        sys.path.insert(0, deps)
        run(Path(packages), revision)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--packages", type=Path, default=snap.PACKAGES)
        parser.add_argument("--revision", required=True)
        args = parser.parse_args()
        with tempfile.TemporaryDirectory() as tmp:
            expose_dependencies(Path(tmp))
            subprocess.run(
                [sys.executable, "-IBS", __file__, tmp, args.packages, args.revision],
                check=True,
            )
