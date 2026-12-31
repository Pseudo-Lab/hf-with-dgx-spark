"""Prepare a local integration with the pinned upstream RMSNorm package.

Only write to a new staging directory. No checkout, network or upload here.
"""

import argparse
import shutil
import subprocess
from pathlib import Path

UPSTREAM = "0c12668032a049c4173191dda42161643c8e505c"
FILES = (
    "Cargo.toml",
    "Cargo.lock",
    "rust-git-hashes.json",
    "build.toml",
    "src",
    "tvm-ffi-ext",
    "tests",
)
HERE = Path(__file__).resolve().parent


def require(cond, message):
    if not cond:
        raise RuntimeError(message)


def one(text, old, new):
    require(text.count(old) == 1, "Unexpected source context for " + old[:32])
    return text.replace(old, new)


def migrate(text):
    text = one(text, 'language = "rust-cuda"', 'language = "rust-cuda-oxide"')
    text = one(text, "depends = []\n", "")
    return one(
        text,
        'cargo-manifest = "Cargo.toml"',
        'cargo-manifest = "Cargo.toml"\ncuda-capabilities = ["12.1"]',
    )


def add_kernel(src, path):
    content = (src / "src/lib.rs").read_text()
    # Keep a single cuda_module: all kernels must be in the module passed
    # to kernels_cuda::load for this library, with one shared fatbin.
    device, host = content.split("\n}\n\nfn norm_gated(")
    imports, core = device.split(
        "    use cuda_device::{DisjointSlice, kernel, thread};\n"
    )
    imports = imports.split("mod kernels {\n")[1]
    core = one(core, "pub fn norm(", "pub fn rms_norm_gated_gb10(")
    p = path / "src/device.rs"
    text = p.read_text().rstrip()
    require(text.endswith("\n}"), "Expected one device module")
    p.write_text(
        text[:-1]
        + "\n    // GB10 inference only. See gated_gb10.py.\n"
        + imports
        + core
        + "\n}\n"
    )
    p = path / "src/ops.rs"
    host = "fn norm_gated(" + one(
        host, "kernels_cuda_oxide::load(", "kernels_cuda::load("
    )
    host = one(host, ".norm(&gpu.stream", ".rms_norm_gated_gb10(&gpu.stream")
    p.write_text(p.read_text().rstrip() + "\n\n" + host)

    folder = path / "tvm-ffi-ext/rmsnorm"
    shutil.copyfile(
        src / "tvm-ffi-ext/krew_oxide_gated/__init__.py", folder / "gated_gb10.py"
    )
    p = folder / "__init__.py"
    p.write_text(
        p.read_text().rstrip()
        + """

    from .gated_gb10 import prepare as prepare_gated_gb10, rms_norm_gated_gb10

    __all__ += ["prepare_gated_gb10", "rms_norm_gated_gb10"]
"""
    )
    p = folder / "layers.py"
    p.write_text(
        p.read_text().rstrip()
        + """


class RMSNormGatedGB10(nn.Module):
    \"\"\"Qwen4 sigmoid gate, BF16 width 128. Inference on the pinned GB10 only.\"\"\"

    has_backward = False
    can_torch_compile = False

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        from .gated_gb10 import rms_norm_gated_gb10

        return rms_norm_gated_gb10(
            hidden_states, gate, self.weight, self.variance_epsilon, self.activation
        )
"""
    )


def prepare(upstream, output, *, base=False, src=HERE):
    # Select only regular files tracked at the reviewed revision. Local
    # ignored files or edits must not enter a GPU extension or its tests.
    def git(*cmd):
        return subprocess.check_output(
            ["git", "--no-replace-objects", *cmd], cwd=upstream
        )

    roots = ["rmsnorm/" + name for name in FILES]
    files = git("ls-tree", "-rz", UPSTREAM, "--", *roots)
    output.mkdir()
    for entry in files.split(b"\0"):
        if not entry:
            continue
        spec, raw = entry.split(b"\t", 1)
        mode, kind, digest = spec.decode().split()
        name = Path(raw.decode()).relative_to("rmsnorm")
        require(
            mode in ("100644", "100755")
            and kind == "blob"
            and ".." not in name.parts
            and name.parts[0] in FILES,
            "Unexpected input",
        )
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(git("cat-file", "blob", digest))
    require({p.name for p in output.iterdir()} == set(FILES), "Missing pinned files")
    p = output / "build.toml"
    p.write_text(migrate(p.read_text()))
    if not base:
        add_kernel(src, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", action="store_true")
    args = parser.parse_args()
    prepare(args.upstream, args.output, base=args.base)
