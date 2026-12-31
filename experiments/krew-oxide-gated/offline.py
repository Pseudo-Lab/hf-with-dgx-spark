"""Exercise a reviewed local TVM-FFI variant through an isolated Hub cache."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "docs"))

import check_hf_snapshot as snapshot

from check_build import VARIANT, metadata, require

REPO = "huggingface-KREW/krew-oxide-gated"


def run(folder, packages, tmp):
    variant = folder / "build" / VARIANT
    metadata(variant)
    cache = Path(tmp).resolve() / "hub"
    snapshot.offline(tmp, cache)
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
    ).strip()
    path = cache / ("kernels--" + REPO.replace("/", "--"))
    (path / "refs").mkdir(parents=True)
    (path / "refs/v1").write_text(rev)
    target = path / "snapshots" / rev / "build" / VARIANT
    target.mkdir(parents=True)
    for src in variant.iterdir():
        (target / src.name).write_bytes(src.read_bytes())
    metadata(target)

    from kernels import get_kernel, get_local_kernel

    import contract

    for lookup in ({"version": 1}, {"revision": rev}):
        op = get_kernel(REPO, trust_remote_code=[REPO], **lookup)
        require(
            Path(op.__file__).resolve() == target / "__init__.py", "Unexpected loader"
        )
        op.prepare()
    ctrl = get_local_kernel(packages / "gb10-rmsnorm-gated/build")
    contract.run(ctrl, op, True)
    print("Offline version and revision passed", rev)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--packages", type=Path, default=HERE.parents[1] / "kernels")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        run(args.directory, args.packages, tmp)
