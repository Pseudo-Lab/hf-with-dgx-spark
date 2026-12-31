"""Run one reviewed RMSNorm build per process in an isolated offline Hub cache."""

import argparse
import base64
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "docs"))

import check_hf_layer as layer

import community
from check_build import VARIANT, require

REPO = "kernels-community-rs/rmsnorm"
CONTROL = ROOT / "reports/qwen4-gb10/gb10-01/hf-mapping.json"
DEFAULT = CONTROL.with_name("community-rs")
FILES = {"__init__.py", "_ops.py", "functional.py", "layers.py", "torch_ops.py"}
SOURCES = (
    "community.py",
    "community_probe.py",
    "contract.py",
    "src/lib.rs",
    "tvm-ffi-ext/krew_oxide_gated/__init__.py",
    "../../docs/check_hf_layer.py",
    "../../docs/check_hf_snapshot.py",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def variant(folder):
    path = folder / "build" / VARIANT
    meta = json.loads((path / "metadata.json").read_text())
    library = meta["id"] + ".so"
    files = meta["digest"]["files"]
    gated = "gated_gb10.py" in files
    expected = FILES | {library} | ({"gated_gb10.py"} if gated else set())
    require(
        meta["name"] == "rmsnorm"
        and meta["version"] == 1
        and meta["backend"] == {"type": "cuda", "archs": ["12.1"]}
        and meta["build-layout"] == "files"
        and meta["digest"]["algorithm"] == "sha256"
        and re.fullmatch("_rmsnorm_cuda_[0-9a-f]{7}", meta["id"])
        and set(files) == expected
        and {f.name for f in path.iterdir()} == expected | {"metadata.json"},
        "Unexpected RMSNorm variant",
    )
    for name, stamp in files.items():
        src = path / name
        require(
            not src.is_symlink()
            and src.is_file()
            and base64.b64encode(bytes.fromhex(digest(src))).decode() == stamp,
            "Changed " + name,
        )
    if gated:
        require(
            digest(path / "gated_gb10.py")
            == digest(HERE / "tvm-ffi-ext/krew_oxide_gated/__init__.py"),
            "Wrong gate",
        )
    return path, gated, library


def stage(folder, tmp):
    path, added, lib = variant(folder)
    cache = Path(tmp).resolve() / "hub"
    layer.hub.offline(tmp, cache)
    # This revision exists only in the temporary cache. Both builds share
    # the module id, so never import the two binaries in a single process.
    rev = digest(path / "metadata.json")[:40]
    root = cache / ("kernels--" + REPO.replace("/", "--"))
    (root / "refs").mkdir(parents=True)
    (root / "refs" / "v1").write_text(rev)
    target = root / "snapshots" / rev / "build" / VARIANT
    target.mkdir(parents=True)
    for src in path.iterdir():
        (target / src.name).write_bytes(src.read_bytes())
    meta = {
        "upstream": community.UPSTREAM,
        "revision": rev,
        "gated": added,
        "library": digest(path / lib),
        "files": {f.name: digest(f) for f in sorted(path.iterdir())},
        "sources": {name: digest(HERE / name) for name in SOURCES},
    }
    return target, meta


def operator(mod, packages):
    import torch
    from kernels import get_local_kernel

    import contract

    torch.manual_seed(9102)
    samples = []
    changed = hasattr(mod, "rms_norm_gated_gb10")
    if changed:
        mod.prepare_gated_gb10()
    with torch.inference_mode():
        for n in contract.ROWS:
            x, g, w = contract.sample(n)
            want = contract.reference(x, g, w)
            result = mod.rms_norm(x, w, 1e-6, casting_mode="llama", in_place=False)
            composed = (result * g.float().sigmoid()).bfloat16()
            diff = composed.view(torch.int16) != want.view(torch.int16)
            if changed:
                contract.equal(mod.rms_norm_gated_gb10(x, g, w), want)

            def bits(t):
                return hashlib.sha256(
                    t.contiguous().view(torch.uint8).cpu().numpy()
                ).hexdigest()

            samples.append(
                {
                    "rows": n,
                    "input": layer.stamp([bits(t) for t in (x, g, w)]),
                    "ordinary": bits(composed),
                    "expected": bits(want),
                    "mismatches": int(diff.sum().item()),
                }
            )
    print("ordinary vs ordered", sum(x["mismatches"] for x in samples), flush=True)
    row = {"samples": samples}
    if changed:
        ctrl = get_local_kernel(packages / "gb10-rmsnorm-gated/build")
        api = SimpleNamespace(
            ops=mod.ops,
            prepare=mod.prepare_gated_gb10,
            rms_norm_gated_gb10=mod.rms_norm_gated_gb10,
        )
        checked = contract.run(ctrl, api, True)
        row.update(
            directed=checked["directed"],
            guards=checked["guards"],
            graphs=list(contract.ROWS),
        )
    return row


def model(root, packages, mod, meta):
    sys.path.insert(0, str(packages / "gb10-qwen4-lowbit"))
    import kernels
    import record
    import torch
    import verify_example as card

    record.setup()
    control = json.loads(CONTROL.read_text())
    layer.check(control, card)
    source = record.b.load_model(root)
    layers = source.model.language_model.layers
    norms = [m.linear_attn.norm for m in layers if hasattr(m, "linear_attn")]
    require(len(layers) == 40 and len(norms) == 30, "Wrong layers")
    old = [n.forward for n in norms]
    traces = {}
    with torch.inference_mode():
        truth = layer.trace(source, norms, record, card, torch)
        require(truth == control["runs"]["original"]["trace"], "Changed reference")
        mod.prepare_gated_gb10()
        for mode, kwargs in (
            ("version", {"version": 1}),
            ("revision", {"revision": meta["revision"]}),
        ):
            selected = kernels.LayerRepository(
                REPO, **kwargs, layer_name=layer.LAYER, trust_remote_code=[REPO]
            )
            namespace = mod.gated_gb10
            calls = 0

            def count(*args, _fn=namespace._launch):
                nonlocal calls
                calls += 1
                return _fn(*args)

            def reject():
                raise RuntimeError("Unexpected table initialization during inference")

            with (
                layer.mapping(norms, selected, mod),
                patch.object(namespace, "_launch", count),
                patch.object(namespace, "prepare", reject),
            ):
                actual = layer.trace(source, norms, record, card, torch)
            require(
                actual == truth
                and calls == truth["calls"]
                and old == [n.forward for n in norms],
                "Different gate, state, or dispatch",
            )
            traces[mode] = {"trace": actual, "calls": calls}
            print(mode, calls, "executions", flush=True)
    return {
        "original": truth,
        "mapped": traces,
        "model": record.b.MODEL,
        "model_revision": record.b.REVISION,
        "kernels": kernels.__version__,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
    }


def main(a):
    with tempfile.TemporaryDirectory() as tmp:
        target, data = stage(a.folder, tmp)
        import kernels

        mod = kernels.get_kernel(REPO, version=1, trust_remote_code=[REPO])
        require(
            Path(mod.__file__).resolve() == target / "__init__.py"
            and hasattr(mod, "prepare_gated_gb10") == data["gated"],
            "Wrong library",
        )
        if a.action == "tests":
            import pytest

            raise SystemExit(
                pytest.main(
                    [
                        "-q",
                        "--tb=short",
                        "-p",
                        "no:cacheprovider",
                        str(a.folder / "tests"),
                    ]
                )
            )
        require(a.out and not a.out.exists(), "Expected a fresh output path")
        if a.action == "model":
            require(a.model and data["gated"], "Select a local model and gate build")
            data["model"] = model(a.model, a.packages.resolve(), mod, data)
        else:
            data["operator"] = operator(mod, a.packages.resolve())
        data["verified"] = layer.stamp(data)
        with a.out.open("x") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("tests", "model", "operator"))
    p.add_argument("folder", type=Path)
    p.add_argument("--packages", type=Path, default=ROOT / "kernels")
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    main(p.parse_args())
