"""Test the Spark CLI through four local Hugging Face snapshots, offline.

Each measurement needs a new process. Hub commits are simulated by local
kernel-builder provenance. This code does not contact or publish to the Hub.
The default audit requires only Python and the checked-in JSON files.
"""

import argparse
import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOW = ROOT / "kernels/gb10-qwen4-lowbit"
sys.path[:0] = [str(HERE), str(LOW)]
import check_hf_snapshot as hub
import spark_profile_check as spark
import summarize
from spark_profile_check import ev

OUT = ev.OUT.parent / "hf-spark"
PINS = {"bf16": "version", "w3-shared": "revision"}
ORDER = (
    "gb10-qwen4-lowbit",
    "gb10-qwen4-attention",
    "gb10-rmsnorm-gated",
    "gb10-binary-draft",
)
FILES = (
    HERE / "check_hf_snapshot.py",
    HERE / "check_hf_spark.py",
    LOW / "prefix_session.py",
    *(ROOT / "kernels" / k / "build.toml" for k in ORDER),
    *(
        ROOT / "kernels" / k / "torch-ext" / k.replace("-", "_") / "device.ptx"
        for k in ORDER
        if k != "gb10-rmsnorm-gated"
    ),
)


def files(rev=None):
    if rev is not None:
        ev.check(re.fullmatch("[0-9a-f]{40}", rev), "Expected full commit")
    return {
        p.relative_to(ROOT).as_posix(): summarize.historical(rev, p)
        if rev
        else hashlib.sha256(p.read_bytes()).hexdigest()
        for p in FILES
    }


def metadata(staged, revision):
    ev.check(set(staged) == set(ORDER), "All four local packages are required")
    sizes = {}
    for name in ORDER:
        repo, snapshot, count = staged[name]
        ev.check(
            repo == hub.ORG + "/" + name
            and snapshot.name == revision
            and type(count) is int
            and count >= 3,
            "Mixed snapshot",
        )
        sizes[name] = count
    return sizes


class Loader:
    def __init__(self, staged, pin, get_kernel):
        self.staged = staged
        self.pin = pin
        self.get = get_kernel
        self.calls = []
        ev.check(pin in PINS.values(), "Expected a tested version or revision")

    def __call__(self, name):
        ev.check(
            name in ORDER and name not in self.calls, "Unexpected or repeated package"
        )
        repo, snapshot, _ = self.staged[name]
        ev.check(
            repo == hub.ORG + "/" + name
            and re.fullmatch("[0-9a-f]{40}", snapshot.name),
            "Different repository or revision",
        )
        kwargs = (
            {"version": 1} if self.pin == "version" else {"revision": snapshot.name}
        )
        mod = self.get(repo, trust_remote_code=[repo], **kwargs)
        ev.check(
            Path(mod.__file__).resolve()
            == snapshot / "build" / hub.VARIANT / "__init__.py"
            and callable(getattr(mod, hub.NAMES[name], None)),
            "Loader did not use the staged module",
        )
        self.calls.append(name)
        return mod


def settings(d, mode, git):
    info = d["hub"]
    rev = d["build"][ORDER[0]]["kernel"]["commit"]
    ev.check(
        info["pin"] == PINS[mode]
        and info["namespace"] == hub.ORG
        and info["loaded"] == list(ORDER)
        and info["revision"] == rev
        and info["preflight"] is True
        and info["offline"] is True
        and set(info["counts"]) == set(ORDER)
        and all(type(n) is int and n >= 3 for n in info["counts"].values()),
        "Incomplete offline run",
    )
    ev.check(
        set(info["sources"]) == {p.relative_to(ROOT).as_posix() for p in FILES},
        "Missing snapshot source",
    )
    for value in info["sources"].values():
        ev.sha(value)
    if git:
        ev.check(info["sources"] == files(rev), "Different snapshot driver")
    return (d["build"], info["counts"], info["sources"])


def audit(folder, inputs, git):
    common = None
    for mode in PINS:
        d = ev.read(folder / (mode + ".json"))
        spark.audit(d, inputs, mode, git)
        got = settings(d, mode, git)
        if common is None:
            common = got
        ev.check(common == got, "Runs must use identical packages")
    print(sum(common[1].values()), "files,", len(ORDER), "packages")


def measure(a):
    mode = a.measure
    if "kernels" in sys.modules or "huggingface_hub" in sys.modules:
        raise RuntimeError("Run the offline measurement in a fresh process")
    ev.check(
        a.root and a.fixtures and ((a.cached is None) == (mode == "bf16")),
        "Choose checkpoint and fixture paths and supply the cache only for W3",
    )
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp).resolve() / "hub"
        hub.offline(tmp, cache)
        staged = hub.stage(hub.PACKAGES, cache)
        revision = staged[ORDER[0]][1].name
        counts = metadata(staged, revision)
        import spark_profile_cli as cli

        import kernels

        load = Loader(staged, PINS[mode], kernels.get_kernel)

        def trace(generate, round_id):
            ev.check(round_id is None, "Unexpected trial")
            generate.main(loader=load)
            return {
                "hub": {
                    "pin": PINS[mode],
                    "loaded": load.calls,
                    "namespace": hub.ORG,
                    "offline": os.environ.get("HF_HUB_OFFLINE") == "1",
                    "preflight": "--reuse-preflight" in sys.argv,
                    "revision": revision,
                    "counts": counts,
                    "sources": files(),
                }
            }

        cfg = SimpleNamespace(
            root=a.root,
            inputs=a.inputs,
            fixtures=a.fixtures,
            folder=a.folder,
            cached=a.cached,
            mode="bf16" if mode == "bf16" else "w3",
            linked_shared=mode == "w3-shared",
        )
        cli.run(cfg, extra=("--reuse-preflight",), trace=trace)
        settings(ev.read(a.folder / (mode + ".json")), mode, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--measure", choices=PINS)
    for key in ("root", "fixtures", "cached"):
        p.add_argument("--" + key, type=Path)
    args = p.parse_args()
    if args.measure:
        measure(args)
    else:
        audit(args.folder, args.inputs, args.git)
