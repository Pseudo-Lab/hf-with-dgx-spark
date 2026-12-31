"""Compare edition 6 Rust configuration diagnostics without building project code."""

import argparse
import collections
import json
import os
import subprocess
import tempfile
from pathlib import Path

PIN = "0c12668032a049c4173191dda42161643c8e505c"
PROJECTS = ("activation-rs", "rmsnorm", "flash-attn2-rs")
COMMANDS = ("check-config", "update-build", "create-pyproject")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cases(checkout):
    def read(name):
        return subprocess.check_output(
            ["git", "--no-replace-objects", "show", f"{PIN}:{name}/build.toml"],
            cwd=checkout,
            text=True,
        )

    for name in PROJECTS:
        source = read(name)
        label = 'language = "rust-cuda"'
        field = "depends = []\n"
        require(
            source.count(label) == 1 and source.count(field) == 1, "Changed manifest"
        )
        renamed = source.replace(label, 'language = "rust-cuda-oxide"')
        yield name + "/original", source, True, False, "rename"
        yield name + "/renamed", renamed, False, False, "omit"
        yield name + "/both", renamed.replace(field, ""), False, True, None
    yield "cutile", read("activation-cutile"), False, True, None
    cpu = (
        read("rmsnorm").replace('"cuda"', '"cpu"').replace('"rust-cuda"', '"rust-cpu"')
    )
    yield "cpu/earlier", cpu, True, False, "omit"
    yield "cpu/current", cpu.replace("depends = []\n", ""), False, True, None
    yield (
        "cpu/review",
        cpu.replace("depends = []", 'depends = ["torch"]'),
        True,
        False,
        "omit",
    )
    yield (
        "unrelated",
        cpu.replace('language = "rust-cpu"', 'language = "rust-cuda-custom"'),
        False,
        False,
        None,
    )
    yield "syntax", cpu + "\n[", False, False, None


def run(exe, cmd, text):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        config = root / "build.toml"
        config.write_text(text)
        env = dict(
            os.environ, HF_HOME=str(root / "hub"), HF_HUB_OFFLINE="1", NO_COLOR="1"
        )
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
            env.pop(key, None)
        result = subprocess.run(
            [exe, cmd, "."],
            cwd=root,
            check=False,
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
        )
        require(config.read_text() == text, "Unexpected edit")
        require(
            (root / "CMakeLists.txt").exists()
            == (cmd == "create-pyproject" and result.returncode == 0),
            "Unexpected generation",
        )
        return result.returncode, result.stderr


def main(a):
    counts = collections.Counter()
    for name, source, old, new, reason in cases(a.community):
        for cmd in COMMANDS:
            outcomes = {}
            for mode in ("pinned", "current", "patched"):
                rc, err = run(getattr(a, mode).resolve(), cmd, source)
                wanted = old if mode == "pinned" else new
                require(
                    (rc == 0) == wanted, f"{mode} {name} {cmd} exit {rc}: {err[:350]}"
                )
                if mode == "patched":
                    require(
                        ("Review nonempty dependency lists" in err) == bool(reason),
                        f"{name} unexpected hint",
                    )
                    if reason:
                        require(
                            ("rename `rust-cuda`" in err) == (reason == "rename"),
                            "Wrong migration",
                        )
                        require("depends" in err, "Missing dependency note")
                        original = (
                            "Unknown variant rust-cuda."
                            if reason == "rename"
                            else "Unknown field depends."
                        )
                        require(
                            original in err and original in outcomes["current"][1],
                            "Lost original error",
                        )
                outcomes[mode] = (rc, err)
                counts[mode + ("/allowed" if wanted else "/rejected")] += 1
            require(
                outcomes["current"][0] == outcomes["patched"][0], "Different exit codes"
            )
    print(json.dumps(dict(sorted(counts.items()))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "community",
        type=Path,
        help="Local kernels-community-rs checkout containing " + PIN,
    )
    for flag in ("pinned", "current", "patched"):
        p.add_argument(
            "--" + flag,
            required=True,
            type=Path,
            help="Path to an already reviewed kernel-builder binary",
        )
    main(p.parse_args())
