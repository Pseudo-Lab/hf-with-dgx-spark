"""Check the exact KREW patch sets without writing to an upstream checkout."""

import argparse
import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path

DOCS = Path(__file__).resolve().parent
STABLE = "a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f"
FIRST = "668d09cb75f62ddd58ee01199b2d058562ac8bd1"
NEXT = "34d890fc3738c1c09389ac7e5efda1028fea4cb8"
MERGED = "9bdc15b8d2241274351e3ee71bf079146cea993c"
XPU = "9f1bae569e546733c50e822c883962b1c8e71ba3"
LOGGING = "0727dcb904951f6f736bb5aea66dc2dbdd69af29"
CARDS = "4bba8ae1dcd4aa65b15bd0e154690f50476e1b01"
TORCH216 = "8d5cd42b5e41fb35607737fe3f4a7df6df57f59b"
# Digests cover names, order and contents. The XPU template and variant
# selection have changed independently of the thirteen local patches.
DIGESTS = {
    "stable": (
        "78bef9218076bc14c79b418aa752e40ece3f955fa9e5a5051c32ac39b6c8cf20",
        "4ebb71232de1cf4a7b4f553b30bbf2bf629ce9ef88f15795230b4382f160b8ad",
        "2cd0447343d5321eab4d4fd9627e38a850543d7002e62776e7a994445e63755e",
    ),
    "xpu": (
        "1bcf62efa2ae5235cafe7a1e8ebd574bef7777f3741e6e62db08ac4850bae41d",
        "91fc05456f1760a6187ce2f4d9a95efd48605a2d9d4ea416c9fcbd408035be85",
        "6a7b8ba217d49a83be105a733b9e4220579897894aca973359abf652ceacbd26",
    ),
    "dev": (
        "1bcf62efa2ae5235cafe7a1e8ebd574bef7777f3741e6e62db08ac4850bae41d",
        "d846044296cb65bc682af0d03d14c4f79cfc4cf26d8417fd69b0b2bd80033585",
        "96d7bfada8cc9170846c880ba9dbbb7419e542a7a50ec7438b1612a15555d389",
    ),
}


def plan(revision):
    if revision not in (FIRST, NEXT, MERGED, XPU, LOGGING, CARDS, TORCH216, STABLE):
        raise ValueError(f"Unrecorded Hugging Face revision {revision}")
    stable = revision == STABLE
    return (
        "kernel-builder-batches",
        "kernel-builder-file-limit",
        "kernel-builder-bytecode",
        *(("benchmark-hub-read", "kernel-builder-variant") if not stable else ()),
        "kernel-builder-rust-doc",
        "kernel-builder-rust-hint",
        "torch-noarch-aliases",
        "benchmark-bitwise",
        "kernels-cuda-target",
        "kernel-builder-tvm-wheel",
        "kernel-builder-tvm-link-stable" if stable else "kernel-builder-tvm-link",
        "kernel-builder-tvm-local",
    )


def digest(files):
    h = hashlib.sha256()
    for name, data in files.items():
        h.update(name.encode("ascii") + b"\0")
        h.update(hashlib.sha256(data).digest())
    return h.hexdigest()


def paths(patches):
    targets = {}
    for name, patch in patches.items():
        entries = re.findall(
            rb"^--- ([^\n]+)\n\+\+\+ b/([^\n]+)\n", patch, re.MULTILINE
        )
        if not entries:
            raise ValueError(f"Missing file list in {name}")
        for before, after in entries:
            path = after.decode("ascii")
            if (
                before not in (b"/dev/null", b"a/" + after)
                or not re.fullmatch(r"(?:[\w-]+/)+[\w.-]+", path)
                or path.split("/")[-1] in ("", ".", "..")
            ):
                raise ValueError(f"Unexpected file in {name}: {path}")
            targets.setdefault(path, before != b"/dev/null")
    return dict(sorted(targets.items()))


def git(root, *args, stdin=b""):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_NO_LAZY_FETCH="1",
        GIT_TERMINAL_PROMPT="0",
        GIT_NO_REPLACE_OBJECTS="1",
        GIT_CEILING_DIRECTORIES=str(root.parent),
    )
    return subprocess.run(
        ["git", *args],
        cwd=root,
        env=env,
        input=stdin,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def patched(checkout, revision, patches, files):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        before = {}
        for name, present in files.items():
            if not present:
                if git(checkout, "ls-tree", revision, "--", name):
                    raise ValueError(f"Unexpected existing file: {name}")
                continue
            data = git(checkout, "cat-file", "blob", f"{revision}:{name}")
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            before[name] = data
        for name, patch in patches.items():
            try:
                git(root, "apply", "--check", "-", stdin=patch)
                git(root, "apply", "-", stdin=patch)
            except subprocess.CalledProcessError as err:
                raise ValueError(f"Cannot apply {name} to {revision}") from err
        after = {name: (root / name).read_bytes() for name in files}
        return digest(before), digest(after)


def check(revision, checkout=None):
    key = {
        STABLE: "stable",
        XPU: "xpu",
        LOGGING: "xpu",
        CARDS: "xpu",
        TORCH216: "xpu",
    }.get(revision, "dev")
    patches = {p: (DOCS / f"{p}.diff").read_bytes() for p in plan(revision)}
    files = paths(patches)
    patch_hash, before, after = DIGESTS[key]
    if digest(patches) != patch_hash:
        raise ValueError(f"Changed {key} patch set")
    if checkout and patched(checkout, revision, patches, files) != (before, after):
        raise ValueError(f"Changed inputs or result at {revision}")
    info = f"{len(patches)} patches / {len(files)} paths"
    print(
        f"{revision[:7]} {info} / {'applied to temporary copy' if checkout else 'diff hashes only'}"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--checkout",
        type=Path,
        action="append",
        help="Read HEAD from a local huggingface/kernels checkout. Repeat for each tested revision.",
    )
    cli.add_argument(
        "--show-order",
        action="store_true",
        help="Print the full patch sequence for manual review.",
    )
    args = cli.parse_args()
    if args.checkout:
        roots = [p.resolve() for p in args.checkout]
        jobs = [
            (git(root, "rev-parse", "--verify", "HEAD").decode("ascii").strip(), root)
            for root in roots
        ]
    else:
        jobs = [
            (rev, None)
            for rev in (STABLE, FIRST, NEXT, MERGED, XPU, LOGGING, CARDS, TORCH216)
        ]
    for rev, checkout in jobs:
        check(rev, checkout)
        if args.show_order:
            for i, name in enumerate(plan(rev), 1):
                print(f"  {i:2d} {name}.diff")


if __name__ == "__main__":
    main()
