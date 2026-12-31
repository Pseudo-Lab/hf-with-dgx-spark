"""Prepare private n-gram files and compare eager read-ahead in fresh processes."""

import argparse
import ctypes
import hashlib
import json
import mmap
import os
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import evidence as ev
import gram_pages_check as check


def copy(source, target, spec):
    """Use a new inode even on filesystems supporting reflinks or hard links."""
    length, digest = spec
    size = 0
    h = hashlib.sha256()
    with source.open("rb") as f:
        for block in iter(lambda: f.read(8 * 2**20), b""):
            size += target.write(block)
            h.update(block)
    target.flush()
    os.fsync(target.fileno())
    ev.check(
        size == length
        and h.hexdigest() == digest
        and os.fstat(target.fileno()).st_size == size,
        "Snapshot does not match the pinned n-gram shard",
    )


def resident(f):
    """Count resident pages without faulting the entire file."""
    fn = ctypes.CDLL(None, use_errno=True).mincore
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as mm:
        address = ctypes.addressof(ctypes.c_ubyte.from_buffer(mm))
        n = (len(mm) + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        buf = (ctypes.c_ubyte * n)()
        if fn(address, len(mm), buf):
            raise OSError(ctypes.get_errno(), "mincore")
        return bytes(buf).translate(_LSB).count(b"\x01")


_LSB = bytes(i & 1 for i in range(256))


def drop_copies(files):
    # Every descriptor was created here with O_EXCL. Never reopen a path
    # for eviction, and never issue advice on a checkpoint from the user.
    for f in files.values():
        fd = f.fileno()
        ev.check(os.fstat(fd).st_nlink == 1, "Copy must have a single owner")
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    return {name: resident(f) for name, f in files.items()}


def experiment(a):
    a.folder.mkdir(parents=True, exist_ok=True)
    area = a.scratch or a.folder
    ev.check(
        shutil.disk_usage(area).free >= sum(k[0] for k in check.FILES.values()) + 2**30,
        "Need space for 11 temporary files",
    )
    ev.check(mmap.PAGESIZE == 4096, "Expected 4 KiB Linux pages")
    refs = check.control(a)
    for i in range(len(check.ORDER)):
        path = a.folder / f"{i}.json"
        if path.exists():
            check.audit(ev.read(path), i, refs, True)
        else:
            ev.check(
                not path.with_suffix(".pending").exists(),
                "Inspect incomplete run first",
            )
    with (
        TemporaryDirectory(prefix="gram-pages-", dir=area) as work,
        ExitStack() as stack,
    ):
        dest = Path(work)
        source = a.root.resolve(strict=True)
        for name in (
            "config.json",
            "generation_config.json",
            "model.safetensors.index.json",
            "tokenizer-compat",
            *(f"model-{i:05d}-of-00033.safetensors" for i in range(12, 34)),
        ):
            (dest / name).symlink_to(source / name)
        files = {}
        for name, spec in check.FILES.items():
            f = stack.enter_context((dest / name).open("x+b"))
            copy(source / name, f, spec)
            files[name] = f
            print("verified copy", name, flush=True)
        for i in range(len(check.ORDER)):
            if (a.folder / f"{i}.json").exists():
                continue
            state = {
                "slot": i,
                "resident": drop_copies(files),
                "page": mmap.PAGESIZE,
                "files": check.FILES,
            }
            check.private_files(state, i)
            (dest / ".before.json").write_text(json.dumps(state))
            child = [
                sys.executable,
                "-Bu",
                __file__,
                str(dest),
                str(a.folder),
                "--worker",
                str(i),
            ]
            for key in ("records", "panel", "parity", "micro", "scan", "packed"):
                child.extend(["--" + key, str(getattr(a, key))])
            subprocess.run(child, check=True)
            check.audit(ev.read(a.folder / f"{i}.json"), i, refs, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    check.args(p)
    p.add_argument("--scratch", type=Path)
    p.add_argument(
        "--worker", dest="slot", type=int, choices=range(4), help=argparse.SUPPRESS
    )
    p.set_defaults(git=True)
    a = p.parse_args()
    if a.slot is None:
        experiment(a)
    else:
        import mapped_grams_run as run

        profile = json.loads((a.root / ".before.json").read_text())
        check.private_files(profile, a.slot)
        run.run(a, spec=check, private=profile, hints=check.ORDER[a.slot] == "B")
