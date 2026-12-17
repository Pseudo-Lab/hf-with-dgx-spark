"""Token-locked 24 + 450 comparison through qwengine's in-process C++ API."""

import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

import engines
import evidence as ev
import external_eval
import peer_eval as peer
import qwengine_build as build
import qwengine_check as check


def parse(line, mode, row):
    tag, arm, first, limit, *numbers = line.split()
    ev.check(
        tag == "QW_RESULT"
        and arm == mode
        and int(first) == len(row["ids"])
        and int(limit) == row["n"],
        "Unexpected response identity",
    )
    size = len(check.CLOCK)
    data = dict(zip(check.CLOCK, map(int, numbers[:size]), strict=True))
    count, *ids = map(int, numbers[size:])
    ev.check(len(ids) == count, "Truncated generation")
    sample = {
        "ids_sha256": row["ids_sha256"],
        "output": ids,
        "total_ms": data["total_ns"] / 1e6,
    }
    external_eval.check(row, sample)
    data.update(
        ids_sha256=row["ids_sha256"],
        prompt_tokens=int(first),
        output_tokens=count,
        output_sha256=engines.digest(ids),
        eos=ids[-1] in engines.STOPS,
    )
    check.meter(data, mode, row, row["n"])
    return sample, data


@contextmanager
def session(a):
    env = {
        k: os.environ[k]
        for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "TMPDIR", "HOME")
        if k in os.environ
    }
    with subprocess.Popen(
        [a.bin / "build/qw_peer", a.mode, a.target, a.draft],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
        text=True,
    ) as proc:

        def receive(key):
            for line in proc.stdout:
                if line.startswith(key + " "):
                    return line
            raise RuntimeError(f"Peer exited before {key} ({proc.wait()})")

        try:
            _, mode, ns = receive("QW_READY").split()
            ev.check(mode == a.mode and int(ns) > 0, "Wrong engine mode")

            def request(row):
                print(
                    len(row["ids"]), row["n"], *row["ids"], file=proc.stdin, flush=True
                )
                return parse(receive("QW_RESULT"), a.mode, row)

            yield int(ns), request
            print(0, file=proc.stdin, flush=True)
            ev.check(proc.wait(timeout=120) == 0, "Engine shutdown")
        finally:
            if proc.poll() is None:
                proc.kill()


def setup(a):
    meta = ev.read(a.bin / "build.json")
    for file, key in (
        (a.bin / "build/qw_peer", "binary"),
        (build.DRIVER, "driver"),
        (Path(build.__file__), "builder"),
    ):
        ev.check(meta[key] == build.digest(file), "Changed executable or driver")
    paths = {"target": a.target}
    if a.mode == "df":
        paths["draft"] = a.draft
    files = {}
    for name, path in paths.items():
        ev.check(
            set(check.FILES[name])
            == {f.name for f in path.glob("*.safetensors")}
            | {k for k in check.FILES[name] if not k.endswith(".safetensors")},
            "Unexpected shards",
        )
        files[name] = {
            k: [(path / k).stat().st_size, build.digest(path / k)]
            for k in check.FILES[name]
        }
    expected = check.settings(meta, a.mode)
    ev.check(files == expected["files"], "Different files from the pinned checkpoints")
    return expected


def run(a):
    peer.collect(a, engine="qwengine", check=check, setup=setup, session=session)


if __name__ == "__main__":
    run(peer.args(__doc__, check.MODES))
