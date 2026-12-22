"""Run token-locked Qwen4 requests in a local STBLarge C API subprocess."""

import argparse
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path

import engines
import evidence as ev
import external_eval
import peer_eval as peer
import stbl_build as build
import stbl_check as check


def parse(data, mode, row):
    data = data.copy()
    ids = data.pop("ids")
    ev.check(
        data["prompt_tokens"] == len(row["ids"]) and type(ids) is list,
        "Different prompt or output format",
    )
    sample = {
        "ids_sha256": row["ids_sha256"],
        "output": ids,
        "total_ms": data["total_ns"] / 1e6,
    }
    external_eval.check(row, sample)
    data.update(
        ids_sha256=row["ids_sha256"],
        output_tokens=len(ids),
        output_sha256=engines.digest(ids),
        eos=ids[-1] in engines.STOPS,
    )
    check.meter(data, mode, row, row["n"])
    return sample, data


def setup(a):
    record = ev.read(a.work / "stbl.json")
    guard = record.pop("snapshot")
    ev.check(
        guard == build.snapshots(a.root, a.work)
        and record["build"] == build.metadata(a.work),
        "Changed model, artifacts, environment or program",
    )
    return check.settings(record, a.mode)


@contextmanager
def session(a):
    command = [*build.sandbox(a.work, a.root, infer=True), a.mode]
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={"PATH": "/usr/bin:/bin"},
    ) as proc:

        def receive():
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"STBLarge exited without a reply ({proc.poll()})")
            return json.loads(line)

        try:
            start = receive()
            load = start.pop("load_ns")
            ev.check(
                type(load) is int and load > 0 and start == check.ready(a.mode),
                "Wrong STBLarge runtime",
            )

            def request(row):
                print(
                    json.dumps({"ids": row["ids"], "n": row["n"]}),
                    file=proc.stdin,
                    flush=True,
                )
                return parse(receive(), a.mode, row)

            yield load, request
            proc.stdin.close()
            ev.check(
                proc.wait(timeout=120) == 0 and not proc.stdout.read().strip(),
                "Engine shutdown",
            )
        finally:
            if proc.poll() is None:
                proc.kill()


def run(a):
    peer.collect(a, engine="stbl", check=check, setup=setup, session=session)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "work", "panel", "private", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=check.MODES)
    run(p.parse_args())
