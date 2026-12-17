"""Token-locked 24 + 450 comparison through qwengine's in-process C++ API."""

import argparse
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

import engines
import evidence as ev
import external_eval
import external_summary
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
    import record
    import retrieval_check

    os.umask(0o077)
    a.private.mkdir(exist_ok=True, parents=True)
    a.out.mkdir(exist_ok=True, parents=True)
    out = a.out / (a.mode + ".json")
    ev.check(not out.exists(), "Select a fresh folder")
    record.setup()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ev.ROOT, text=True
    ).strip()
    ev.check(
        not subprocess.check_output(["git", "status", "--porcelain"], cwd=ev.ROOT),
        "Dirty checkout",
    )
    inputs = engines.workload(a.root, a.source)["public"]["samples"]
    held = external_eval.prepare(a.root)
    data = record.environment(
        [retrieval_check.source(n) for n in sorted(check.SOURCES)]
    )
    data.update(commit=revision, setup=setup(a), public=[], clocks=[])
    check.provenance(data, a.mode, True)
    print("verified files", a.mode, flush=True)
    anchor = dict(inputs[0], n=64)
    with session(a) as (load, request):
        data["load_ns"] = load
        start, first = request(anchor)
        print("anchor", a.mode, first["output_tokens"], first["rounds"], flush=True)
        public = [start]
        data["start"] = first
        for x in inputs:
            sample, meter = request(x)
            data["public"].append(
                {**meter, **{k: x[k] for k in ("input_sha256", "tag", "kind")}}
            )
            public.append(sample)
            print(
                x["tag"],
                meter["output_tokens"],
                round(meter["total_ns"] / 1e6, 1),
                flush=True,
            )
        raw = {
            "drivers": external_eval.source(),
            "engine": "qwengine-" + a.mode,
            "setup": data["setup"],
            "workload": engines.digest(held),
            "samples": [],
        }
        for i, x in enumerate(held, 1):
            sample, meter = request(x)
            raw["samples"].append(sample)
            data["clocks"].append(meter)
            if i % 50 == 0:
                print("holdout", i, flush=True)
        final, last = request(anchor)
        data["end"] = last
        public.append(final)
        external_eval.save(a.private / (a.mode + "-public.json"), public)
        private = a.private / (a.mode + ".json")
        external_eval.save(private, raw)
    data["answers"] = external_summary.grade(a.root, private)
    data["verified"] = ev.fingerprint(data)
    record.save(a.private / (a.mode + "-audit.json"), data)
    check.audit(data, a.mode, a.panel, git=True)
    record.save(out, data)
    print("verified", a.mode, data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in (
        "root",
        "source",
        "target",
        "draft",
        "bin",
        "panel",
        "private",
        "out",
    ):
        p.add_argument(field, type=Path)
    p.add_argument("mode", choices=check.MODES)
    run(p.parse_args())
