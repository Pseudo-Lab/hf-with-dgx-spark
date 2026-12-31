"""Measure a pinned native Sparkles engine with independent, uncached requests."""

import argparse
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

import engines
import evidence as ev
import external_eval
import external_summary
import sparkles_build as build
import sparkles_check as check


def parse(line, row):
    fields = line.split()
    ev.check(len(fields) >= 16 and fields[0] == "SPARK_RESULT", "Missing native result")
    n, limit, total = map(int, fields[1:4])
    ev.check(n == len(row["ids"]) and limit == row["n"], "Changed input length")
    prefill, decode, capture, peak = map(float, fields[4:8])
    stats = dict(zip(check.STATS, map(int, fields[8:14]), strict=True))
    ids = list(map(int, fields[15:]))
    ev.check(len(ids) == int(fields[14]), "Incomplete output")
    sample = {
        "ids_sha256": row["ids_sha256"],
        "output": ids,
        "total_ms": total / 1e6,
    }
    external_eval.check(row, sample)
    metrics = {
        "eos": ids[-1] in engines.STOPS,
        "prompt_tokens": n,
        "output_tokens": len(ids),
        "output_sha256": engines.digest(ids),
        "ids_sha256": row["ids_sha256"],
        "total_ns": total,
        "prefill_ms": prefill,
        "decode_ms": decode,
        "capture_ms": capture,
        "peak_gb": peak,
        **stats,
    }
    return sample, metrics


@contextmanager
def session(a):
    cmd = [
        a.bin / "gb10_peer",
        a.mode,
        a.pack / check.MODEL,
        a.pack / check.PLE,
        a.draft,
    ]
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:

        def recv(name):
            for line in proc.stdout:
                if line.startswith(name + " "):
                    return line
            raise RuntimeError(f"Sparkles exited before {name} ({proc.wait()})")

        try:
            _, mode, seconds = recv("SPARK_READY").split()
            ev.check(mode == a.mode, "Changed runtime mode")

            def call(row):
                ids = row["ids"]
                print(len(ids), row["n"], *ids, file=proc.stdin, flush=True)
                return parse(recv("SPARK_RESULT"), row)

            yield float(seconds), call
            print(0, file=proc.stdin, flush=True)
            ev.check(proc.wait(timeout=120) == 0, "Native driver failed")
        finally:
            if proc.poll() is None:
                proc.kill()


def command(a, row):
    file = a.private / (a.mode + "-cli.json")
    options = {
        "base": [],
        "mtp": ["--mtp", "3", "--mtp-adaptive", "--draft-vocab", "65536"],
        "df": [
            "--dflash2",
            a.draft,
            "--dflash2-nvfp4",
            "--dflash2-adaptive",
            "--suffix-spec",
        ],
    }
    args = [
        a.bin / "build/qwen4_engine",
        "--model",
        a.pack / check.MODEL,
        "--ple-fp8-file",
        a.pack / check.PLE,
        "--kv-nvfp4",
        "--indexer-fp8",
        "--gdn-state-bf16",
        "--max-ctx",
        "4096",
        "--prefill-chunk",
        "2048",
        *options[a.mode],
        "--token-ids",
        ",".join(map(str, row["ids"])),
        "--max-tokens",
        str(row["n"]),
        "--bench",
        "--bench-json",
        file,
    ]
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
    got = ev.read(file)
    ev.check(
        got["prefill_tokens"] == len(row["ids"]) and got["batch_size"] == 1,
        "Wrong CLI input",
    )
    return got["generated_token_ids"]


def setup(a):
    meta = ev.read(a.bin / "build.json")
    for location, kind in (
        (build.DRIVER, "driver"),
        (Path(build.__file__), "builder"),
        (a.bin / "build/qwen4_engine", "cli"),
        (a.bin / "gb10_peer", "binary"),
    ):
        ev.check(meta[kind] == build.digest(location), "Unexpected build artifact")
    for k, sha in check.FILES.items():
        path = (a.pack if k in (check.MODEL, check.PLE) else a.draft) / k
        ev.check(
            path.stat().st_size == sha[0] and build.digest(path) == sha[1],
            "Different Sparkles or DFlash2 weights",
        )
    return {
        "build": meta,
        "files": check.FILES,
        "pack": check.PACK,
        "draft": engines.VDRAFT if a.mode == "df" else None,
        "mode": a.mode,
        "context": 4096,
        "prefill_chunk": 2048,
    }


def run(a):
    import record
    import retrieval_check

    os.umask(0o077)
    a.private.mkdir(exist_ok=True, parents=True)
    a.out.mkdir(exist_ok=True, parents=True)
    path = a.out / (a.mode + ".json")
    ev.check(not path.exists(), "Use fresh public output")
    record.setup()
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ev.ROOT, text=True
    ).strip()
    ev.check(
        not subprocess.check_output(["git", "status", "--porcelain"], cwd=ev.ROOT),
        "Uncommitted changes",
    )
    public = engines.workload(a.root, a.source)["public"]["samples"]
    items = external_eval.prepare(a.root)
    settings = setup(a)
    print("verified weights", a.mode, flush=True)
    data = record.environment(
        [retrieval_check.source(n) for n in sorted(check.SOURCES)]
    )
    data.update(commit=rev, setup=settings, public=[], clocks=[])
    anchor = dict(public[0], n=64)
    stock = command(a, anchor)
    print("upstream CLI", len(stock), flush=True)
    with session(a) as (load, call):
        data["load_s"] = load
        first, meter = call(anchor)
        ev.check(first["output"] == stock, "Unexpected upstream CLI answer")
        data["cli"] = {**meter, "cli_sha256": engines.digest(stock)}
        public_raw = [first]
        for item in public:
            sample, meter = call(item)
            public_raw.append(sample)
            data["public"].append(
                {**meter, **{k: item[k] for k in ("input_sha256", "tag", "kind")}}
            )
            print(
                "public",
                item["tag"],
                meter["output_tokens"],
                round(meter["total_ns"] / 1e6, 1),
                flush=True,
            )
        raw = {
            "drivers": external_eval.source(),
            "engine": "sparkles-" + a.mode,
            "setup": settings,
            "workload": engines.digest(items),
            "samples": [],
        }
        private = a.private / (a.mode + ".json")
        for i, row in enumerate(items, 1):
            result, meter = call(row)
            raw["samples"].append(result)
            data["clocks"].append(meter)
            if i % 50 == 0:
                print("holdout", i, flush=True)
        external_eval.save(private, raw)
        # Run the same request again after hundreds of unrelated requests.
        final, meter = call(anchor)
        ev.check(final["output"] == stock, "Anchor changed after reuse")
        data["again"] = meter
        external_eval.save(
            a.private / (a.mode + "-public.json"),
            {"cli": stock, "samples": [*public_raw, final]},
        )
    data["answers"] = external_summary.grade(a.root, private)
    data["verified"] = ev.fingerprint(data)
    record.save(a.private / (a.mode + "-audit.json"), data)
    check.audit(data, a.mode, a.panel, git=True)
    record.save(path, data)
    print("verified", a.mode, data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "source", "pack", "draft", "bin", "panel", "private", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("mode", choices=check.MODES)
    run(p.parse_args())
