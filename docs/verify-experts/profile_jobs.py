"""Measure route preparation as a share of one Qwen4 generation's CUDA kernel time.

Invoke with the listed lowbit and attention packages on PYTHONPATH. Use one
process per mode and policy. Trace files are temporary, never report paths.
"""

import argparse
import io
import json
import sys
import tempfile
from collections import Counter
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_wide as w

ev = w.ev


def collect(profile, folder):
    import kernel_time

    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "trace.json"
        profile.export_chrome_trace(str(path))
        events = json.loads(path.read_bytes(), parse_float=Decimal)["traceEvents"]

    calls, times = Counter(), Counter()
    grids = {}
    for item in events:
        if item.get("cat") != "kernel":
            continue
        name = kernel_time.symbol(item["name"])
        ns = item["dur"] * 1000
        ev.check(ns == int(ns) and ns >= 0, "Unexpected kernel duration")
        calls[name] += 1
        times[name] += int(ns)
        if name in ("gather_tiles", "gather_tile_vectors"):
            grid = item["args"].get("grid", [])
            k = str(grid[0]) if grid else "unknown"
            pair = grids.setdefault(name, {}).setdefault(k, [0, 0])
            pair[0] += 1
            pair[1] += int(ns)
    ev.check(calls.total() > 500, "Empty CUDA trace")
    return {
        "calls": calls.total(),
        "kernel_ns": times.total(),
        "by_name": {k: [calls[k], times[k]] for k in sorted(calls)},
        "grid_x": grids,
    }


def measure(a):
    import accuracy
    import basalt_speed_run as base
    import cycle_width_run as cycle
    import generate
    import record as r
    import study
    import torch

    r.setup()
    a.folder.mkdir(parents=True, exist_ok=True)
    out = a.folder / f"{a.mode}-{a.arm}.json"
    ev.check(
        not out.exists() and ((a.mode == "bf16") == (a.cached is None)),
        "Check output and cache",
    )
    source = w.anchor(a.inputs, a.mode)
    raw = w.fixtures.tokens(a.fixtures)
    ref = source["proof"]["struct"]
    prior = ev.read(a.inputs / "hf-wide" / w.filename(a.mode, 1))
    options = w.command(a.mode, a.arm) + ["--fast-preflight"]
    record = r.named_environment(
        {
            k: w.retrieval_check.source(k)
            for k in sorted(w.sources("jobs") | {"kernel_time.py"})
        }
    )
    record.update(
        mode=a.mode,
        arm=a.arm,
        command=options,
        source=study.file_hash(a.cached) if a.cached else None,
        fixtures=w.fixtures.manifest(raw),
        anchor=source["verified"],
        build={p.name: study.experiment.check_build(p) for p in w.search_check.BUILDS},
        driver_sha256=study.file_hash(Path(__file__)),
    )
    ev.check(
        record["source"] == source.get("source")
        and record["fixtures"] == source["fixtures"],
        "Changed weights or fixtures",
    )
    buf = io.StringIO()

    def run(runner, tok, inputs):
        [row] = [
            json.loads(line)
            for line in buf.getvalue().splitlines()
            if line.startswith("{")
        ]
        [x] = inputs
        ev.check(
            x.flatten().tolist() == raw["struct"]
            and accuracy.digest(row["generated_ids"]) == ref["output"],
            "Changed first request",
        )
        ev.check(
            w.route(cycle.trace(runner)) == prior["paths"]["struct"],
            "Unexpected warmup route",
        )
        timer = r.b.TokenTimer()
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as p:
            ids, _ = runner.generate(x, 8192, streamer=timer)
            torch.cuda.synchronize()
        stamp = base.cache(runner, x, len(ids))
        path = w.route(cycle.trace(runner))
        ev.check(
            len(timer.times) == len(ids) + 1
            and len(ids) == ref["tokens"]
            and accuracy.digest(ids) == ref["output"]
            and stamp == ref["cache"]
            and path == prior["paths"]["struct"],
            "Changed profiled result or route",
        )
        record.update(
            tokens=len(ids),
            output=accuracy.digest(ids),
            cache=ev.fingerprint(stamp),
            route=path,
        )
        stats = collect(p, a.folder)
        record["profile"] = stats
        print(
            a.mode,
            a.arm,
            len(ids),
            stats["calls"],
            stats["kernel_ns"],
            stats["grid_x"],
            {
                k: v
                for k, v in stats["by_name"].items()
                if "jobs" in k or "compact" in k
            },
            file=sys.stderr,
            flush=True,
        )

    sys.argv = [
        "generate.py",
        str(a.root),
        *options,
        *(["--cached", str(a.cached)] if a.cached else []),
        "--jsonl",
        "--prompt-ids",
        "--max-new-tokens",
        "8192",
        ",".join(map(str, raw["struct"])),
    ]
    torch.cuda.reset_peak_memory_stats()
    with redirect_stdout(buf):
        generate.main(loader=generate.package, after_requests=run)
    record.update(
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )
    record["verified"] = ev.fingerprint(record)
    r.save(out, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=("w3-shared", "bf16"))
    p.add_argument("--arm", required=True, choices=("wide", "jobs"))
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--fixtures", required=True, type=Path)
    p.add_argument("--cached", type=Path)
    p.add_argument("--inputs", default=w.OUT.parent, type=Path)
    p.add_argument("--folder", default=w.OUT.with_name("hf-job-share"), type=Path)
    measure(p.parse_args())
