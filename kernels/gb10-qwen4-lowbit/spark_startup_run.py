"""Run one fresh CLI trial. Do not alter the topic, proposal policy or generated IDs."""

import argparse
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import spark_profile_cli as cli
import spark_startup_check as check
import torch


def trace(generate, round_id):
    reuse = check.ORDER[round_id]
    linked = generate._linked_options
    graphs = []

    @contextmanager
    def selected(api, args):
        stream = import_module(api.__name__ + ".stream").Stream
        control = stream._preflight
        step = stream._step

        def preflight(runner, block, *a, **kwargs):
            if block.width not in check.WIDTHS:
                return control(runner, block, *a, **kwargs)
            verify, commit = block.verify, block.commit
            attempts = []
            advances = 0
            forwards = 0

            def validate(*a, **kw):
                nonlocal forwards
                forwards += 1
                return verify(*a, **kw)

            def single(*a, **kw):
                nonlocal advances
                advances += 1
                return step(runner, *a, **kw)

            def accept(obj, n):
                attempts.append(n)
                return commit(obj, n)

            with (
                patch.object(block, "verify", validate),
                patch.object(block, "commit", accept),
                patch.object(runner, "_step", single),
            ):
                torch.cuda.synchronize()
                start = perf_counter_ns()
                control(runner, block, *a, **kwargs)
                torch.cuda.synchronize()
                elapsed = perf_counter_ns() - start
            cli.ev.check(
                attempts == list(range(1, block.width + 1)),
                "A commit graph was skipped",
            )
            entry = {
                "width": block.width,
                "time_ns": elapsed,
                "forwards": forwards,
                "reference_steps": advances,
                "commits": len(attempts),
                "prefix_sum": sum(attempts),
                "snapshot_bytes": 0,
            }
            if reuse:
                record = api.front._REUSE_PREFLIGHT.get()[-1]
                entry["snapshot_bytes"] = record["snapshot_bytes"]
                cli.ev.check(
                    all(entry[k] == v for k, v in record.items()),
                    "Incorrect preflight counts",
                )
            graphs.append(entry)

        with linked(api, args), patch.object(stream, "_preflight", preflight):
            yield

    with patch.object(generate, "_linked_options", selected):
        start = perf_counter_ns()
        generate.main()
        elapsed = perf_counter_ns() - start
    startup = {
        "index": round_id,
        "reuse": reuse,
        "graphs": graphs,
        "elapsed_ns": elapsed,
    }
    check.details(startup, round_id)
    return {"startup": startup}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "fixtures", "inputs", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=check.control.PINNED)
    p.add_argument("index", type=int, choices=range(len(check.ORDER)))
    p.add_argument("--cached", type=Path)
    a = p.parse_args()
    cli.run(
        a,
        round_id=a.index,
        extra=("--reuse-preflight",) if check.ORDER[a.index] else (),
        trace=trace,
        sources=check.SOURCES,
    )
