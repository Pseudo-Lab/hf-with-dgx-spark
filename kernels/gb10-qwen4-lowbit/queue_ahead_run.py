"""Channel4 on the full 450-request panel with the same decode-slot order."""

import argparse
from pathlib import Path

import torch

import evidence as ev
import packed_queue_run as runner
import queue_ahead_check as check
import record as r
import refill_run as fifo


@torch.inference_mode()
def run(a):
    with runner.prepared(a, extra=check.EXTRA) as (dest, d, refs, worker, work, _):
        tmp = dest.with_suffix(".pending")
        labels = refs[2]["results"]
        d.update(proofs=[], runs=[], peak=torch.cuda.max_memory_allocated())
        for win in check.WINDOWS:
            print("proof", win, flush=True)
            moves = {}
            torch.cuda.reset_peak_memory_stats()
            full = fifo.proof(
                worker, work, labels, 0, True, checked_moves=moves, ahead=win
            )
            ev.check(d.setdefault("full", full) == full, "Different complete outputs")
            peak = torch.cuda.max_memory_allocated()
            d["proofs"].append(
                {"window": win, "full": full, "moves": moves, "peak": peak}
            )
            d["peak"] = max(d["peak"], peak)
            r.save(tmp, d)
        for i, win in enumerate(check.ORDER):
            rev = i >= len(check.WINDOWS)
            torch.cuda.reset_peak_memory_stats()
            tasks = {}
            for tag, (_, _, limit) in check.base.fifo.SPLITS.items():
                indices = check.base.fifo.inputs(tag, 4 if rev else 0)
                row = runner.timed(worker, work, indices, limit, ahead=win)
                check.segment(tag, row, labels, win, rev)
                tasks[tag] = row
                print(
                    "timed", win, rev, tag, round(row["total_ns"] / 1e9, 3), flush=True
                )
            peak = torch.cuda.max_memory_allocated()
            d["runs"].append(
                {"window": win, "reverse": rev, "peak": peak, "tasks": tasks}
            )
            d["peak"] = max(d["peak"], peak)
            r.save(tmp, d)
    d["verified"] = ev.fingerprint(d)
    r.save(tmp, d)
    summary = check.audit(d, refs, a.git)
    tmp.rename(dest)
    for win, row in summary.items():
        print(win, row["wall_s"], row["first_p95_ms"], row["gap_p95_ms"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    check.base.args(cli)
    for key in ("root", "private", "folder"):
        cli.add_argument(key, type=Path)
    cli.set_defaults(git=True, shared=False, profile=check.PROFILE)
    run(cli.parse_args())
