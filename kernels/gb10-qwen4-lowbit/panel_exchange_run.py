"""Time one mixed BF16 attention path before and after sharing reductions."""

import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import evidence as ev
import gpuwerk32_run as replay
import paired_panel_run as micro
import panel_exchange_check as check
import predicated_run as experiment
import state_vector_run as state
import vocab32_check as wide32
import vocab32_run as model_run


def exercise(api, runner, d, samples, prompts, gold):
    path = Path(api.front.__file__).with_name("device.ptx")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    ev.check(digest == check.AFTER, "Expected the new mixed panel")
    module, old = experiment.previous(runner.front, comparison=check, family="mixed")
    d["predecessor"] = check.PREVIOUS
    d["ptx"] = dict(zip(check.ORDER, (check.BEFORE, digest), strict=True))
    d["projections"] = micro.benchmark(
        api, runner, prompts, samples, previous=old, mixed=True
    )
    workers = {}
    for tag, binding in zip(check.ORDER, (old, runner.front), strict=True):
        with patch.object(runner, "front", binding):
            workers[tag], row = model_run.capture(
                api,
                runner,
                wide32.settings("p8-wide"),
                vector=True,
                tiles=True,
                record_routes=True,
                mixed=True,
            )
        row["ptx"] = d["ptx"][tag]
        d["arms"][tag] = row
        print("graph", tag, row["attention_grid"][:2], flush=True)
    for tag, worker in workers.items():
        state.verify(api, runner, d, prompts, gold, tag, worker, vector=True)
    for tag in check.TRIALS:
        worker = workers[tag]
        run = replay.timed(worker, prompts, d["limit"], sync=True)
        model_run.clean(worker)
        wide32.timing(gold, run)
        d["runs"].append(dict(run, layout=tag))
        print("timed", tag, run["ns"], flush=True)
    del workers, module


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    experiment.run(p.parse_args(), experiment=check, compare=exercise)
