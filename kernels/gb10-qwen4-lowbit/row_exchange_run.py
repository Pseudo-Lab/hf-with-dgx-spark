"""Compare exact W3 graphs by replacing only selected PTX entry handles."""

import argparse
import hashlib
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from cuda.bindings import driver as cu

import evidence as ev
import gate_round_run as gates
import gpuwerk32_run as replay
import predicated_run as experiment
import row_exchange_check as check
import state_vector_run as state
import vocab32_check as wide
import vocab32_run as prep


def bindings(api, runner, d):
    def ok(ret):
        code, value = ret
        ev.check(code == cu.CUresult.CUDA_SUCCESS, "Could not load earlier kernel")
        return value

    path = Path(api.front.__file__).with_name("device.ptx")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    ev.check(digest == check.AFTER, "Wrong exchange PTX")
    src = check.base.ptx(check.PREVIOUS, check.BEFORE)
    mod = ok(cu.cuModuleLoadData(src + b"\0"))
    old = {
        k: ok(cu.cuModuleGetFunction(mod, k.encode())) for k in check.BODY + check.HEAD
    }
    ctx, functions, launch = runner.front
    library = {}
    changes = {}
    for tag, keys in check.REPLACED.items():
        selected = functions | {k: old[k] for k in keys}
        changes[tag] = sorted(
            k for k, h in selected.items() if int(h) != int(functions[k])
        )
        ev.check(changes[tag] == sorted(keys), "Unexpected handle map")
        library[tag] = (ctx, selected, launch)
    d["predecessor"] = check.PREVIOUS
    d["ptx"] = [check.BEFORE, digest]
    return mod, library, changes


def exercise(api, runner, d, samples, prompts, gold):
    module, library, changes = bindings(api, runner, d)
    ops = import_module(api.__name__ + ".gate_kv")
    tables = [w for _, w in runner.gate_kv._owners]
    ev.check(len(tables) == 50, "Expected all gate and K/V weights")
    d["projection"] = prep.projection(api, runner, previous=library["body"])
    check.projection(d["projection"])
    workers = {}
    for tag in check.ORDER:
        grid = []
        with (
            patch.object(runner, "front", library[tag]),
            gates.select(ops, tables, library, tag, grid),
        ):
            worker, row = prep.capture(
                api,
                runner,
                wide.settings("p8-wide"),
                vector=True,
                tiles=True,
                record_routes=True,
                mixed=True,
            )
        check.gate.launches("fma", grid, tuned=True)
        row["gate_grid"] = grid
        row["previous_functions"] = changes[tag]
        d["arms"][tag] = row
        workers[tag] = worker
        print("capture", tag, changes[tag], flush=True)
    for tag, worker in workers.items():
        state.verify(api, runner, d, prompts, gold, tag, worker, vector=True)
    for tag in check.TRIALS:
        worker = workers[tag]
        row = replay.timed(worker, prompts, d["limit"], sync=True)
        prep.clean(worker)
        wide.timing(gold, row)
        d["runs"].append(dict(row, layout=tag))
        print("timed", tag, row["ns"], flush=True)
    del workers, module


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    experiment.run(p.parse_args(), experiment=check, compare=exercise)
