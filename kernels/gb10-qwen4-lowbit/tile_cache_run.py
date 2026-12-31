"""Replay ordinary and streaming W3 code loads in the same Qwen 4 decoder."""

import argparse
import hashlib
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from cuda.bindings import driver as cu

import column_tiles_run as column
import evidence as ev
import gpuwerk32_run as replay
import predicated_run as experiment
import row_norm_run as norm
import tile_cache_check as check
import vocab32_run as prep


def load(api, device):
    def unwrap(pair):
        rc, x = pair
        ev.check(rc == cu.CUresult.CUDA_SUCCESS, "Could not load predecessor")
        return x

    compiled = import_module(api.__name__ + ".parity")._functions(device)
    payload = check.base.ptx(check.PREVIOUS, check.BEFORE)
    module = unwrap(cu.cuModuleLoadData(payload + b"\0"))
    old = {
        k: unwrap(cu.cuModuleGetFunction(module, k.encode("ascii"))) for k in check.KEYS
    }
    new = {k: compiled[k] for k in check.KEYS}
    ev.check(
        len({int(h) for h in (*old.values(), *new.values())}) == 4,
        "Reused code handles",
    )
    return module, dict(zip(check.ORDER, (old, new), strict=True))


def selector(api, plans):
    # The packed path looks up handles in parity._functions. Patching
    # runner.front alone would leave these launches unchanged.
    current = {int(h): k for k, h in plans[check.ORDER[1]].items()}
    identities = {
        int(h): (tag, k) for tag, funcs in plans.items() for k, h in funcs.items()
    }

    @contextmanager
    def use(plan):
        calls = []
        launch = api.front._launch

        def swap(fn, blocks, threads, *tensors, rows=1, control=None):
            name = current.get(int(fn))
            if name is not None:
                fn = plan[name]
                if torch.cuda.is_current_stream_capturing():
                    calls.append(
                        [*identities[int(fn)], blocks, rows, threads, len(tensors)]
                    )
            return launch(fn, blocks, threads, *tensors, rows=rows, control=control)

        with patch.object(api.front, "_launch", swap):
            yield calls

    return use


def exercise(api, runner, d, samples, prompts, gold):
    path = Path(api.front.__file__).with_name("device.ptx")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    ev.check(digest == check.AFTER, "Wrong W3 device module")
    module, plans = load(api, runner.device)
    use = selector(api, plans)
    d["predecessor"] = check.PREVIOUS
    d["ptx"] = dict(zip(check.ORDER, (check.BEFORE, digest), strict=True))
    workers = {}
    for tag in check.ORDER:
        panels, nodes = [], []
        with use(plans[tag]) as calls, column.retain(api, panels, nodes):
            worker, row = norm.capture(api, runner, True)
        row.update(ptx=d["ptx"][tag], weights=calls)
        ev.check(len(panels) == 80, "Missing W3 activations")
        check.launches(row, tag)
        workers[tag] = worker
        d["arms"][tag] = row
        print("capture", tag, calls[:2], flush=True)
        column.proof(api, runner, d, prompts, gold, tag, worker, nodes)
    # Hold the very same 40 real activations and route tables for both graphs.
    d["projection"] = {
        side: column.projection(
            api, panels[i::2], plans, selector=use, order=check.ORDER
        )
        for i, side in enumerate(check.column.SIDES)
    }
    print(
        "projection",
        check.column.projection(d["projection"], order=check.ORDER),
        flush=True,
    )
    for tag in check.TRIALS:
        worker = workers[tag]
        run = replay.timed(worker, prompts, d["limit"], sync=True)
        prep.clean(worker)
        check.wide.timing(gold, run)
        d["runs"].append(dict(run, layout=tag))
        print("timed", tag, run["ns"], flush=True)
    # The driver retains both modules for the lifetime of this context.
    del workers, module


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    experiment.run(p.parse_args(), experiment=check, compare=exercise)
