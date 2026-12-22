"""Record eight-way W3 captures on the same private model and state policy."""

import argparse
from importlib import import_module
from pathlib import Path

import state_code_run as state
import vector_w3_check as check


def capture(runner, key):
    front = import_module(type(runner).__module__).front
    with (
        front.w3_routes(),
        front.w3_vectors(key == check.ORDER[1]),
        front.observe(graph_only=True) as calls,
    ):
        worker = runner.batch(check.SIZE).set_prefill_group(check.SIZE)
    picked = [k for k in calls if k.startswith("w3_") or k == "gather_vectors"]
    print("expert dispatch", key, picked[:3], len(picked), flush=True)
    return worker, {"experts": picked}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    check.options(cli)
    for key in ("root", "private", "repo", "folder"):
        cli.add_argument(key, type=Path)
    cli.set_defaults(git=True, profile=check.PROFILE)
    state.run(cli.parse_args(), protocol=check, capture=capture)
