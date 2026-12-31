"""Switch decode implementations while reusing one set of K-ordered 84-way weights."""

import argparse
from contextlib import contextmanager
from pathlib import Path

import dual_model_run as source
import pair8_model_check as check


def shared_bank(a, nested, inputs, d):
    bank = source.load_banks(a, nested, inputs, d, keep_base=False)[check.ARM]
    return dict.fromkeys(check.TAGS, bank)


@contextmanager
def token_policy(nested, tag):
    # The prefill and token grids both use 4/8 warps. Only single-token
    # reconstruction inside the graph changes. Capture a new graph per pass.
    with (
        nested.lane_tables.single_route_tables(True),
        nested.lane_tables.quint_warps(token=check.WARPS, panel=check.WARPS),
        nested.lane_tables.quint_digits(tag),
    ):
        yield


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "folder", "words"):
        p.add_argument(name, type=Path)
    p.set_defaults(arm=check.ARM)
    source.driver.run(
        p.parse_args(), spec=check, load_banks=shared_bank, token_policy=token_policy
    )
