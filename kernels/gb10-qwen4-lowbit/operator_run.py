"""Run one Korean operator panel per fresh complete-model process."""

import argparse
from pathlib import Path

import addition_run
import operator_check as check

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.OPTIONS(p)
    for k in ("root", "private", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("profile", choices=check.prior.PROFILES)
    p.set_defaults(git=True)
    addition_run.run(p.parse_args(), suite=check)
