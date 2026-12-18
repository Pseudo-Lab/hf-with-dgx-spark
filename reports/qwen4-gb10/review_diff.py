"""Browse the committed PR by topic, independently of web diff limits."""

import argparse
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
BASE = "9499968bf41cad2ba41a6a98c3aa767997fa02d7"
AREAS = (
    "attention",
    "decode",
    "tests",
    "studies",
    "hf",
    "reports",
    "records",
    "ptx",
    "project",
)
SIZE = 12


def area(path):
    """Partition paths once, keeping raw evidence and PTX out of the source list."""
    p = PurePosixPath(path)
    if p.is_relative_to("reports/qwen4-gb10/gb10-01"):
        return "records"
    if p.is_relative_to("reports"):
        return "reports"
    if p.is_relative_to("docs"):
        return "hf"
    if p.is_relative_to("experiments"):
        return "studies"
    if len(p.parts) >= 2 and p.is_relative_to("kernels"):
        if p.suffix == ".ptx":
            return "ptx"
        if "benchmarks" in p.parts or "benchmark" in p.parts:
            return "hf"
        if "tests" in p.parts or p.name.startswith("test_"):
            return "tests"
        if p.suffix == ".md":
            return "reports"
        if p.parts[1] in ("gb10-qwen4-attention", "gb10-rmsnorm-gated"):
            return "attention"
        if len(p.parts) >= 3 and (
            p.parts[2] in ("src", "torch-ext", "csrc")
            or p.name
            in (
                "generate.py",
                "spark_local.py",
                "build.toml",
                "Cargo.toml",
                "Cargo.lock",
            )
        ):
            return "decode"
        return "studies"
    return "project"


def pages(paths):
    rows = defaultdict(list)
    for path in sorted(paths):
        rows[area(path)].append(path)
    return {
        key: [rows[key][i : i + SIZE] for i in range(0, len(rows[key]), SIZE)]
        for key in AREAS
        if rows[key]
    }


def git(*args, capture=True):
    return subprocess.run(
        ["git", "--no-pager", "--literal-pathspecs", *args],
        cwd=ROOT,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
        stdout=subprocess.PIPE if capture else None,
        check=True,
    ).stdout


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--since", default=BASE, help="Base commit ID, default PR #1 base"
    )
    parser.add_argument(
        "--contains", default="", help="Literal substring in the relative path"
    )
    parser.add_argument("--area", choices=AREAS, help="List the paths in one area")
    parser.add_argument("--page", type=int, help="One-based page, up to 12 files")
    parser.add_argument(
        "--diff", action="store_true", help="Print that page's full diff"
    )
    args = parser.parse_args(argv)
    if not re.fullmatch("[0-9a-fA-F]{7,40}", args.since):
        parser.error("Use the hexadecimal ID of a local base commit")
    if args.page is not None and (not args.area or args.page < 1):
        parser.error("Use --area and a page number of at least one")
    if args.diff and args.page is None:
        parser.error("--diff requires --area and --page")
    try:
        base, head = (
            git("rev-parse", "--verify", rev + "^{commit}").strip().decode("ascii")
            for rev in (args.since, "HEAD")
        )
        opts = ["diff", "--no-textconv", "--no-ext-diff", "--no-renames"]
        data = git(*opts, "--name-only", "-z", base, head, "--")
        paths = [os.fsdecode(f) for f in data.split(b"\0") if f]
        paths = [f for f in paths if args.contains in f]
        groups = pages(paths)
        if not args.area:
            print(f"{base}..{head}   {len(paths)} files")
            for key, parts in groups.items():
                print(f"{key:12} {sum(map(len, parts)):4} files  {len(parts):3} pages")
            return
        rows = groups.get(args.area, [])
        if args.page is not None and args.page > len(rows):
            parser.error(f"{args.area} contains {len(rows)} pages")
        if args.diff:
            git(*opts, base, head, "--", *rows[args.page - 1], capture=False)
            return
        for i, chunk in enumerate(rows, start=1):
            if args.page is None or i == args.page:
                print(f"{args.area} {i}/{len(rows)}")
                for path in chunk:
                    print(path if path.isprintable() else repr(path))
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(
            f"Cannot read the local Git history. Check the base and full clone. {exc}"
        )


if __name__ == "__main__":
    main()
