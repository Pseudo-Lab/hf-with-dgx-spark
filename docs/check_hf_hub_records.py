"""Exercise local and Hub-format files with an installed kernels checkout.

Run a separate process for each CLI build. Only temporary files are written.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compare(folder, original, *, attention=False, vectors=False, panels=False):
    from check_hf_benchmark import EXPANDED, FUSED, VECTORIZED, WIDE
    from kernels._internals.cli.benchmark_compare import Status, compare_records
    from kernels._internals.cli.benchmark_results import (
        load_records,
        read_records,
        records_to_jsonl,
    )

    files = sorted(folder.glob("*/*/observations.jsonl"))
    check(len(files) == 8, "Expected two builds of the CLI and four packages")
    count = rejected = objects = 0
    seen = set()
    with TemporaryDirectory() as tmp:
        paths = []
        for i, path in enumerate(files):
            rows = read_records(path)
            check(
                rows == read_records(path.with_name("timing.json")),
                "CLI JSON output changed",
            )
            check(
                rows and all(x["verified"] is True for x in rows), "Unverified workload"
            )
            for x in rows:
                key = (path.parent.name, x["benchmark"], x["workload"])
                check((path.parents[1].name, key) not in seen, "Duplicate workload")
                seen.add((path.parents[1].name, key))
            hub = Path(tmp) / f"hub-{i}.jsonl"
            hub.write_bytes(records_to_jsonl(rows))
            encoded = [json.loads(line) for line in hub.read_text().splitlines()]
            check(len(rows) == len(encoded), "Row loss")
            for x, y in zip(rows, encoded, strict=True):
                for field in ("params", "hardware"):
                    if x[field] is not None:
                        check(
                            isinstance(y[field], str)
                            and json.loads(y[field]) == x[field],
                            field,
                        )
                        objects += 1
            count += len(rows)
            try:
                recovered = read_records(hub)
            except ValueError as exc:
                if not original or "expected a dict, got str" not in str(exc):
                    raise
                rejected += 1
                continue
            check(rows == recovered, "Different local and Hub records")
            comparison = compare_records(rows, recovered)
            check(
                not comparison.context_mismatches
                and len(comparison.workloads) == len(rows)
                and all(
                    item.status == Status.UNCHANGED for item in comparison.workloads
                ),
                "Changed median, context or workload key",
            )
            paths.extend([path, hub])
        cases = (
            WIDE
            if panels
            else VECTORIZED
            if vectors
            else FUSED
            if attention
            else EXPANDED
        )
        expected = {
            (variant, (name, *work.split(".")))
            for variant in ("stock", "exact")
            for name, listing in cases.items()
            for work in listing.split()
        }
        check(count == len(expected) and seen == expected, "Different workload set")
        if original:
            check(rejected > 0, "No reproducible rejection")
        else:
            ds = load_records(paths)
            check(ds.num_rows == 2 * count and all(ds["verified"]), "Dataset load")
            print(f"Loaded {ds.num_rows} rows across both encodings")
    print(
        f"{count} records, {objects} JSON objects, {rejected} of {len(files)} files rejected"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--original",
        action="store_true",
        help="Expect the upstream reader to reject Hub rows",
    )
    versions = p.add_mutually_exclusive_group()
    versions.add_argument(
        "--vectors",
        action="store_true",
        help="Also expect vector layouts, paired experts and live routing",
    )
    versions.add_argument(
        "--attention",
        action="store_true",
        help="Also expect fused attention and wide output projections",
    )
    versions.add_argument(
        "--panels", action="store_true", help="Expect all 49 workloads"
    )
    args = p.parse_args()
    compare(
        args.folder,
        args.original,
        attention=args.attention,
        vectors=args.vectors,
        panels=args.panels,
    )
