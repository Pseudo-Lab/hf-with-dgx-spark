"""Cross-check request durations against original directory and response timestamps.

Default: verify archived relative stamps and source bytes without using checkout
timestamps. Rescanning needs the two original measurement directories and GNU stat.
"""

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path

import audit
import tasks

BASE = audit.FOLDER.parent
CAPTURE = BASE / "product-file-times.csv"
CHECKSUM = "df7e9fbf0be11b9f18bc1f9cd4a0386223318ec2724d72fc33a6920952778b7e"
SOURCES = ("products", "product-updates")
COLUMNS = (
    "attempt",
    "model_ns",
    "outer_ns",
    "directory_birth_ns",
    "response_birth_ns",
    "response_write_ns",
    "tokens_write_ns",
    "assessment_write_ns",
    "until_response_ns",
    "outside_model_ns",
    "response_sha256",
    "tokens_sha256",
    "assessment_sha256",
)
EPOCH = dt.datetime(1970, 1, 1)


def timestamp(text):
    match = re.fullmatch(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\.(\d{9}) \+0000", text)
    if not match:
        raise ValueError("Need original creation times from GNU stat in UTC")
    span = dt.datetime.fromisoformat(match[1]) - EPOCH
    return (86400 * span.days + span.seconds) * 10**9 + int(match[2])


def stamps(files):
    data = subprocess.check_output(
        ["stat", "--printf=%w|%y\\n", "--", *files],
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "TZ": "UTC0"},
        text=True,
    )
    result = [tuple(map(timestamp, s.split("|"))) for s in data.splitlines()]
    audit.check(
        len(result) == len(files) and all(len(x) == 2 for x in result),
        "Missing timestamps",
    )
    return result


def hashfile(path):
    return tasks.digest(path.read_bytes())


def records(root, arm, handoff):
    run = json.loads((root / arm / "run.json").read_bytes())
    audit.check(run["finished"] and run["arm"] == arm, "Wrong product process")
    for attempt in run["attempts"]:
        case = attempt["case"]
        audit.check(case in tasks.CASES, "Unexpected case")
        rel = Path(arm) / case
        if not handoff:
            turn = attempt["turn"]
            audit.check(type(turn) is int and turn in (1, 2, 3), "Invalid turn")
            rel = rel / f"r{turn}"
        home = root / rel
        files = [
            home,
            home / "response.txt",
            home / "tokens.json",
            home / "browser/assessment.json",
        ]
        data = json.loads(files[2].read_bytes())
        digests = list(map(hashfile, files[1:]))
        audit.check(
            digests == [data["response"], attempt["raw"], attempt["assessment"]],
            "Changed files",
        )
        model = data["timing"]["total_ns"]
        outer = data["outer_ns"] if handoff else None
        audit.check(
            type(model) is int
            and model > 0
            and (not handoff or type(outer) is int and model <= outer),
            "Bad clock",
        )
        yield (
            SOURCES[int(handoff)] + "/" + rel.as_posix(),
            model,
            outer,
            digests,
            files,
        )


def compose(directories, archived=None):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    count = 0
    distinct = set()
    for handoff, root in enumerate(directories):
        for arm in audit.ARMS:
            items = list(records(root, arm, handoff))
            audit.check(
                len(items) == (3 if handoff else 8 if arm == "sparkles" else 9),
                "Missing attempts",
            )
            if archived is None:
                files = [p for *_, paths in items for p in paths]
                ts = stamps(files)
                zero = ts[0][0]
            latest = 0
            for i, (key, total, outer, digests, _) in enumerate(items):
                if archived is None:
                    a, b, c, d = ts[i * 4 : i * 4 + 4]
                    clocks = [t - zero for t in (a[0], b[0], b[1], c[1], d[1])]
                else:
                    obj = archived[count]
                    clocks = [int(obj[k]) for k in COLUMNS[3:8]]
                start, born, saved, tokens, score = clocks
                audit.check(
                    key not in distinct
                    and (i > 0 or start == 0)
                    and latest <= start < born <= saved <= tokens <= score,
                    "Unexpected file order",
                )
                duration = saved - start
                audit.check(
                    duration >= (outer or total), "Duration outside the file interval"
                )
                latest = score
                distinct.add(key)
                writer.writerow(
                    [key, total, outer, *clocks, duration, duration - total, *digests]
                )
                count += 1
    audit.check(count == 71, "Incomplete measurement folders")
    return out.getvalue().encode("ascii")


def verify(data, folders=None, checksum=CHECKSUM):
    reader = csv.DictReader(io.StringIO(data.decode("ascii")))
    archived = list(reader)
    audit.check(
        reader.fieldnames == list(COLUMNS) and len(archived) == 71,
        "Incomplete file observations",
    )
    dirs = folders if folders is not None else tuple(BASE / k for k in SOURCES)
    audit.check(
        compose(dirs, archived) == data, "Inconsistent file intervals or source hashes"
    )
    audit.check(
        hashlib.sha256(data).hexdigest() == checksum, "Unrecognized file observations"
    )
    return archived


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument(
        "--originals",
        type=Path,
        nargs=2,
        metavar=("PRODUCTS", "HANDOFF"),
        help="Compare GNU stat on the original GB10 directories only",
    )
    cmd.add_argument(
        "--export",
        type=Path,
        help="With --originals, write observations to a new file for a separate run",
    )
    args = cmd.parse_args()
    if args.export is not None:
        if not args.originals:
            cmd.error("Need --originals")
        content = compose(args.originals)
        with args.export.open("xb") as f:
            f.write(content)
        print(hashlib.sha256(content).hexdigest(), args.export.name)
        return
    data = CAPTURE.read_bytes()
    rows = verify(data)
    if args.originals:
        audit.check(
            compose(args.originals) == data,
            "Different original filesystem observations",
        )
    gaps = [int(x["outside_model_ns"]) for x in rows]
    print(
        f"{len(gaps)} original file intervals, outside model {min(gaps)} to {max(gaps)} ns"
    )


if __name__ == "__main__":
    main()
