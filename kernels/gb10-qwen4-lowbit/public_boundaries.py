"""Audit four external GB10 comparisons. Optionally verify the original Git blobs.

Nothing from a peer repository is executed. Only run with --download into
an empty directory to fetch the four public UTF-8 README files.
"""

import argparse
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen

import evidence as ev

INPUTS = {
    "strict": [
        "CharAzinabulu0079/hibana-qwen4-lossless",
        "5e9787478bb7202baf30a51697836e9d42420c5f",
        "88c198e570e3ec7103777bfc59578a4ef3b3a927",
    ],
    "thin": [
        "piotrkosecki/thin-qwen4-gb10",
        "de0473512fc82fa77d503b2773a96ef2611d3599",
        "3fb066dc332c6d94364afd21e64646f54bb00773",
    ],
    "kern": [
        "pegainfer-project/kern-qwen4-35b",
        "d0749548f2a2a2e88d5d43baf35df4e0c4857671",
        "610243ac68c56c1d1c8f593ac5b7fbca25874642",
    ],
    "native": [
        "sunshinejnjn/qwen4-sm121a-native",
        "990830e8ffcb6d1fc754515a7fdccafec9fdbd1a",
        "47f49dd16f84cae58bf54d7d54bc51c5aea6eb0a",
    ],
}
OUT = ev.OUT.parent / "community/verification.json"
# 1-based line -> zero-based cell and the number of leading measurements.
TABLES = {
    "strict": {26: [(2, 2)], 27: [(2, 2)], 28: [(2, 1)], 29: [(2, 1)]},
    "thin": {13: [(1, 1), (2, 1), (3, 1)], 14: [(1, 1), (2, 1), (3, 1)]},
    "kern": {24: [(4, 3)], 25: [(4, 3)]},
    "native": {
        274: [(1, 1), (2, 1), (3, 1)],
        275: [(1, 1), (2, 1), (3, 1)],
        277: [(1, 1), (2, 1), (3, 1)],
    },
}
DIGEST = "a9db487e081264345cc7fec9a4a33f5068d835c196ff5a61983ff9038574c7d9"


def extract(raw, key):
    repo, commit, blob = INPUTS[key]
    # Git object identity matches the independently retrieved file metadata.
    stamp = hashlib.sha1(
        f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False
    ).hexdigest()
    ev.check(stamp == blob, "Different README blob for " + key)
    lines = raw.decode("utf-8").splitlines()
    values = {}
    for index, fields in TABLES[key].items():
        cells = lines[index - 1].split("|")[1:-1]
        result = []
        for cell, n in fields:
            data = re.findall(r"[0-9]+\.[0-9]+", cells[cell])
            ev.check(len(data) >= n, "Missing reported metric")
            result.extend(map(float, data[:n]))
        values[str(index)] = result
    return {
        "repository": repo,
        "commit": commit,
        "blob": blob,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "by_line": values,
    }


def verify(data):
    ev.check(ev.fingerprint(data) == DIGEST, "Different peer rows")
    for key, (repo, rev, blob) in INPUTS.items():
        row = data[key]
        ev.check(
            (row["repository"], row["commit"], row["blob"]) == (repo, rev, blob)
            and list(row["by_line"]) == list(map(str, TABLES[key])),
            "Changed peer or table order",
        )
        ev.sha(row["sha256"])
    thin, stock = data["thin"]["by_line"].values()
    native = data["native"]["by_line"]
    print(
        "Thin Qwen vs stock MTP (%)",
        [round(100 * (x / y - 1), 2) for x, y in zip(thin, stock, strict=True)],
    )
    print(
        "Native best DFlash vs MTP c8 rate / first token (%)",
        [round(100 * (native[k][-1] / native[k][1] - 1), 2) for k in ("274", "275")],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--readmes", type=Path)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if args.download:
        if not args.readmes or (args.readmes.exists() and any(args.readmes.iterdir())):
            p.error("Choose a new --readmes directory for downloads")
        args.readmes.mkdir(parents=True, exist_ok=True)
        for name, (repo, rev, _) in INPUTS.items():
            url = f"https://raw.githubusercontent.com/{repo}/{rev}/README.md"
            with urlopen(url, timeout=30) as f:
                raw = f.read(2**20)
            extract(raw, name)
            with (args.readmes / (name + ".md")).open("xb") as dest:
                dest.write(raw)
    data = ev.read(OUT)
    verify(data)
    if args.readmes:
        for key in INPUTS:
            ev.check(
                extract((args.readmes / (key + ".md")).read_bytes(), key) == data[key],
                "Different measured fields",
            )
        print("Matched four original files")


if __name__ == "__main__":
    main()
