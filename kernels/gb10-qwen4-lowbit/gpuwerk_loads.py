"""Audit two independent GPUwerk GB10 runs without executing downloaded code.

Keep only fixed-point numeric data from the aggregate measurements. Compare
the published mean of rates with the ratio of total tokens to total time.
"""

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from statistics import mean

import public_suite

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/qwen4-gb10/gb10-01/gpuwerk"
SOURCES = {
    "06/bench.py.txt": "4a5dd2e7cd0340728092e3ec5fa438eed8c16f46bc4cb6a9e28c2537d3133cbb",
    "06/qwen4-lcpp-q4-mtp.txt": "6a1b718fb741a6bfec4ce32d4c3123998ac4b0b84716a7e82952a51145a0915a",
    "06/qwen4-lcpp-q4.txt": "884cc9e14d19fb66c13447b29884455c60e7e96171d88bf2c1d1fc1441ed1237",
    "06/qwen4-run.sh.txt": "ff5c454285e8777e15d2994e9e171803f30f401b50039f7d6725d1d1cb5f0f6f",
    "06/qwen4-vllm-fp8-mtp3-nothink.txt": "a82d24b05ec1056d675b13ac051a53c3ec94067404675a2f55b4d3179195f6f8",
    "06/qwen4-vllm-fp8-mtp3.txt": "0bd70283b0ca28d0f120a7edd425bfca7a913030ac843260b51c674fc40435a0",
    "06/qwen4-vllm-fp8.txt": "12e12f536ff38d6cae47246ee5e21f24255b15f1ccf626db1fce5917d8c16102",
    "13/bench.py.txt": "4a5dd2e7cd0340728092e3ec5fa438eed8c16f46bc4cb6a9e28c2537d3133cbb",
    "13/lcpp-queue.sh.txt": "c2f4c0d955a6d0673457a95eb2f8a722959dcb269b844c624332acd17317e7fe",
    "13/lcpp-qwen4-gsq-iq2-s-mtp.txt": "4b67771e9dc108a974faf14783e30b9653faf91cb763d8a02d5e04ea86ae7741",
    "13/lcpp-qwen4-gsq-iq2-s.txt": "df9600a9ac4d0dde058a82ec0908aac51a3192cff29a8a0f0e1fbb8df40d28bb",
    "13/lcpp-qwen4-gsq-iq3-s-mtp.txt": "82efa58c29c14157dc8c57fb0c99f51cb810b2af70349d6fd948c41cc1413e4e",
    "13/lcpp-qwen4-gsq-iq3-s.txt": "254c1fc6736f475f7c238e988ee4fc953da3a7c878376cf41fb3a0958f316908",
    "13/lcpp-qwen4-gsq-iq3-xxs-mtp.txt": "38c0680e19cd3dfe653bfe79b320e8d919c7ce9760c649fc02bec8998d53055c",
    "13/lcpp-qwen4-gsq-iq3-xxs.txt": "f475f91f634fe61665953024390cb7d1c298466a518998cdfc59458d7575288e",
    "13/lcpp-qwen4-q4km-mtp.txt": "b96d400bdc10cb3a7e0e2ec4d980a15c9469b484531dbb211cfb854a6f317cdf",
    "13/lcpp-qwen4-q4km.txt": "35e0d5b3814bd4c7f86947a5a9c7ddccc56d7a8391c1ddbd7cccc0ab43e25fed",
}
BASE = "https://gpuwerk.com/assets/benchmarks/gb10-2026-12-"
LABELS = {
    "lcpp-qwen4-q4-mtp": "06/qwen4-lcpp-q4-mtp.txt",
    "lcpp-qwen4-q4": "06/qwen4-lcpp-q4.txt",
    "vllm-qwen4-fp8-mtp3-nothink": "06/qwen4-vllm-fp8-mtp3-nothink.txt",
    "vllm-qwen4-fp8-mtp3": "06/qwen4-vllm-fp8-mtp3.txt",
    "vllm-qwen4-fp8": "06/qwen4-vllm-fp8.txt",
    "lcpp-qwen4-gsq-iq2-s-mtp": "13/lcpp-qwen4-gsq-iq2-s-mtp.txt",
    "lcpp-qwen4-gsq-iq2-s": "13/lcpp-qwen4-gsq-iq2-s.txt",
    "lcpp-qwen4-gsq-iq3-s-mtp": "13/lcpp-qwen4-gsq-iq3-s-mtp.txt",
    "lcpp-qwen4-gsq-iq3-s": "13/lcpp-qwen4-gsq-iq3-s.txt",
    "lcpp-qwen4-gsq-iq3-xxs-mtp": "13/lcpp-qwen4-gsq-iq3-xxs-mtp.txt",
    "lcpp-qwen4-gsq-iq3-xxs": "13/lcpp-qwen4-gsq-iq3-xxs.txt",
    "lcpp-qwen4-q4km-mtp": "13/lcpp-qwen4-q4km-mtp.txt",
    "lcpp-qwen4-q4km": "13/lcpp-qwen4-q4km.txt",
}
COLUMNS = (
    "concurrency",
    "run",
    "requests",
    "failed",
    "tokens",
    "wall_cs",
    "aggregate_x10",
    "decode_x10",
    "median_first_ms",
)
EXPECTED = "a12ebe4411dc85e2bf248c26cf2282e5ac29914e2ddaab4d608a4e8fc66ab0ab"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def fixed(value, scale):
    check(type(value) in (Decimal, int), "Expected exact numeric field")
    x = value * scale
    check(int(x) == x, "Extra decimal places in log")
    return int(x)


def digest(rows):
    return hashlib.sha256(
        json.dumps(
            rows, separators=(",", ":"), sort_keys=True, allow_nan=False
        ).encode()
    ).hexdigest()


def read(root):
    for path, sha in SOURCES.items():
        check(
            hashlib.sha256((root / path).read_bytes()).hexdigest() == sha,
            "Changed GPUwerk source: " + path,
        )
    for day in ("06", "13"):
        public_suite.prompts(root / day / "bench.py.txt")
    rows = {}
    for name, path in LABELS.items():
        values = []
        for line in (root / path).read_text().splitlines():
            if not line.startswith('{"label"'):
                continue
            item = json.loads(line, parse_float=Decimal)
            check(item["label"] == name, "Unexpected server")
            values.append(
                [
                    *(item[k] for k in ("conc", "run", "n", "failed", "ctok")),
                    fixed(item["wall_s"], 100),
                    fixed(item["agg_tok_s"], 10),
                    fixed(item["decode_mean"], 10),
                    item["ttft_median_ms"],
                ]
            )
        rows[name] = values
    return rows


def schedule(name):
    widths = [1, 4, 16]
    if name in ("vllm-qwen4-fp8-mtp3", "vllm-qwen4-fp8"):
        widths.append(32)
    count = 2 if LABELS[name].startswith("06/") else 3
    return [(w, j) for w in widths for j in range(1, count + 1)]


def cases(width):
    return 12 if width < 16 else 2 * width


def audit(rows, *, pinned=True):
    check(set(rows) == set(LABELS), "Missing model")
    groups = requests = short = tokens = 0
    result = {}
    for name, logs in rows.items():
        expected = schedule(name)
        check(len(logs) == len(expected), "Incomplete concurrency series")
        by = {}
        for entry, (w, j) in zip(logs, expected, strict=True):
            check(
                len(entry) == len(COLUMNS) and all(type(v) is int for v in entry),
                "Invalid numeric record",
            )
            width, run, n, failed, count, cs, rate, decode, ttft = entry
            check(
                (width, run, n, failed) == (w, j, cases(w), 0),
                "Wrong requests, schedule or errors",
            )
            check(
                0 < count <= 512 * n and min(cs, rate, decode, ttft) > 0,
                "Invalid timings or token total",
            )
            # The logged wall time is rounded to 0.01 s, the rate to 0.1
            # tokens/s. Intersect the two rounding intervals exactly.
            check(
                (2 * cs - 1) * (2 * rate - 1)
                <= 4000 * count
                <= (2 * cs + 1) * (2 * rate + 1),
                "Inconsistent tokens, wall time and rate",
            )
            if count < 512 * n:
                check(name == "vllm-qwen4-fp8-mtp3-nothink", "Unexpected short total")
                short += 1
            groups += 1
            requests += n
            tokens += count
            by.setdefault(w, []).append(entry)
        result[name] = {}
        for w, items in by.items():
            tok = sum(i[4] for i in items)
            time = sum(i[5] for i in items)
            result[name][str(w)] = {
                "runs": len(items),
                "requests": sum(i[2] for i in items),
                "tokens": tok,
                "seconds": time / 100,
                "mean_rate": mean(i[6] for i in items) / 10,
                "pooled_rate": 100 * tok / time,
                "mean_decode": mean(i[7] for i in items) / 10,
                "mean_of_median_first_ms": mean(i[8] for i in items),
                "range": [min(i[6] for i in items) / 10, max(i[6] for i in items) / 10],
            }
    check(
        (groups, requests, short, tokens) == (106, 2160, 6, 1105285),
        "Wrong corpus totals",
    )
    if pinned:
        check(digest(rows) == EXPECTED, "Changed numeric observations")
    return result


def url(path):
    check(path in SOURCES, "Unknown source")
    return BASE + path


def write(p, d):
    p.write_text(json.dumps(d, sort_keys=True, indent=2, allow_nan=False) + "\n")


def inspect(folder, source=None, save=False):
    file = folder / "observations.json"
    table = folder / "summary.json"
    check(not save or source is not None, "Supply the original files with --write")
    if source is not None:
        rows = read(source)
        summary = audit(rows)
        if save:
            folder.mkdir(exist_ok=True, parents=True)
            write(file, {"columns": COLUMNS, "sha256": SOURCES, "values": rows})
            write(table, summary)
    saved = json.loads(file.read_text())
    check(
        set(saved) == {"columns", "sha256", "values"}
        and saved["columns"] == list(COLUMNS)
        and saved["sha256"] == SOURCES,
        "Changed labels or provenance",
    )
    if source is not None:
        check(rows == saved["values"], "Source and numeric record disagree")
    result = audit(saved["values"])
    check(
        digest(result) == digest(json.loads(table.read_text())), "Stale GPUwerk result"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--urls", action="store_true")
    a = parser.parse_args()
    if a.urls:
        for path in sorted(SOURCES):
            print(path, url(path))
        return
    data = inspect(a.folder, a.source, a.write)
    print("Verified 106 groups, 2160 requests, 1105285 tokens")
    for name, rows in data.items():
        print(
            name,
            *(
                f"{w}={r['mean_rate']:.2f}/{r['pooled_rate']:.2f}"
                for w, r in rows.items()
            ),
        )


if __name__ == "__main__":
    main()
