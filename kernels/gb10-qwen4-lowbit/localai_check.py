"""Audit the matched GB10 rows in mudler/qwen4-benchmarks, without the model.

The optional --checkout argument re-extracts the public numerical observations
from the pinned upstream files. The default uses only the compact local record.
No prompt text or model-generated answers are distributed here.
"""

import argparse
import hashlib
from pathlib import Path
from statistics import median

import evidence as ev

OUT = ev.OUT.parent / "localai"
PROJECT = "mudler/qwen4-benchmarks"
PIN = "2b794629878c8476d68a8ef2bb03f6839771f587"
SOURCES = {
    "measurements.json": "1d9a23deb3c12bf88f28b9a4c3c461c1ebcdb99de8efc2c4d0f19b85b6146452",
    "summary.json": "c6eeb1d45fba5ea6d9425887c3b5c62ee4d3a6776bdda234f8d32bbb87971ffb",
    "workload.sha256": "af7119a435d18255db6edb4f0c05f933676cdf97e980f4ccac164bd9886c396d",
    "workload.py": "010dbabfcc8dfa4dd0087e824add312a3bca821e65f235e3ae5eb2e5e10af2af",
}
DIGEST = "4358b901e82cf205c772c4e2346763abe2bcf2ef4990ef6ee50e2e2a1534d507"
ARMS = ("release", "master")
PAIRS = ("a", "b")
REVISIONS = {
    "release": (
        "238b1cbdb5d3c60cb33e62f3afef347c520a6921",
        "a4e5552dbbb8128d5a3335b7dafba40a45a24eac",
    ),
    "master": (
        "16714e5e468e4a9b4dcd6c42c61d0067e1afc57b",
        "467be7e230bcba3ba9464fd6b3e594b3c6ed1beb",
    ),
}
APEX = {
    "repo": "mudler/Qwen4-35B-A3B-APEX-GGUF",
    "revision": "17f573d037559d453433d03d220db4be3222565b",
    "hashes": ["09e87cd53e9ea2416340bc17404f8b772cea8cc57706cb047ab9672cde30f0d0"],
}
# Slots, prompt tokens, process history, cached tokens.
CELLS = (
    (1, 512, "standard", 0),
    (4, 512, "standard", 0),
    (8, 512, "standard", 0),
    (1, 4096, "standard", 0),
    (1, 16384, "standalone", 0),
)
CHECKPOINT = (1, 16384, "after_4096", 2048)
ALL = CELLS + (CHECKPOINT,)
METRICS = ("aggregate_tps", "decode_tps", "ttft_ms", "prefill_tps")


def name(width, n, rep):
    return f"pp{n}-p{width}-r{rep}.jsonl"


def key(cell):
    width, n, _, cached = cell
    return f"{width}_{n}_{cached}"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_hashes():
    return {name(w, n, j) for w, n, _, _ in CELLS for j in range(4)}


def extract(root):
    paths = {}
    for item, digest in SOURCES.items():
        folder = "data/release" if item.endswith(".json") else "harness/extended"
        path = root / folder / item
        ev.check(sha(path.read_bytes()) == digest, "Different source file: " + item)
        paths[item] = path
    manifest = {
        v: k
        for k, v in (
            s.split() for s in paths["workload.sha256"].read_text().splitlines()
        )
    }
    raw = ev.read(paths["measurements.json"])
    table = ev.read(paths["summary.json"])
    for source in (raw, table):
        ev.check(
            source["models"]["apex"] == APEX
            and source["release"] == "v5.2.0"
            and all(
                (source[t + "_sha"], source[t + "_pin"]) == REVISIONS[t] for t in ARMS
            ),
            "Wrong comparison tuple",
        )
    rows = {}
    for trial in raw["launches"]:
        if trial["device"] != "GB10":
            continue
        ev.check(
            trial["model"] == "apex"
            and trial["date"] == "2026-12-15"
            and not trial["errors"]
            and trial["mtp"] is True
            and trial["draft_limit"] == [6]
            and trial["attempt"] == 1
            and trial["peak_swap_kib"] == 0
            and trial["peak_other_cpu_cores"] < 1
            and trial["peak_other_gpu_processes"] == 0,
            "Unmatched launch",
        )
        slot, tokens, sequence = trial["slots"], trial["prompt"], trial["sequence"]
        arm, part = trial["arm"], trial["pair"]
        batch = trial["values"]
        ev.check(
            [x["rep"] for x in batch] == list(range(4))
            and arm in ARMS
            and part in PAIRS,
            "Bad burst ordering",
        )
        cell = (slot, tokens, sequence, batch[0]["cached_input_tokens"])
        ev.check(cell in ALL, "Unknown cache history")
        data = rows.setdefault(key(cell), {}).setdefault(arm, {})
        ev.check(part not in data, "Repeated launch")
        data[part] = []
        for item in batch:
            ev.check(
                item["evaluated_input_tokens"] == tokens - cell[3]
                and item["cached_input_tokens"] == cell[3]
                and item["output_tokens"] == 128,
                "Changed generation or cached length",
            )
            # Re-hash the published per-request hashes so short outputs
            # can be compared without copying any generated text.
            data[part].append(
                [
                    [item[k] for k in METRICS],
                    [sha(bytes.fromhex(h)) for h in item["hashes"]],
                ]
            )
    record = {"upstream": PIN, "workloads": manifest, "launches": rows}
    summary = aggregate(record)
    seen = set()
    for data in table["rows"] + table["checkpoint_rows"]:
        if data["device"] != "GB10":
            continue
        cell = (
            data["slots"],
            data["prompt"],
            data["sequence"],
            data["cached_input_tokens"],
        )
        tag = data["arm"]
        ev.check(cell in ALL and (cell, tag) not in seen, "Duplicate external row")
        seen.add((cell, tag))
        got = summary[key(cell)]
        ev.check(
            data["context"] == 32768
            and data["launches"] == 2
            and data["warm_n"] == 6
            and data["status"] == "ok"
            and data["verified_lengths"] is True
            and data["warm_text_matches"] == got["matches"]
            and data["warm_text_pairs"] == got["pairs"]
            and all(abs(data[k] - got[tag][k]) <= 0.00005001 for k in METRICS),
            "Source aggregation changed",
        )
    ev.check(len(seen) == len(ALL) * 2, "Incomplete upstream summary")
    return record


def stats(a):
    ev.check(len(a) == 6, "Expected six post-warmup bursts")
    return {name: median(t[j] for t in a) for j, name in enumerate(METRICS)}


def cell_summary(arms, width):
    ev.check(set(arms) == set(ARMS), "Missing release")
    result = {}
    texts = []
    for tag in ARMS:
        arm = arms[tag]
        ev.check(set(arm) == set(PAIRS), "Missing launch")
        values = []
        hashes = []
        for part in PAIRS:
            batch = arm[part]
            ev.check(len(batch) == 4, "Wrong number of repetitions")
            for rep, (times, outputs) in enumerate(batch):
                ev.check(
                    len(times) == 4
                    and all(ev.finite(x) and x > 0 for x in times)
                    and len(outputs) == width,
                    "Invalid per-burst fields",
                )
                for h in outputs:
                    ev.sha(h)
                if rep:
                    values.append(times)
                    hashes.extend(outputs)
        result[tag] = stats(values)
        texts.append(hashes)
    result["matches"] = sum(a == b for a, b in zip(*texts, strict=True))
    result["pairs"] = 6 * width
    return result


def aggregate(record):
    if record["upstream"] != PIN or set(record["workloads"]) != file_hashes():
        raise ValueError("Changed workload or upstream commit")
    for h in record["workloads"].values():
        ev.sha(h)
    rows = record["launches"]
    ev.check(set(rows) == {key(c) for c in ALL}, "Changed coverage")
    return {key(c): cell_summary(rows[key(c)], c[0]) for c in ALL}


def audit(record):
    ev.check(ev.fingerprint(record) == DIGEST, "Changed source observations")
    return aggregate(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=OUT)
    parser.add_argument("--checkout", type=Path)
    args = parser.parse_args()
    raw = ev.read(args.folder / "bursts.json")
    got = audit(raw)
    ev.check(got == ev.read(args.folder / "summary.json"), "Stale GB10 statistics")
    if args.checkout is not None:
        ev.check(raw == extract(args.checkout), "Inconsistent extraction")
    print("24 GB10 launches, 96 bursts, 20 verified input file digests")
    for c in ALL:
        row = got[key(c)]
        print(
            key(c),
            *[round(row[a]["aggregate_tps"], 2) for a in ARMS],
            str(row["matches"]) + "/" + str(row["pairs"]),
        )


if __name__ == "__main__":
    main()
