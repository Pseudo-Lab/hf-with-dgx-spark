"""Rebuild client-side speed and bit checks for the five raw LocalAI inputs."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import median

import context_check as ctx
import evidence as ev
import localai_check as peer
import localai_inputs as inputs
import retrieval_check
import search_check

OUT = ev.OUT.parent / "raw-http"
SOURCE = ctx.SOURCES | {
    "localai_check.py",
    "localai_inputs.py",
    "localai_loopback.py",
    "spark_loopback.py",
    "spark_http_run.py",
    "logit_stream.py",
    "raw_http_run.py",
    "raw_http_check.py",
}
NATIVE, DENSE, W3 = ctx.REFERENCE, ctx.DENSE, "ring-mid"
PROFILES = (NATIVE, DENSE, W3)
ORDER = tuple(peer.key(c) for c in peer.CELLS)
BANDS = {"one": (ORDER[0],), "many": ORDER[1:3], "long": ORDER[3:]}
CAPACITY = {"one": 32768, "many": 2048, "long": 32768}
ARMS = ("a", "b")
LIMIT = inputs.LIMIT
KEYS = ("aggregate_tps", "decode_tps", "ttft_ms")


def members(band):
    return [cell for cell in peer.CELLS if peer.key(cell) in BANDS[band]]


def names(cell):
    return [peer.name(*cell[:2], rep) for rep in range(4)]


def schedule(band):
    # Keep the warmup at the front of each of two rounds. Reverse only the cells.
    return [
        [arm, name]
        for arm, cells in (("a", members(band)), ("b", members(band)[::-1]))
        for cell in cells
        for name in names(cell)
    ]


def identity(a, profile):
    ref = ev.read(a.records / "reference.json")
    ev.validate(ref, ref)
    if profile != W3:
        return ref, ref, None
    _, target, _, sha = ctx.common.references(a, profile)
    return ref, target, sha


def config(profile, band):
    ev.check(profile in PROFILES and band in BANDS, "Unexpected raw configuration")
    if profile == NATIVE:
        return {"native": True}
    one = band != "many"
    return {
        "capacity": CAPACITY[band],
        "settings": ctx.common.settings(profile, "rust"),
        "group": 1 if one else 4,
        "draft": ctx.policy(DENSE) if one else None,
        "depth": 7 if one else None,
        "bits": [8, 4] if one else None,
        "series": one,
    }


def record_name(profile, band):
    return f"{profile}-{band}.json"


def inspect_proof(q, length):
    n = q["tokens"]
    ev.check(
        type(n) is int
        and 2 <= n <= LIMIT
        and type(q["eos"]) is bool
        and (q["eos"] or n == LIMIT),
        "Truncated or invalid generation",
    )
    ev.sha(q["output"])
    ev.sha(q["logits"])
    ev.cache_size(q["cache"], length + n - 1)
    return n


def integer(x):
    return type(x) is int and x > 0


def observe(row, prompt, q, wall):
    n = inspect_proof(q, prompt["count"])
    start, elapsed, stamps = row["start"], row["elapsed"], row["chunks"]
    ev.check(
        integer(wall)
        and type(start) is int
        and start >= 0
        and integer(elapsed)
        and start + elapsed <= wall
        and isinstance(stamps, list)
        and 2 <= len(stamps) <= n + 1
        and all(map(integer, stamps))
        and sorted(stamps) == stamps
        and stamps[0] < stamps[-1] <= elapsed,
        "Invalid nonempty text timestamps",
    )
    ev.check(
        row["usage"]
        == {
            "prompt_tokens": prompt["count"],
            "completion_tokens": n,
            "total_tokens": prompt["count"] + n,
        }
        and all(integer(x) for x in row["usage"].values())
        and row["finish"] == ("stop" if q["eos"] else "length")
        and row["input"] == prompt["ids"]
        and row["output"] == q["output"]
        and row["text"] == row["decoded"],
        "HTTP prompt, generation, finish, bytes or usage changed",
    )
    ev.sha(row["text"])
    return {
        "tokens": n,
        "ttft_ms": stamps[0] / 1e6,
        "decode_tps": (n - 1) * 1e9 / (stamps[-1] - stamps[0]),
        "max_gap_ms": max(b - a for a, b in itertools.pairwise(stamps)) / 1e6,
        "digest": peer.sha(bytes.fromhex(row["text"])),
    }


def burst(record, meta, gold):
    clients = record["clients"]
    ev.check(
        len(clients) == len(meta) == len(gold) and len(meta) in (1, 4, 8),
        "Wrong cohort",
    )
    rows = [
        observe(c, p, q, record["wall"])
        for c, p, q in zip(clients, meta, gold, strict=True)
    ]
    elapsed = max(c["start"] + c["elapsed"] for c in clients) - min(
        c["start"] for c in clients
    )
    count = sum(r["tokens"] for r in rows)
    return {
        "aggregate_tps": count * 1e9 / elapsed,
        "ttft_ms": median(r["ttft_ms"] for r in rows),
        "decode_tps": median(r["decode_tps"] for r in rows),
        "worst_gap_ms": max(r["max_gap_ms"] for r in rows),
        "length": count == len(clients) * LIMIT,
        "tokens": count,
        "text": [r["digest"] for r in rows],
    }


def aggregate(cell, observed, peer_rows):
    key = peer.key(cell)
    warm = []
    excluded = []
    matches = dict.fromkeys(peer.ARMS, 0)
    ok = True
    for arm in ARMS:
        for i, name in enumerate(names(cell)):
            item = observed[arm, name]
            ok &= item["length"]
            (warm if i else excluded).append(item)
            if i:
                for k in peer.ARMS:
                    external = peer_rows[key][k][arm][i][1]
                    matches[k] += sum(
                        a == b for a, b in zip(item["text"], external, strict=True)
                    )
    stats = {k: median(x[k] for x in warm) for k in KEYS}
    external = peer.cell_summary(peer_rows[key], cell[0])
    return {
        "median": stats,
        "range": {k: [min(x[k] for x in warm), max(x[k] for x in warm)] for k in KEYS},
        "worst_gap_ms": max(r["worst_gap_ms"] for r in warm),
        "full_length": ok,
        "tokens": sum(x["tokens"] for x in warm),
        "excluded": sum(x["tokens"] for x in excluded),
        "text_matches": matches,
        "pairs": cell[0] * 6,
        "vs_peer": {
            arm: {k: stats[k] / external[arm][k] for k in KEYS} for arm in peer.ARMS
        }
        if ok
        else None,
    }


def validate(d, a, profile, band, release, native=None):
    peer.audit(release)
    base, target, cache = identity(a, profile)
    retrieval_check.provenance(d, base, SOURCE, a.git, builds=search_check.BUILDS)
    inputs.verify(d["inputs"])
    cfg = config(profile, band)
    files = [name for cell in members(band) for name in names(cell)]
    ev.check(
        d["profile"] == profile
        and d["band"] == band
        and d["revision"] == target["revision"]
        and d["release"] == peer.DIGEST
        and d["tokenizer"] == inputs.TOKENIZER
        and d["config"] == cfg
        and d["cache"] == cache
        and d["traces"] == ev.fingerprint(target["traces"])
        and d["limit"] == LIMIT
        and len({v["kernel"]["commit"] for v in d["build"].values()}) == 1
        and integer(d["peak"])
        and list(d["proof"]) == files,
        "Changed source, execution, workload or order",
    )
    control = None
    link = None
    if profile == DENSE:
        ev.check(
            native is not None
            and native["profile"] == NATIVE
            and native["band"] == band,
            "Native baseline required",
        )
        control = native["proof"]
        link = native["verified"]
    if profile == W3:
        control = d["direct"]
        ev.check(isinstance(control, dict), "Missing independent serial W3")
    else:
        ev.check(d["direct"] is None, "Unrequested serial W3")
    ev.check(
        d["baseline"] == link and (control is None or control == d["proof"]),
        "Different logits, output, cache or reference",
    )
    seen = {}
    total = 0
    for name in files:
        for prompt, q in zip(d["inputs"][name], d["proof"][name], strict=True):
            total += inspect_proof(q, prompt["count"])
            ev.check(
                seen.setdefault(prompt["ids"], q) == q, "Output changed with more slots"
            )
    result = {
        "proof": {
            "requests": sum(len(d["proof"][k]) for k in files),
            "unique": len(seen),
            "tokens": total,
            "logits": total * ev.V,
        },
        "peak": d["peak"],
    }
    if profile == NATIVE:
        ev.check(
            d["runs"] == [] and d["graphs"] == [], "Timed or modified native proof"
        )
        return result
    ev.check(
        d["graphs"] == [c[0] for c in members(band)]
        and d["prefill_bytes"] == ctx.common.greedy_check.RESIDENT,
        "Changed workers or prefill weights",
    )
    ev.check(
        [[r["round"], r["name"]] for r in d["runs"]] == schedule(band),
        "Partial or reordered HTTP run",
    )
    rows = {}
    archive = {}
    for r in d["runs"]:
        name = r["name"]
        item = burst(r, d["inputs"][name], d["proof"][name])
        ev.check(
            archive.setdefault(name, item["text"]) == item["text"],
            "Unstable served text",
        )
        rows[r["round"], name] = item
    result["cells"] = {
        peer.key(c): aggregate(c, rows, release["launches"]) for c in members(band)
    }
    return result


def review(a):
    release = ev.read(a.release)
    result = {}
    for band in a.bands:
        ref = (
            ev.read(a.folder / record_name(NATIVE, band))
            if NATIVE in a.profiles or DENSE in a.profiles
            else None
        )
        if ref is not None:
            result[record_name(NATIVE, band)] = validate(ref, a, NATIVE, band, release)
        for profile in (DENSE, W3):
            if profile in a.profiles:
                name = record_name(profile, band)
                d = ev.read(a.folder / name)
                result[name] = validate(d, a, profile, band, release, ref)
    return result


def options(p):
    ctx.common.q.args(p)
    p.add_argument("--release", type=Path, default=peer.OUT / "bursts.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--bands", nargs="+", choices=BANDS, default=list(BANDS))
    p.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES))
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    options(p)
    a = p.parse_args()
    result = review(a)
    full = a.bands == list(BANDS) and a.profiles == list(PROFILES)
    if a.write:
        ev.check(full, "Only the complete study can update the summary")
        (a.folder / "summary.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    if full:
        ev.check(
            result == ev.read(a.folder / "summary.json"), "Different burst summary"
        )
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
