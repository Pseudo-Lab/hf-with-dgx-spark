"""Check the served GB10 workload, exact token stream, HTTP usage and client times."""

import argparse
import hashlib
import itertools
import json
import subprocess
from math import ceil
from pathlib import Path
from statistics import mean, median

import evidence as ev
import gpuwerk32_check as peer
import retrieval_check
import search_check
import state_vector_check as study

OUT = study.OUT.parent / "spark-http"
FUSED = "fused"
FUSION = OUT.parent / "spark-fused"
JOINED = ("joined-triton", "joined-rust")
JOIN = OUT.parent / "spark-join"
CHUNKED = ("chunk-triton", "chunk-rust")
CHUNK = OUT.parent / "spark-chunk"
SHARED = JOINED + CHUNKED
LOWBIT = "0c5bc999a2e17434ddd9e0ae7e4fb0b7dd7de36a25944d2772fdf9179835057e"
SOURCES = study.SOURCES | {
    "spark_loopback.py",
    "spark_http_run.py",
    "spark_http_check.py",
    "logit_stream.py",
}
WIDTH = 32
LIMIT = 512
N = 128
ORDER = (("direct", 1), ("http", 1), ("http", 2), ("direct", 2))


def options(p):
    study.options(p)
    p.add_argument("--sweep", type=Path, default=study.TILED)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--chunks",
        action="store_true",
        help="Use the joined profile with grouped short DeltaNet prefill.",
    )
    group.add_argument(
        "--joined",
        action="store_true",
        help="Share the eight-prompt prefill and use packed states with grouped QSA.",
    )
    p.add_argument("--qsa", type=Path, default=OUT.parent / "rust-qsa")
    group.add_argument(
        "--fused",
        action="store_true",
        help="Use the fixed W3 fusion profile regardless of sweep ranks.",
    )
    p.add_argument("--profile", type=Path, default=OUT.parent / "tile-profile")
    p.add_argument("--norm", type=Path, default=OUT.parent / "row-norm")


def select(summary):
    # Keep the control if no candidate won both C32 pairs. Break
    # throughput ties by the order fixed before the sweep.
    eligible = ["scalar"]
    for name in study.COMBINED[1:]:
        if min(summary["scalar/" + name]["pairs"]) > 1:
            eligible.append(name)
    return max(eligible, key=lambda k: summary[k]["tps"])


def fused_graph(row):
    import row_norm_check as norm

    norm.layout(row, True)
    study.wide32.arm(
        row, study.wide32.settings("p8-wide"), vector=True, tiles=True, mixed=True
    )
    study.validate_gather(row["gather_grid"], True)


def prompts(chunks=False):
    if chunks:
        import prefill_chunk_check as c

        return {n: v // 4 for n, v in c.expected("chunk8").items()}
    import prefill_join_check as joins

    return {name: total // 4 for name, total in joins.expected("cut8").items()}


def verify_prompts(row, chunks=False):
    ev.check(
        row == prompts(chunks) and all(type(n) is int for n in row.values()),
        "Missing or different shared prefill calls",
    )


def choose_qsa(summary):
    # Require a win in both full-model orders, regardless of microbenchmarks.
    pair = summary["pairs"]
    ev.check(
        len(pair) == 2
        and all(type(x) in (float, int) and 0 < x < float("inf") for x in pair),
        "Missing QSA runs",
    )
    return JOINED[int(min(pair) > 1)]


def joined_graph(row, rust):
    import row_norm_check as norm
    import rust_qsa_check as qsa

    ev.check(row["join"] == 8, "Different joined width")
    norm.layout(row, True)
    study.wide32.arm(
        row,
        study.wide32.settings("p8-wide"),
        vector=True,
        tiles=True,
        mixed=True,
        pack_exponents=True,
    )
    study.validate_gather(row["gather_grid"], True)
    qsa.layout(row, rust)


def sources(mode):
    if mode in SHARED:
        import prefill_join_check
        import rust_qsa_check

        return (
            SOURCES
            | rust_qsa_check.SOURCES
            | prefill_join_check.SOURCES
            | {"prefill_join_check.py", "generate.py"}
            | (
                {
                    "prefill_chunk_check.py",
                    "torch-ext/gb10_qwen4_lowbit/prefill_chunk.py",
                }
                if mode in CHUNKED
                else set()
            )
        )
    if mode == FUSED:
        import row_norm_check

        return SOURCES | row_norm_check.SOURCES
    ev.check(mode in study.COMBINED, "Unknown HTTP launch policy")
    return SOURCES


def inputs(a):
    chunks = getattr(a, "chunks", False)
    if getattr(a, "joined", False) or chunks:
        import rust_qsa_check as qsa

        src = qsa.inputs(a)
        raw = ev.read(a.qsa / "result.json")
        result = qsa.audit(raw, src, a.git)
        ev.check(
            result == ev.read(a.qsa / "summary.json"), "QSA selection source changed"
        )
        policy = choose_qsa(result)
        return src[0], src[1], raw, CHUNKED[JOINED.index(policy)] if chunks else policy
    if getattr(a, "fused", False):
        import row_norm_check as norm

        src = norm.inputs(a)
        raw = ev.read(a.norm / "result.json")
        result = norm.audit(raw, src, a.git)
        ev.check(
            result == ev.read(a.norm / "summary.json"), "Invalid fused decoder control"
        )
        return src[0], src[1], raw, FUSED
    refs, wide = study.inputs(a)
    sweep = ev.read(a.sweep / "result.json")
    scores = study.audit(sweep, (refs, wide), a.git, combined=True)
    ev.check(scores == ev.read(a.sweep / "summary.json"), "Wrong kernel ranking")
    return refs, wide, sweep, select(scores)


def positive(x):
    return type(x) is int and x > 0


def emitted(index, sequence, proof):
    ev.check(
        len(sequence) == LIMIT
        and proof["tokens"] == LIMIT
        and proof["eos"] is False
        and all(type(t) is int and 0 <= t < ev.V and t not in ev.EOS for t in sequence)
        and ev.fingerprint(sequence) == proof["output"],
        f"Changed stream {index}",
    )


def client(row, meta, proof, wall, *, limit=LIMIT):
    times = row["chunks"]
    ev.sha(row["text"])
    ev.check(
        positive(row["start"])
        and positive(row["elapsed"])
        and row["start"] + row["elapsed"] <= wall
        and row["finish"] == "length"
        and row["usage"]
        == {
            "prompt_tokens": meta["length"],
            "completion_tokens": limit,
            "total_tokens": meta["length"] + limit,
        }
        and row["output"] == proof["output"]
        and row["decoded"] == row["text"]
        and row["input"] == meta["ids"]
        and 2 <= len(times) <= limit + 1
        and all(positive(t) for t in times)
        and all(a < b for a, b in itertools.pairwise(times))
        and times[-1] <= row["elapsed"],
        "Wrong HTTP client response",
    )


def rank(items, probability):
    return sorted(items)[ceil(len(items) * probability) - 1]


def transport(run, meta, gold):
    wall = run["wall"]
    clients = run["clients"]
    ev.check(
        positive(wall) and len(clients) == 2 * WIDTH, "Missing HTTP time or requests"
    )
    for row, item, proof in zip(clients, meta, gold, strict=True):
        client(row, item, proof, wall)
    ends = [v["start"] + v["elapsed"] for v in clients]
    events = [(t, -1) for t in ends] + [(v["start"], 1) for v in clients]
    active = 0
    for _, change in sorted(events):
        active += change
        ev.check(0 <= active <= WIDTH, "Exceeded concurrency")
    ev.check(
        min(x["start"] for x in clients[WIDTH:]) >= min(ends[:WIDTH]),
        "Overlapping cohorts",
    )
    first = [r["chunks"][0] / 1e6 for r in clients]
    later = [(v["chunks"][-1] - v["chunks"][0]) / 1e9 for v in clients]
    gaps = [
        (b - a) / 1e6 for v in clients for a, b in zip(v["chunks"], v["chunks"][1:])
    ]
    return {
        "wall_s": wall / 1e9,
        "tps": len(gold) * LIMIT * 1e9 / wall,
        "median_first_ms": median(first),
        "p95_first_ms": rank(first, 0.95),
        "first_group_ms": [median(first[i : i + 8]) for i in range(0, 2 * WIDTH, 8)],
        "median_request_s": median(v["elapsed"] for v in clients) / 1e9,
        "mean_decode": mean((LIMIT - 1) / s for s in later),
        "chunks": sum(len(v["chunks"]) for v in clients),
        "p95_gap_ms": rank(gaps, 0.95),
        "max_gap_ms": max(gaps),
    }


def audit(d, source, git):
    refs, prior, sweep, chosen = source
    retrieval_check.provenance(
        d, refs[0], sources(chosen), git, builds=search_check.BUILDS
    )
    ev.check(
        d["references"] == [prior["verified"], sweep["verified"]]
        and d["winner"] == chosen
        and d["settings"] == sweep["settings"]
        and d["cache"] == refs[3]
        and d["traces"] == ev.fingerprint(refs[1]["traces"])
        and 0 < d["peak"] < 90 * 2**30
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1
        and d["transport"]
        == {
            "host": "loopback",
            "clients": WIDTH,
            "requests": 2 * WIDTH,
            "limit": LIMIT,
            "group": 8,
            "emit": True,
        },
        "Wrong weights, selection or server settings",
    )
    if chosen in SHARED:
        import prefill_chunk_check as short
        import rust_qsa_check as qsa

        joined_graph(d["graph"], chosen in (JOINED[1], CHUNKED[1]))
        if git:
            rev = d["build"][ev.HERE.name]["kernel"]["commit"]
            qsa.base.ptx(rev, LOWBIT)
            attn = subprocess.check_output(
                ["git", "show", rev + ":" + qsa.bits.PATH], cwd=ev.HERE
            )
            ev.check(
                hashlib.sha256(attn).hexdigest()
                == (short.ATTN if chosen in CHUNKED else qsa.ATTN),
                "Changed Rust QSA module",
            )
    elif chosen == FUSED:
        import row_norm_check

        fused_graph(d["graph"])
        if git:
            row_norm_check.base.ptx(
                d["build"][ev.HERE.name]["kernel"]["commit"], row_norm_check.AFTER
            )
    else:
        vector, tiles = study.switches(chosen)
        study.wide32.arm(
            d["graph"], study.wide32.settings("p8-wide"), vector=vector, tiles=tiles
        )
        study.validate_gather(d["graph"]["gather_grid"], tiles)
    all_gold = [v for g in prior["runs"] for v in g["serial"]]
    ev.check(len(all_gold) == N and len(d["proofs"]) == 4, "Incomplete verification")
    for i, proof in enumerate(d["proofs"]):
        rows = all_gold[i * WIDTH : (i + 1) * WIDTH]
        study.wide32.proof(rows, proof)
        if chosen in SHARED:
            verify_prompts(proof["shared"], chosen in CHUNKED)
        ev.check(
            proof["stream"] == [z["output"] for z in rows]
            and proof["last"] == [LIMIT] * WIDTH,
            "Wrong streamed IDs or completion",
        )
    local = []
    http = []
    for row, (kind, num) in zip(d["runs"], ORDER, strict=True):
        ev.check((row["kind"], row["run"]) == (kind, num), "Changed timing order")
        base = (num - 1) * WIDTH * 2
        gold = all_gold[base : base + 2 * WIDTH]
        if kind == "direct":
            for i, trial in zip((0, WIDTH), row["groups"], strict=True):
                study.wide32.timing(gold[i : i + WIDTH], trial)
            local.append(sum(v["ns"] for v in row["groups"]) / 1e9)
        else:
            http.append(transport(row, prior["inputs"][base : base + 2 * WIDTH], gold))
    reference = peer.peer.inspect(peer.peer.OUT)[peer.LABEL]["32"]
    ev.check(
        (reference["requests"], reference["tokens"]) == (N, N * LIMIT),
        "Published load changed",
    )
    tok = N * LIMIT
    total = sum(v["wall_s"] for v in http)
    return {
        "winner": chosen,
        "tokens": tok,
        "logits": tok * ev.V,
        "direct_s": local,
        "direct_tps": tok / sum(local),
        "http": http,
        "http_s": total,
        "http_tps": tok / total,
        "mean_first_ms": mean(v["median_first_ms"] for v in http),
        "mean_decode": mean(v["mean_decode"] for v in http),
        "ratio": tok / total / reference["pooled_rate"],
        "published": reference,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", nargs="?", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        a.folder = (
            CHUNK if a.chunks else JOIN if a.joined else FUSION if a.fused else OUT
        )
    result = audit(ev.read(a.folder / "result.json"), inputs(a), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Changed HTTP summary")
    print(result)


if __name__ == "__main__":
    main()
