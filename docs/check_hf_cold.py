"""Measure cold first-token latency on fixed RigMark prompts through the local HF loader."""

import argparse
import hashlib
import json
import statistics
import sys
from functools import partial
from pathlib import Path
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_panels as panels
import spark_loopback as transport
import spark_receipts as public
from check_hf_panels import ev, pf

check = ev.check
OUT = pf.OUT.parent / "hf-cold"
DRIVERS = (*panels.DRIVERS, Path(__file__).resolve())
SOURCES = pf.SOURCES | {"spark_receipts.py", "spark_loopback.py"}
OPTIONS = tuple(panels.options(False, tiles=True))
DEPTHS = (8192, 32768)
TRIALS = (1, 2, 3)
UNIT = [29, "eaba04ff7529c699e96d4cda4f0678482af4356d380ea15c75b64186d336de0f"]
VOCAB = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
INPUTS = {
    "8192-1": [36, "a962e0438fe0dd607f77147a3747c166cd93dcbf21d0c214198706877ebbb2a5"],
    "8192-2": [36, "0ac3993bdf923117127046b269bd673c67a77835652e2f2e41f3e2597382b291"],
    "8192-3": [39, "9180e4d3094015e7c58d8cdb873963e89889ac08069c2f0f82af6dc8f4407208"],
    "32768-1": [37, "fc464266cddd0e827e1344eac34c032e68fccb33c4c8aab4451a94e10bcb0882"],
    "32768-2": [35, "8b7a12d2aed379a6e0293e4b486a69b4af3fe077d905652a60ff5bdcd04fd3db"],
    "32768-3": [33, "cdf12566b357a8d3a2a6138d2727c046a2137d821c4c7f1b027c6e42d97f3903"],
}
RIG_CODE = "50902d33512df649b71ba2c01ce0a50e30f4493965876f2f041ba78538472cec"


def from_repo(repo):
    raw = public.read(repo, "bench.py", public.RIG)
    check(public.digest(raw) == RIG_CODE, "Changed RigMark version")
    return public.asset(repo, "prompts.json", public.PROMPTS, public.RIG)[
        "prefill_unit"
    ]


def prompts(tok, unit):
    # RigMark 1.1.0 tokenizes the unique prefix and shared unit separately.
    # A partial final repetition is truncated by token ID, never by text.
    words = tok.encode(unit, add_special_tokens=False)
    check([len(words), ev.fingerprint(words)] == UNIT, "Unexpected repetition")
    out = {}
    for depth in DEPTHS:
        for j in TRIALS:
            source = f"1.1.0:{public.DEFAULT}:prefill:{depth}:{j}"
            nonce = hashlib.sha256(source.encode()).hexdigest()[:32]
            prefix = tok.encode(
                f"Unique cold-prefill nonce {nonce}.\n", add_special_tokens=False
            )
            key = f"{depth}-{j}"
            seq = (prefix + words * ((depth + len(words) - 1) // len(words)))[:depth]
            check(
                [len(prefix), ev.fingerprint(seq)] == INPUTS[key], "Changed cold input"
            )
            ev.tokens(seq, depth)
            out[key] = seq
    return out


class Cold(transport.Session):
    """Accept only the six fixed token sequences through an ephemeral loopback port."""

    path = "/v1/completions"
    max_body = 32768 * 8 + 1024
    stamp_on_read = True

    @staticmethod
    def payload(ids, limit):
        check(limit == 1 and len(ids) in DEPTHS, "Single first token only")
        return json.dumps(
            {
                "model": transport.MODEL,
                "prompt": ids,
                "add_special_tokens": False,
                "temperature": 0.0,
                "max_tokens": 1,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            separators=(",", ":"),
        ).encode()

    @staticmethod
    def prompt(data):
        return data["prompt"]

    @staticmethod
    def piece(chunk):
        return {"text": chunk or ""}

    @staticmethod
    def content(choice):
        return choice["text"]


def proof_order(i):
    check(type(i) is int and i in panels.INDICES, "Wrong worker")
    return ("base", "both") if i in (0, 3) else ("both", "base")


def sequence(i):
    return list(INPUTS) if i in (0, 3) else list(INPUTS)[::-1]


def depth(k):
    return int(k.split("-")[0])


def text_bytes(tok, output):
    text = tok.decode(
        output, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    check(text, "No text for first token")
    return text


def run_http(runner, tok, work, order):
    import torch

    outputs = []
    with Cold([work[k] for k in order], 1, 1) as server:
        server.launch()
        for i, k in enumerate(order):
            (request,) = server.take(i)
            ids = torch.tensor([request], device=runner.device, dtype=torch.int64)
            output, _ = runner.generate(ids, 1)
            server.answers[i].put(text_bytes(tok, output))
            server.answers[i].put((len(request), 1, "length"))
            outputs.append([k, *output])
        result = server.join()
    return result | {"ids": outputs}


def counts(policy, repeats=3):
    calls = repeats * len(INPUTS)
    stats = {
        "prompt_mix32": 81 * calls,
        "prompt_mix64": 0,
        "prompt_heads": 80 * calls,
        "heads_probes": 2,
        "fused_delta_panels": 30 * calls,
    }
    if policy == "both":
        stats.update(
            delta_scan_heads=30 * calls, attend_pairs=5 * calls, attend_bands=5 * calls
        )
    else:
        check(policy == "base", "Invalid policy")
        stats.update(delta_scan=30 * calls, attend_grouped=10 * calls)
    return {k: v for k, v in stats.items() if v}


def exercise(runner, tok, buf, d, raw, ref, targets, *, unit):
    import torch

    api = pf.setup(runner, buf, d)
    work = prompts(tok, unit)
    index = d["index"]
    order = sequence(index)
    d["policy"] = []
    d["tokenizer"] = VOCAB
    inputs = {
        k: torch.tensor([work[k]], device=runner.device, dtype=torch.int64)
        for k in work
    }
    for policy in proof_order(index):
        probes = []
        tmp = {"prompt": {}, "events": {}, "arm": d["arm"]}
        print(index, policy, "start", file=sys.stderr, flush=True)
        with panels.session(runner, policy, probes) as seen:
            for k in order:
                row, _ = pf.first(runner, api, inputs[k], depth(k), k, tmp)
                row["text"] = public.digest(text_bytes(tok, [row["id"]]).encode())
            footprint = ev.fingerprint(tmp)
            if not d["policy"]:
                d["prompt"] = tmp["prompt"]
                d["events"] = tmp["events"]
            else:
                check(footprint == d["policy"][0]["proof"], "Changed cold trace")
            print(index, policy, "proof", footprint, file=sys.stderr, flush=True)
            clocks = []
            for k in order:
                torch.cuda.synchronize()
                start = perf_counter_ns()
                out, _ = runner.generate(inputs[k], 1)
                torch.cuda.synchronize()
                elapsed = perf_counter_ns() - start
                clocks.append([k, *out, elapsed])
            print(index, policy, "device inputs", clocks, file=sys.stderr, flush=True)
            # All requests run from scratch. There is no reusable prefix state.
            http = run_http(runner, tok, work, order[::-1])
        check(dict(seen) == counts(policy), "Wrong launches " + str(seen))
        d["policy"].append(
            {
                "name": policy,
                "launches": dict(seen),
                "probes": probes,
                "proof": footprint,
                "ticks": clocks,
                "http": http,
            }
        )
        print(
            index,
            policy,
            "clients",
            [round(r["chunks"][0] / 1e6, 2) for r in http["clients"]],
            file=sys.stderr,
            flush=True,
        )


def positive(x):
    return type(x) is int and 0 < x < 900 * 10**9


def verify_http(result, order, prompts):
    check(positive(result["wall"]), "Invalid response window")
    ticks = {}
    last = 0
    for row, k, pair in zip(result["clients"], order, result["ids"], strict=True):
        n = depth(k)
        check(
            pair == [k, prompts[k]["id"]]
            and type(pair[1]) is int
            and row["text"] == prompts[k]["text"]
            and row["finish"] == "length"
            and row["usage"]
            == {"prompt_tokens": n, "completion_tokens": 1, "total_tokens": n + 1},
            "Changed first token on loopback",
        )
        (t,) = row["chunks"]
        check(
            positive(t)
            and positive(row["elapsed"])
            and positive(row["start"])
            and row["start"] >= last
            and t < row["elapsed"]
            and row["start"] + row["elapsed"] <= result["wall"],
            "Invalid HTTP timeline",
        )
        last = row["start"] + row["elapsed"]
        ticks[k] = t
    return ticks


def measure_trace(d, i):
    order = sequence(i)
    p = d["prompt"]
    check(
        set(p) == set(d["events"]) == set(INPUTS) and d["tokenizer"] == VOCAB,
        "Different inputs",
    )
    total = 0
    for k, row in p.items():
        n = depth(k)
        check(row["input"] == INPUTS[k][1], "Unexpected token sequence")
        ev.tokens([row["id"]], 1)
        for key in ("logits", "routes", "text"):
            ev.sha(row[key])
        total += ev.cache_size(row["cache"], n)
        pf.histogram(row["layer17"], n)
        pf.dispatch(d["events"][k], n, d["arm"])
    proof = ev.fingerprint({k: d[k] for k in ("prompt", "events", "arm")})
    ticks = {}
    for row, policy in zip(d["policy"], proof_order(i), strict=True):
        check(
            row["name"] == policy
            and row["launches"] == counts(policy)
            and row["proof"] == proof,
            "Missing policy evidence",
        )
        seen = list(dict.fromkeys(map(depth, order)))
        check(
            [z["tokens"] for z in row["probes"]] == seen
            and all(positive(z["ns"]) for z in row["probes"]),
            "Different first-use probes",
        )
        clocks = {}
        for (name, token, ns), k in zip(row["ticks"], order, strict=True):
            check(
                name == k
                and token == p[k]["id"]
                and type(token) is int
                and positive(ns),
                "Bad direct time or ID",
            )
            clocks[k] = ns
        ticks[policy] = {
            "device": clocks,
            "http": verify_http(row["http"], order[::-1], p),
        }
    return {
        "clocks": ticks,
        "proof": proof,
        "cache_elements": total,
        "vocabulary_values": ev.V * len(order),
    }


def audit(d, inputs, i, git):
    prior = ev.read(inputs / "hf-prefill" / pf.filename(i))
    pf.audit(prior, inputs, i, git)
    common, _ = pf.environment(
        d,
        inputs,
        i,
        git,
        drivers=DRIVERS,
        options=OPTIONS,
        sources=SOURCES,
        cli_reference=prior["prompt"],
    )
    return common, measure_trace(d, i)


def timing(records, n, boundary):
    keys = [k for k in INPUTS if depth(k) == n]
    times = {
        p: [[r["clocks"][p][boundary][k] for k in keys] for r in records]
        for p in ("base", "both")
    }
    flat = {k: [value for trial in v for value in trial] for k, v in times.items()}
    before, after = flat["base"], flat["both"]
    summary = {}
    for k, v in times.items():
        summary[k] = {
            "median_ms": statistics.median(flat[k]) / 1e6,
            "median_tps": statistics.median([n * 1e9 / x for x in flat[k]]),
            "process_tps": [n * 1e9 / statistics.median(x) for x in v],
            "range_ms": [min(flat[k]) / 1e6, max(flat[k]) / 1e6],
        }
    return summary | {
        "wins": sum(a < b for a, b in zip(after, before, strict=True)),
        "ratio": sum(before) / sum(after),
    }


def compare(records):
    summary = {}
    for name, indices in (("bf16", (3, 4)), ("w3", (0, 7))):
        group = [records[j] for j in indices]
        a, b = group
        check(a["proof"] == b["proof"], "Different fresh-process result")
        summary[name] = {
            "proof": a["proof"],
            "cache_elements": a["cache_elements"],
            "vocabulary_values": a["vocabulary_values"],
            "first": {
                str(n): {b: timing(group, n, b) for b in ("device", "http")}
                for n in DEPTHS
            },
        }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", type=int, choices=panels.INDICES)
    for k in ("root", "cached", "fixtures", "repo"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.repo:
        unit = from_repo(a.repo)
    if a.measure is not None:
        check(
            a.repo and a.root and a.fixtures and not a.write and a.git,
            "Missing source or fresh-process arguments",
        )
        check(
            public.digest((a.root / "tokenizer-compat" / "tokenizer.json").read_bytes())
            == VOCAB,
            "Different tokenizer",
        )
        pf.measure(
            a,
            probe=partial(exercise, unit=unit),
            validate=audit,
            drivers=DRIVERS,
            options=OPTIONS,
            sources=SOURCES,
        )
        return
    records = {}
    common = None
    for i in panels.INDICES:
        cur, records[i] = audit(ev.read(a.folder / pf.filename(i)), a.inputs, i, a.git)
        check(common is None or cur == common, "Different builds")
        common = cur
    summary = compare(records)
    path = a.folder / "summary.json"
    if a.write:
        with path.open("x") as f:
            json.dump(summary, f, allow_nan=False, indent=2)
            f.write("\n")
    check(summary == ev.read(path), "Stale cold prompt timings")
    print(summary)


if __name__ == "__main__":
    main()
