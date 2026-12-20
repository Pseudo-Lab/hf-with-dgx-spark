"""Match the first code and prose requests in the single-stream GB10 recipe.

All payloads stay on loopback. Store only counts, hashes, routes and clocks.
Run using check_hf_lengths.py --recipe ... in fresh processes. This file
audits the two launches, controls and published comparison offline.
"""

import argparse
import contextlib
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

DRIVER = Path(__file__).resolve()
sys.path.insert(0, str(DRIVER.parent))
import check_hf_lengths as controls
import evidence as ev
import pentatonic_files as files
import recipe_loopback as loop

wide = controls.wide
N = files.LIMIT
ORDER = tuple((key, i) for key in files.KINDS for i in range(4))
CODE = (DRIVER, Path(loop.__file__).resolve(), Path(files.__file__).resolve())


def pins():
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in CODE}


def encode(tok, kind, prompt):
    files.checked(prompt.encode(), files.TEXT_SHA[kind])
    source = tok(
        prompt,
        add_special_tokens=False,
        return_tensors="pt",
        return_token_type_ids=False,
    )
    ids = source.input_ids[0].tolist()
    ev.check(
        len(ids) == files.PREFIX[kind]
        and ev.fingerprint(ids) == files.IDS[kind]
        and source.attention_mask.bool().all().item(),
        "Changed raw prompt",
    )
    return source.to("cuda")


@contextlib.contextmanager
def nonstopping(runner):
    # Fixed generation normally suppresses the two EOS IDs as well as continuing
    # to N. These raw completions allow both IDs and continue to N. The target's
    # Python argmax accesses the mask on every step. Captured proposal graphs
    # retain their original search mask. Every output still comes from the target.
    if runner is None:
        yield
        return
    old = runner.eos
    ev.check(tuple(old.tolist()) == tuple(ev.EOS), "Unexpected target mask")
    try:
        runner.eos = old[:0]
        yield
    finally:
        runner.eos = old


def native(model, source):
    import record as r
    import torch

    cfg = r.q.greedy(model, N)
    cfg.return_dict_in_generate = cfg.output_logits = cfg.output_scores = True
    cfg.eos_token_id = None
    old = model.generation_config.eos_token_id
    try:
        model.generation_config.eos_token_id = None
        out = model.generate(**source, generation_config=cfg)
    finally:
        model.generation_config.eos_token_id = old
    ids = out.sequences[0, source.input_ids.size(1) :].tolist()
    raw = torch.cat(out.logits).view(len(ids), ev.V).float()
    scores = torch.cat(out.scores).view_as(raw)
    ev.check(
        torch.equal(raw.view(torch.int32), scores.view(torch.int32)),
        "Unexpected score processing",
    )
    return (
        ids,
        raw,
        r.cache_stamp(r.cached(out.cache), source.input_ids.size(1) + N - 1),
    )


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def proof(model, runner, tok, kind, text):
    import accuracy
    import torch

    x = encode(tok, kind, text)
    k = files.PREFIX[kind]
    if runner is None:
        ids, raw, state = native(model, x)
    else:
        ids, blocks = runner.generate(x.input_ids, N, fixed=True, output_logits=True)
        raw = torch.cat(blocks).view(N, ev.V).float()
        state = controls.cache(runner, k + N - 1)
    ev.tokens(ids, N)
    ev.check(
        raw.shape == (N, ev.V)
        and raw.dtype == torch.float32
        and torch.isfinite(raw).all().item()
        and raw.argmax(-1).tolist() == ids,
        "Non-finite, masked or incomplete raw logits",
    )
    digest = accuracy.checksum(raw)
    return {
        "input": files.IDS[kind],
        "prefix": k,
        "tokens": N,
        "output": accuracy.digest(ids),
        "text": ev.fingerprint(decode(tok, ids)),
        "logits": digest,
        "scores": digest,
        "cache": state,
        "shape": [N, ev.V],
        "eos": [i for i, t in enumerate(ids, 1) if t in ev.EOS],
    }


def source():
    return {
        "code": pins(),
        "recipe": files.COMMIT,
        "engine": files.ENGINE,
        "files": files.FILES,
        "ignore_eos": True,
        "mask_eos": False,
        "prefix_cache": False,
    }


def reference(root, model, runner, tok):
    prompts = files.extract(root)
    with nonstopping(runner):
        return source() | {
            "proofs": {k: proof(model, runner, tok, k, prompts[k]) for k in files.KINDS}
        }


def response(text, prefix):
    return {
        "object": "text_completion",
        "choices": [{"text": text, "index": 0, "finish_reason": "length"}],
        "usage": {
            "prompt_tokens": prefix,
            "completion_tokens": N,
            "total_tokens": prefix + N,
        },
    }


def measure(server, runner, tok, kind, run, prompt, ref, path):
    import accuracy

    after = {}

    def complete(text):
        x = tok(
            text,
            add_special_tokens=False,
            return_tensors="pt",
            return_token_type_ids=False,
        ).to("cuda")
        after["input"] = x.input_ids
        start = time.perf_counter_ns()
        ids, _ = runner.generate(x.input_ids, N, fixed=True)
        after["gen_ns"] = time.perf_counter_ns() - start
        after["ids"] = ids
        return response(decode(tok, ids), x.input_ids.size(1))

    reply, server_ns, wall_ns = server.roundtrip(prompt, complete)
    ev.check(
        ev.fingerprint(after["input"][0].tolist()) == ref["input"],
        "Different HTTP tokenization",
    )
    ev.tokens(after["ids"], N)
    actual = controls.trace(runner, "auto")
    stamp = controls.cache(runner, ref["prefix"] + N - 1)
    text = reply["choices"][0]["text"]
    ev.check(
        reply == response(text, ref["prefix"])
        and ev.fingerprint(text) == ref["text"]
        and accuracy.digest(after["ids"]) == ref["output"]
        and stamp == ref["cache"]
        and path == actual,
        "Changed raw HTTP output, state or route",
    )
    return {
        "kind": kind,
        "run": run,
        "usage": reply["usage"],
        "output": ref["output"],
        "text": ref["text"],
        "cache": ev.fingerprint(stamp),
        "path": ev.fingerprint(actual),
        "gen_ns": after["gen_ns"],
        "server_ns": server_ns,
        "wall_ns": wall_ns,
    }


def record(root, runner, tok, d, expected):
    import torch

    prompts = files.extract(root)
    data = d["recipe"] = source() | {
        "proofs": {},
        "control": expected["verified"],
        "paths": {},
        "runs": [],
    }
    with torch.inference_mode(), nonstopping(runner), loop.Local() as server:
        for kind in files.KINDS:
            ref = expected["recipe"]["proofs"][kind]
            result = proof(None, runner, tok, kind, prompts[kind])
            ev.check(result == ref, "Changed raw prompt proof")
            data["proofs"][kind] = result
            path = controls.trace(runner, "auto")
            controls.schedule(path, N, "auto")
            data["paths"][kind] = path
            for i in range(4):
                row = measure(server, runner, tok, kind, i, prompts[kind], ref, path)
                data["runs"].append(row)
                print(
                    "loopback",
                    d["mode"],
                    kind,
                    i,
                    round(N * 1e9 / row["wall_ns"], 2),
                    file=sys.stderr,
                    flush=True,
                )


def verify_source(block, rev, git):
    expected = source()
    expected.pop("code")
    ev.check(
        all(block[k] == v for k, v in expected.items())
        and block["ignore_eos"] is True
        and block["mask_eos"] is False
        and block["prefix_cache"] is False
        and set(block["code"]) == {f.name for f in CODE},
        "Different HTTP protocol",
    )
    for f in CODE:
        digest = block["code"][f.name]
        ev.sha(digest)
        if git:
            ev.check(
                digest == wide.snapshot.summarize.historical(rev, f),
                "Different HTTP driver",
            )


def control(ref, rev, git):
    block = ref["recipe"]
    verify_source(block, rev, git)
    ev.check(
        set(block) == set(source()) | {"proofs"}
        and set(block["proofs"]) == set(files.KINDS),
        "Wrong raw controls",
    )
    elements = 0
    for k, row in block["proofs"].items():
        prefix = files.PREFIX[k]
        ev.check(
            set(row)
            == {
                "input",
                "prefix",
                "tokens",
                "output",
                "text",
                "logits",
                "scores",
                "cache",
                "shape",
                "eos",
            }
            and row["input"] == files.IDS[k]
            and row["prefix"] == prefix
            and row["tokens"] == N
            and row["shape"] == [N, ev.V]
            and row["logits"] == row["scores"],
            "Different raw shape or scores",
        )
        for key in ("logits", "text", "output"):
            ev.sha(row[key])
        stops = row["eos"]
        ev.check(
            stops == sorted(set(stops))
            and all(type(i) is int and 1 <= i <= N for i in stops),
            "Wrong EOS observation",
        )
        elements += ev.cache_size(row["cache"], prefix + N - 1)
    return {
        "ids": len(files.KINDS) * N,
        "logits": len(files.KINDS) * N * ev.V,
        "cache": elements,
    }


def validate_runs(d, ref):
    block = d["recipe"]
    info = ref["recipe"]
    ev.check(
        set(block) == set(info) | {"control", "paths", "runs"}
        and block["control"] == ref["verified"]
        and all(block.get(k) == v for k, v in info.items())
        and set(block["paths"]) == set(files.KINDS)
        and len(block["runs"]) == len(ORDER),
        "Changed HTTP worker",
    )
    for (kind, i), row in zip(ORDER, block["runs"], strict=True):
        target = info["proofs"][kind]
        ev.check(
            row.keys()
            == {
                "kind",
                "run",
                "usage",
                "output",
                "text",
                "cache",
                "path",
                "gen_ns",
                "server_ns",
                "wall_ns",
            }
            and row["kind"] == kind
            and type(row["run"]) is int
            and row["run"] == i
            and row["usage"] == response("", files.PREFIX[kind])["usage"]
            and all(type(x) is int for x in row["usage"].values())
            and row["output"] == target["output"]
            and row["text"] == target["text"]
            and row["cache"] == ev.fingerprint(target["cache"])
            and row["path"] == ev.fingerprint(block["paths"][kind]),
            "Different response, state or draft",
        )
        ev.check(
            all(type(row[t]) is int for t in ("gen_ns", "server_ns", "wall_ns"))
            and 0 < row["gen_ns"] <= row["server_ns"] <= row["wall_ns"],
            "Clock order",
        )
    out = {}
    for k in files.KINDS:
        times = [r for r in block["runs"] if r["kind"] == k and r["run"] != 0]
        rates = [N * 1e9 / r["wall_ns"] for r in times]
        out[k] = {
            "http": statistics.median(rates),
            "three": rates,
            "generation": statistics.median(N * 1e9 / r["gen_ns"] for r in times),
            "request_ms": statistics.median(r["wall_ns"] for r in times) * 1e-6,
            "other_ms": statistics.median(
                (r["wall_ns"] - r["gen_ns"]) * 1e-6 for r in times
            ),
            "path": controls.schedule(block["paths"][k], N, "auto"),
        }
    return out


def audit(d, mode, i, ref, inputs, git):
    ev.check(i in (1, 2), "Two starts")
    wide.audit(d, inputs, mode, i, git)
    rev = controls.source(d, git)
    ev.check(
        d["arm"] == "wide"
        and ref["length_driver_sha256"] == d["length_driver_sha256"]
        and ref["build"] == d["build"]
        and rev == d["hub"]["revision"],
        "Mixed recipe builds",
    )
    verify_source(d["recipe"], rev, git)
    return validate_runs(d, ref)


def summarize(results, key):
    rows = [r[key] for r in results]
    ev.check(len(rows) == 2, "Need both starts")
    mean = statistics.mean(r["http"] for r in rows)
    published = files.RATES[key][0]
    return {
        "starts": rows,
        "mean_http": mean,
        "mean_generation": statistics.mean(r["generation"] for r in rows),
        "span_pct": abs(rows[1]["http"] - rows[0]["http"]) * 100 / mean,
        "reported_single": published,
        "vs_reported_pct": (mean / published - 1) * 100,
    }


def summary(folder, inputs, git):
    import footprint

    ev.check(footprint.TEXT == files.TEXT, "Text denominator")
    rev = None
    workers = {}
    for mode in controls.MODES:
        ref = ev.read(controls.reference_file(folder, mode))
        controls.reference(ref, mode, inputs, git)
        if mode == "w3-shared":
            ev.check(ref["source"] == files.RING_SOURCE, "Different W3 cache")
        observed = controls.source(ref, git)
        ev.check(rev is None or rev == observed, "Different kernel builds")
        rev = observed
        exact = control(ref, rev, git)
        checks = []
        results = []
        for i in (1, 2):
            d = ev.read(folder / wide.filename(mode, i))
            results.append(audit(d, mode, i, ref, inputs, git))
            checks.append(
                {
                    "index": i,
                    "worker": d["verified"],
                    "allocated": d["peak"],
                    "reserved": d["reserved"],
                }
            )
        ev.check(checks[0]["worker"] != checks[1]["worker"], "Duplicated start")
        workers[mode] = {
            "reference": ref["verified"],
            "exact": exact,
            "checks": checks,
            "requests": {
                k: summarize(results, k) | {"eos": ref["recipe"]["proofs"][k]["eos"]}
                for k in files.KINDS
            },
        }
    return {
        "revision": rev,
        "workers": workers,
        "w3": files.ring_budget(),
        "public": {
            "recipe": files.COMMIT,
            "engine": files.ENGINE,
            "hub": files.HUB,
            "revision": files.REVISION,
            "budget": files.budget(),
            "streams": files.STREAMS,
            "rates": files.RATES,
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=controls.OUT)
    p.add_argument("--inputs", type=Path, default=controls.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    out = summary(a.folder, a.inputs, a.git)
    dst = a.folder / "recipe.json"
    text = json.dumps(out, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if a.write:
        dst.write_text(text)
    ev.check(dst.read_text() == text, "Stale raw HTTP results")
    for mode, r in out["workers"].items():
        print(mode, r["exact"], {k: v["mean_http"] for k, v in r["requests"].items()})
