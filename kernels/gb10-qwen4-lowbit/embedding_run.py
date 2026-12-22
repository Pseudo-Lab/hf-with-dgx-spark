"""Check every compact row. Then pair full Qwen4 P4 runs in ABBA order."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accelerated
import compact_mtp_run as base
import dash_run as dash
import embedding_check as check
import evidence as ev
import holdout
import micro_run
import record as r
import retrieval_check
import search_check
import study
import wiki_trace


def modules(model):
    text = model.model.language_model
    return {
        "tokens": text.embed_tokens,
        "grams": text.layers[1].ple.ple_embedding.ngram_embedding,
    }


def streams(model, oracle):
    result = {}
    slab = torch.empty(16 * 2**20, dtype=torch.uint8)
    for label, m in modules(model).items():
        values = {k: getattr(m, k) for k in oracle[label]["bytes"]}
        result[label] = {
            "bytes": {k: v.nbytes for k, v in values.items()},
            "sha256": {k: wiki_trace.digest(v, slab) for k, v in values.items()},
        }
    return result


def size(model):
    return sum(v.nbytes for v in model.state_dict().values())


def convert(api, model, oracle, compact):
    # The portable cache and all other tensors are the same on both arms.
    tables = api.microscale.tables(modules(model)["tokens"].weight.device)
    elapsed = 0
    if compact:
        start = r.clock()
        api.compact_embeddings_(model)
        elapsed = r.clock() - start
    data = {
        "compact": compact,
        "payload": size(model),
        "tables": sum(x.nbytes for x in tables),
        "pack_and_check_ns": elapsed,
        "packed": streams(model, oracle) if compact else None,
    }
    check.storage(data, oracle, compact)
    return data


def same(a, b):
    if (
        a.shape != b.shape
        or a.dtype != torch.bfloat16
        or b.dtype != a.dtype
        or not torch.equal(a.view(torch.int16), b.view(torch.int16))
    ):
        raise RuntimeError("Different BF16 row")


def measure(old, new, n):
    # One replay invokes the same lookup 16 times. Change indices outside
    # the timed replay. Reuse the same IDs for both implementations.
    ids = torch.randint(0, old.num_embeddings, (check.REPEATS, n), device="cuda")
    x = ids[0].clone()
    graphs = {}
    for name, fn in (("A", old), ("B", new)):
        expected = fn(x)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(16):
                out = fn(x)
        g.replay()
        same(out, expected)
        graphs[name] = (g, out)
    torch.cuda.synchronize()
    events = []
    for k, i in check.schedule():
        x.copy_(ids[i])
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        graphs[k][0].replay()
        b.record()
        events.append((k, i, a, b))
        if len(events) % 4 == 0:
            same(graphs["A"][1], graphs["B"][1])
    torch.cuda.synchronize()
    return [[k, i, a.elapsed_time(b) * 1000 / 16] for k, i, a, b in events]


def tables(a, packages, cache, tok, oracle, data):
    api, _, att, rms = packages
    model = api.load_cache(a.root, cache)
    data["before"] = size(model)
    prior = modules(model)
    data["storage"] = convert(api, model, oracle, True)
    fresh = modules(model)
    # Include every element of every W3 row. Exercise indices above
    # INT_MAX/16. Compare integers so even a sign-of-zero change fails.
    limit = check.S
    for start in range(0, limit, 2**17):
        ids = torch.arange(start, min(limit, start + 2**17), device="cuda")
        same(prior["grams"](ids), fresh["grams"](ids))
    data["checked"] = {"tokens": check.N, "scales": check.S, "w3": limit * 128}
    print("CPU streams and full table verified", data["checked"], flush=True)
    data["timings"] = {
        kind: {
            str(n): measure(
                prior[kind], fresh[kind], n * (16 if kind == "grams" else 1)
            )
            for n in check.TILES
        }
        for kind in prior
    }
    del prior
    accelerated.release()
    classic = micro_run.classic(a, api, att, rms, model, tok)
    data["wiki"] = classic["wiki"]
    data["traces"] = ev.fingerprint(classic["traces"])


def preflight(key, draft, runner):
    return {
        "condition": key,
        "rust_shortlist": draft.rust_shortlist,
        "thresholds": draft.thresholds,
        "wide_suffix": draft.wide_suffix,
    }


def answers(a, packages, cache, tok, oracle, data, refs, test, pending):
    api = packages[0]
    ctrl = refs[1]
    labels = refs[2]["results"]
    cases = list(holdout.questions(r.q))
    data.update(
        tables=test["verified"],
        inputs=holdout.INPUT_SHA,
        depth=7,
        bits=check.common.expert_check.PACK,
        capacity=2048,
        full={},
        runs=[],
    )
    for key in check.ORDER:
        model = api.load_cache(a.root, cache)
        storage = convert(api, model, oracle, key == "B")
        api.prepare_(model)
        item = base.measure(
            a,
            "subset",
            packages,
            model,
            tok,
            cases,
            ctrl,
            labels,
            data["full"],
            key=key,
            proposal={"rust_shortlist": True},
            preflight=preflight,
        )
        item["storage"] = storage
        check.verify_run(item, key, ctrl, oracle)
        sample = check.common.rust.detail(
            {"full": data["full"][key], "timed": item["timed"]},
            labels,
            wide=True,
            screened=False,
        )
        print(key, sample["rates"]["all"], flush=True)
        data["runs"].append(item)
        r.save(pending, data)
        del model
        accelerated.release()


@torch.inference_mode()
def run(a):
    r.setup()
    path = a.folder / (a.mode + ".json")
    pending = path.with_suffix(".pending")
    ev.check(not path.exists() and not pending.exists(), "Use a fresh result path")
    refs = check.common.references(a, a.profile)
    _, ctrl, labels, sha = refs
    cache = a.private / (a.profile + ".safetensors")
    ev.check(study.file_hash(cache) == sha, "Original P4 cache required")
    oracle = ev.read(a.folder / "oracle.json")
    print("layout", check.layout(oracle), flush=True)
    data = r.environment(
        [retrieval_check.source(name) for name in sorted(check.SOURCES)]
    )
    data.update(
        profile=a.profile,
        oracle=ev.fingerprint(oracle),
        cache=sha,
        control=ctrl["verified"],
        answers=labels["verified"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    packages = dash.modules()
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    if a.mode == "tables":
        tables(a, packages, cache, tok, oracle, data)
    else:
        test = ev.read(a.folder / "tables.json")
        check.audit_tables(test, refs, oracle, True)
        answers(a, packages, cache, tok, oracle, data, refs, test, pending)
    data["verified"] = ev.fingerprint(data)
    r.save(pending, data)
    if a.mode == "tables":
        result = check.audit_tables(data, refs, oracle, True)
    else:
        result = check.audit_answers(data, refs, oracle, test, True)
    pending.rename(path)
    print("verified", result.get("paired", result.get("timings")), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.common.q.args(p)
    for key in ("root", "private", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("mode", choices=("tables", "answers"))
    p.set_defaults(profile=check.PROFILE, prefix=check.common.LARGE, git=True)
    run(p.parse_args())
