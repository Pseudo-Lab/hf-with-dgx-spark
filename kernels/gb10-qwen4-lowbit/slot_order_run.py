"""Compare reversed Qwen4 prompt assignments with independent single-request controls.

No generated text or timings are exported. This is a position, scheduling and
bitwise regression test. The public probe uses raw text, no chat template.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import accelerated
import accuracy
import context_run
import dash_run
import evidence as ev
import record as r
import retrieval_check
import search_check
import slot_order_check as check
import study
import torch
from transformers import AutoTokenizer, BatchEncoding


def prompts(root):
    path = root / "tokenizer-compat"
    ev.check(
        study.file_hash(path / "tokenizer.json") == check.TOKENIZER, "Wrong tokenizer"
    )
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    text = {
        "numbers": "0 0 " + " ".join(map(str, range(1, 10))),
        "days": "1 0 Mon Tue Wed Thu Fri Sat Sun",
    }
    results = {}
    for k, (n, digest) in check.REQUESTS.items():
        ids = tok.encode(text[k], add_special_tokens=False)
        ev.check(
            len(ids) == n and ev.fingerprint(ids) == digest, "Wrong untemplated input"
        )
        x = torch.tensor([ids], dtype=torch.long, device="cuda")
        results[k] = BatchEncoding(
            {"input_ids": x, "attention_mask": torch.ones_like(x)}
        )
    return tok, results


def state(slot, key, *, spec=check):
    length = spec.REQUESTS[key][0] + spec.N - 1
    ev.check(
        slot.length == length == slot.position.item(), "Uncommitted or stale cache"
    )
    return r.cache_stamp(r.from_runner(slot, length), length)


def stamp(tok, key, ids, parts, cache, *, spec=check):
    ev.tokens(ids, spec.N)
    ev.check(len(parts) == spec.N, "Incomplete logit history")
    raw = torch.cat([v.reshape(1, ev.V) for v in parts]).float()
    ev.check(
        torch.isfinite(raw).all().item() and raw.argmax(-1).tolist() == ids,
        "Nonfinite or masked scores",
    )
    values = raw.topk(2, dim=-1).values
    gaps = (values[:, 0] - values[:, 1]).tolist()
    scores = accuracy.checksum(raw)
    result = {
        "input": spec.REQUESTS[key][1],
        "tokens": len(ids),
        "shape": list(raw.shape),
        "output": accuracy.digest(ids),
        "logits": scores,
        "scores": scores,
        "cache": cache,
        "text": ev.fingerprint(
            tok.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
        ),
        "watch": {
            str(i): {
                "token": ev.fingerprint([ids[i - 1]]),
                "logits": accuracy.checksum(raw[i - 1]),
                "gap": gaps[i - 1],
            }
            for i in spec.WATCH
        },
        "eos": [i for i, t in enumerate(ids, 1) if t in ev.EOS],
    }
    spec.proof(result, key)
    return result


def native(model, tok, key, x, *, spec=check):
    cfg = r.q.greedy(model, spec.N)
    cfg.return_dict_in_generate = cfg.output_logits = cfg.output_scores = True
    cfg.eos_token_id = None
    saved = model.generation_config.eos_token_id
    try:
        model.generation_config.eos_token_id = None
        out = model.generate(**x, generation_config=cfg)
    finally:
        model.generation_config.eos_token_id = saved
    n = x.input_ids.size(1)
    ids = out.sequences[0, n:].tolist()
    ev.check(
        all(
            torch.equal(a.float().view(torch.int32), b.float().view(torch.int32))
            for a, b in zip(out.logits, out.scores, strict=True)
        ),
        "Transformers processed the scores",
    )
    return stamp(
        tok,
        key,
        ids,
        out.logits,
        r.cache_stamp(r.cached(out.cache), n + spec.N - 1),
        spec=spec,
    )


@contextmanager
def nonstop(runner):
    # fixed=True suppresses early stopping. An empty target mask allows EOS
    # itself to win. The cohort captures this choice inside the context, and
    # neither worker nor graph may escape. The draft only proposes.
    previous = runner.eos
    ev.check(tuple(previous.tolist()) == tuple(ev.EOS), "Unexpected mask")
    try:
        runner.eos = previous[:0]
        yield
    finally:
        runner.eos = previous


def solo(runner, tok, key, x, *, spec=check):
    ids, parts = runner.generate(x.input_ids, spec.N, fixed=True, output_logits=True)
    return stamp(tok, key, ids, parts, state(runner, key, spec=spec), spec=spec)


def replay(worker, tok, x, keys, *, spec=check):
    inputs = [x[k].input_ids.clone() for k in keys]
    row = {"slots": keys}
    if len(keys) == 2:
        ids, parts = worker.generate(inputs, spec.N, fixed=True, output_logits=True)
        caches = {
            i: state(slot, keys[i], spec=spec) for i, slot in enumerate(worker.slots)
        }
        row["steps"] = len(worker.arrivals)
    else:
        caches = {}

        def final(i, slot):
            ev.check(
                i not in caches and slot is worker.slots[i], "Unexpected final callback"
            )
            caches[i] = state(slot, keys[i], spec=spec)

        ids, parts = worker.generate_queue(
            inputs, spec.N, output_logits=True, inspect_final=final
        )
        row["commits"] = ["".join(map(str, counts)) for counts in worker.commits]
        spec.schedule(row["commits"])
    ev.check(set(caches) == set(range(len(keys))), "Missing cache")
    row["proofs"] = [
        stamp(tok, key, seq, scores, caches[i], spec=spec)
        for i, (key, seq, scores) in enumerate(zip(keys, ids, parts, strict=True))
    ]
    return row


def observe(model, mods, tok, x, d, width, root):
    api, binary, att, rms = mods
    cfg = d["config"]
    active = width == 4
    draft = (
        api.load_mtp(
            root,
            depth=cfg["depth"],
            adaptive=True,
            binary=binary,
            projection_bits=tuple(cfg["bits"]),
        )
        if active
        else None
    )
    with (
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=cfg["capacity"],
            retain_prefill=True,
            draft=draft,
            **cfg["settings"],
        ) as runner,
        nonstop(runner),
    ):
        ev.check(runner.head is None, "Require all vocabulary logits")
        if not active:
            d["serial"] = {k: solo(runner, tok, k, v) for k, v in x.items()}
            print("serial", d["profile"], ev.fingerprint(d["serial"]), flush=True)
            worker = runner.batch(2)
        else:
            with api.front.observe(graph_only=True) as hits:
                worker = runner.concurrent_mtp(
                    width,
                    shared_qo=cfg["shared_qo"],
                    shared_routes=cfg["shared_routes"],
                    bf16_tiles=cfg["bf16_tiles"],
                    fixed=True,
                )
            d["graph"] = {
                "windows": worker.windows,
                "resident": runner.prefill_bytes,
                "calls": dict(Counter(hits)),
            }
            check.cohorts.capture(d["graph"], d["profile"], 4, "deep")
        records = d["runs"][str(width)] = []
        for keys in check.orders(width):
            torch.manual_seed(42)
            row = replay(worker, tok, x, keys)
            records.append(row)
            for j, (key, q) in enumerate(zip(keys, row["proofs"], strict=True)):
                ref = d["serial"][key]
                ev.check(
                    q == ref,
                    f"Changed {key} slot {j} fields {[k for k in q if q[k] != ref[k]]}",
                )
            print(
                "checked",
                d["profile"],
                width,
                len(records),
                keys,
                len(row.get("commits", [])),
                flush=True,
            )


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    path = a.folder / (a.profile + ".json")
    pending = path.with_suffix(".pending")
    ev.check(not path.exists() and not pending.exists(), "Choose new outputs")
    torch.cuda.reset_peak_memory_stats()
    tok, x = prompts(a.root)
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCE)])
    d.update(
        config=check.config(a.profile),
        profile=a.profile,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        weights=ev.REVISION,
    )
    torch.manual_seed(42)
    if a.profile == check.NATIVE:
        model = r.b.load_model(a.root)
        d["serial"] = {k: native(model, tok, k, v) for k, v in x.items()}
    else:
        mods = dash_run.modules()
        api = mods[0]
        if a.profile == check.DENSE:
            model = context_run.staged_model(api, a.root)
            api.prepare_(model, rust_vector_experts=True, rust_vector_attn=True)
        else:
            cache = a.private / (check.W3 + ".safetensors")
            d["weights"] = study.file_hash(cache)
            ev.check(
                d["weights"] == check.spark.gold(a.inputs, "w3-shared")["source"],
                "Wrong weights",
            )
            model = api.load_cache(a.root, cache)
            api.prepare_(model, rust_w3=True)
        d["runs"] = {}
        for width in (2, 4):
            observe(model, mods, tok, x, d, width, a.root)
            accelerated.release()
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    check.audit(d, a.profile, a.inputs, git=True)
    if a.profile == check.DENSE:
        study.equal(
            d["serial"],
            ev.read(a.folder / (check.NATIVE + ".json"))["serial"],
            "Native mismatch",
        )
    r.save(pending, d)
    study.equal(d, ev.read(pending), "Record changed on disk")
    pending.rename(path)
    print("complete", a.profile, d["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("--profile", choices=check.PROFILES, required=True)
    run(p.parse_args())
