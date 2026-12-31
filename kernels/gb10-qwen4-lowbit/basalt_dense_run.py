"""Run the native BF16 model and exact GB10 decoders on unmodified public inputs."""

import argparse
import hashlib
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import basalt_dense_check as check
import basalt_speed_run as base
import context_run as context
import dash_run
import evidence as ev
import record as r
import retrieval_check
import search_check
import study

bench = check.bench


def native(model, prompt, k, tok, gold=None):
    """Use a separate proof pass. Keep at most 64 rows in a temporary matrix."""
    inspect = gold is None
    cfg = r.q.greedy(model, bench.LIMITS[k])
    cfg.return_dict_in_generate = True
    cfg.output_logits = inspect
    cfg.output_scores = inspect
    timer = None if inspect else r.b.TokenTimer()
    mask = torch.ones_like(prompt)
    start = r.clock()
    out = model.generate(
        input_ids=prompt, attention_mask=mask, generation_config=cfg, streamer=timer
    )
    end = r.clock()
    ids = out.sequences[0, prompt.size(1) :].tolist()
    n = len(ids)
    cache = r.cache_stamp(r.cached(out.cache), prompt.size(1) + n - 1)
    output = accuracy.digest(ids)
    if not inspect:
        ev.check(
            n == gold["tokens"]
            and len(timer.times) == n + 1
            and output == gold["output"]
            and cache == gold["cache"],
            "Changed native rerun",
        )
        return {
            "output": output,
            "cache": ev.fingerprint(cache),
            "first_ns": timer.times[1] - start,
            "last_ns": timer.times[-1] - start,
            "total_ns": end - start,
        }
    ev.check(
        len(out.logits) == n == len(out.scores)
        and not set(ids[:-1]).intersection(accuracy.EOS),
        "Unaligned scores",
    )
    h = hashlib.sha256()
    post = hashlib.sha256()
    for i in range(0, n, 64):
        labels = ids[i : i + 64]
        raw = torch.cat(out.logits[i : i + 64]).view(len(labels), ev.V)
        scores = torch.cat(out.scores[i : i + 64]).view_as(raw)
        ev.check(
            raw.dtype == scores.dtype == torch.float32
            and torch.isfinite(raw).all()
            and torch.equal(raw.view(torch.int32), scores.view(torch.int32))
            and scores.argmax(-1).tolist() == labels,
            "Changed greedy output or postprocessing",
        )
        h.update(accuracy.bits(raw).cpu().numpy())
        post.update(accuracy.bits(scores).cpu().numpy())
    result = {
        "output": output,
        "tokens": n,
        "cache": cache,
        "eos": ids[-1] in accuracy.EOS,
        "logits": h.hexdigest(),
    }
    if k == "struct":
        text = tok.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        result["structured"] = bench.structured(text)
    check.speed.work(k, result)
    return result, post.hexdigest()


def log(d, row, name, k):
    row.update(mode=name, case=k)
    rate = check.speed.rates(row, d["proof"][k]["tokens"], k)
    print("sample", name, k, *[round(v, 3) for v in rate.values()], flush=True)
    d["runs"].append(row)


def original(a, tok, d, prompts):
    model = r.b.load_model(a.root)
    study.equal(
        ev.fingerprint(r.native_stamp(model, tok)),
        d["target"],
        "Unexpected native trace",
    )
    checks = d["checked"]["reference"] = {}
    for k, ids in prompts.items():
        gold, scores = native(model, ids, k, tok)
        d["proof"][k] = gold
        checks[k] = {"proof": ev.fingerprint(gold), "scores": scores}
        print(
            "proof",
            k,
            gold["tokens"],
            gold.get("structured"),
            torch.cuda.max_memory_allocated(),
            flush=True,
        )
    for k, ids in prompts.items():
        log(d, native(model, ids, k, tok, d["proof"][k]), "reference", k)


def optimized(a, tok, d, prompts):
    cfg = d["config"]
    enabled = a.phase == "mtp"
    api, binary, att, rms = dash_run.modules()
    model = context.staged_model(api, a.root)
    api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    draft = (
        api.load_mtp(
            a.root, binary=binary, projection_bits=tuple(cfg["bits"]), **cfg["draft"]
        )
        if enabled
        else None
    )
    with (
        att.rust_window(enabled),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=cfg["capacity"],
            retain_prefill=True,
            draft=draft,
            window_limit=cfg["window"] if enabled else 0,
            **cfg["settings"],
        ) as runner,
    ):
        ev.check(runner.head is None, "Use the full BF16 vocabulary")
        study.equal(
            ev.fingerprint(r.runner_stamp(runner, tok)),
            d["target"],
            "Changed BF16 trace",
        )

        def select(mode):
            if enabled:
                wide = mode in check.speed.MTP[1:]
                runner.enable_suffix(
                    wide=True,
                    series=True,
                    double=wide,
                    quad=wide,
                    octet=wide,
                    periodic=mode == "periodic128",
                )

        for name in check.speed.MTP if enabled else ("scalar",):
            select(name)
            checks = d["checked"][name] = {}
            for k, ids in prompts.items():
                got = base.proof(runner, ids, k, tok)
                study.equal(got, d["proof"][k], "Changed BF16 proof " + k)
                hits = base.history(runner, name, got["tokens"])
                checks[k] = hits | {"proof": ev.fingerprint(got)}
                print(
                    "exact",
                    name,
                    k,
                    got["tokens"],
                    hits["periodic"],
                    hits["widths"],
                    flush=True,
                )
        for name, k in check.order(a.phase):
            select(name)
            gold = d["proof"][k]
            row = base.timed(runner, prompts[k], gold, k)
            row.update(base.history(runner, name, gold["tokens"]))
            log(d, row, name, k)


@torch.inference_mode()
def run(a):
    r.setup()
    raw = bench.tokens(a.fixtures)
    fixtures = bench.manifest(raw)
    ev.check(ev.fingerprint(fixtures) == check.speed.FIXTURE, "Different inputs")
    a.folder.mkdir(exist_ok=True, parents=True)
    path = a.folder / (a.phase + ".json")
    pending = path.with_suffix(".pending")
    ev.check(not path.exists() and not pending.exists(), "Use a fresh result")
    native_ref = a.phase == "reference"
    ref = check.evidence(a.records)
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        config=check.policy(),
        fixtures=fixtures,
        phase=a.phase,
        storage=check.ctx.storage(
            check.ctx.REFERENCE if native_ref else check.ctx.DENSE
        ),
        target=ev.fingerprint(ref["traces"]),
        runs=[],
        checked={},
        proof={},
        reference=None,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    prior = d
    if not native_ref:
        prior = ev.read(a.folder / "reference.json")
        check.validate(prior, prior, "reference", a.records, True)
        d.update(proof=prior["proof"], reference=prior["verified"])
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts = {
        k: torch.tensor([raw[k]], device="cuda", dtype=torch.long) for k in check.CASES
    }
    torch.cuda.reset_peak_memory_stats()
    (original if native_ref else optimized)(a, tok, d, prompts)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(
        check.validate(ev.read(pending), prior, a.phase, a.records, True)["counts"],
        flush=True,
    )
    pending.rename(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "fixtures", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("phase", choices=check.PHASES)
    p.add_argument("--records", type=Path, default=ev.OUT)
    run(p.parse_args())
