"""Replay the public Basalt token fixtures on a private W3 Qwen4 decoder."""

import argparse
import hashlib
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import basalt_speed_check as check
import dash_run as dash
import evidence as ev
import record as r
import retrieval_check
import search_check
import staged_attention_run as prefill
import study

bench = check.bench


def cache(runner, ids, n):
    end = ids.size(1) + n - 1
    return r.cache_stamp(r.from_runner(runner, end), end)


def proof(runner, inputs, k, tok):
    result = verify_generation(
        runner, inputs, bench.LIMITS[k], structure=tok if k == "struct" else None
    )
    check.work(k, result)
    return result


def verify_generation(runner, inputs, limit, *, structure=None):
    # Keep the full raw proof bounded on a unified-memory machine. Check
    # greedy choices and hash contiguous FP32 bytes in generation order.
    ids, parts = runner.generate(inputs, limit, output_logits=True)
    h = hashlib.sha256()
    ev.check(
        len(ids) == len(parts) and not set(ids[:-1]).intersection(accuracy.EOS),
        "Bad stop",
    )
    for i in range(0, len(ids), 64):
        tokens = ids[i : i + 64]
        logits = torch.cat(parts[i : i + 64]).view(len(tokens), ev.V).float()
        ev.check(
            torch.isfinite(logits).all().item()
            and logits.argmax(-1).tolist() == tokens,
            "Unexpected greedy score",
        )
        h.update(accuracy.bits(logits).cpu().numpy())
    del logits, parts
    result = {
        "tokens": len(ids),
        "output": accuracy.digest(ids),
        "logits": h.hexdigest(),
        "eos": ids[-1] in accuracy.EOS,
        "cache": cache(runner, inputs, len(ids)),
    }
    if structure is not None:
        result["structured"] = bench.structured(
            structure.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        )
    return result


def timed(runner, inputs, gold, k):
    return time_generation(runner, inputs, gold, bench.LIMITS[k])


def time_generation(runner, inputs, gold, limit):
    timer = r.b.TokenTimer()
    start = r.clock()
    ids, _ = runner.generate(inputs, limit, streamer=timer)
    end = r.clock()
    n = len(ids)
    stamp = cache(runner, inputs, n)
    ev.check(
        len(timer.times) == n + 1
        and n == gold["tokens"]
        and accuracy.digest(ids) == gold["output"]
        and stamp == gold["cache"],
        "Changed timed generation",
    )
    return {
        "output": accuracy.digest(ids),
        "cache": ev.fingerprint(stamp),
        "first_ns": timer.times[1] - start,
        "last_ns": timer.times[-1] - start,
        "total_ns": end - start,
    }


def history(runner, mode, n):
    if mode == "scalar":
        history = []
        cycles = []
    else:
        history = list(
            zip(
                runner.drafted,
                runner.checked,
                runner.accepted,
                runner.copied,
                strict=True,
            )
        )
        cycles = runner.periodic_steps
        ev.check(
            cycles == sorted(set(cycles))
            and all(
                0 <= idx < len(history) and history[idx][3] in (14, 30, 62, 126)
                for idx in cycles
            ),
            "Unverified cycle",
        )
        ev.check(
            not (
                runner._flex.width or runner._flex.used or runner._flex.command.item()
            ),
            "Uncommitted final state",
        )
    widths = {}
    for proposed, checked, take, copied in history:
        ev.check(
            0 <= take <= checked <= proposed and 0 <= copied < checked,
            "Bad speculation count",
        )
        item = widths.setdefault(str(checked + 1), [0, 0])
        item[0] += 1
        item[1] += take + 1
    row = {
        "history": ev.fingerprint([history, cycles]),
        "periodic": len(cycles),
        "widths": widths,
    }
    check.events(row, mode, n)
    return row


@contextmanager
def session(api, att, runner, plan, name):
    if name != "scalar":
        linked = name in check.MTP[1:]
        runner.enable_suffix(
            wide=True,
            series=True,
            double=linked,
            quad=linked,
            octet=linked,
            periodic=name == "periodic128",
        )
    fused = name in check.MTP[1:]
    with (
        runner.prompt_mixer() if fused else nullcontext(Counter()) as calls,
        prefill.execute(
            api,
            att,
            "gate" if fused else "combined",
            plan,
            silu=runner.tables[0] if fused else None,
        ),
    ):
        yield calls


def execute(model, modules, a, d, prompts, tok, reference):
    api, binary, att, rms = modules
    cfg = d["config"]
    proposal = (
        None
        if a.scalar
        else api.load_mtp(
            a.root, binary=binary, projection_bits=tuple(cfg["bits"]), **cfg["draft"]
        )
    )
    with (
        att.rust_window(not a.scalar),
        api.fused_residual(),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=cfg["capacity"],
            retain_prefill=True,
            draft=proposal,
            window_limit=0 if a.scalar else cfg["window"],
            **cfg["settings"],
        ) as runner,
        api.fused_residual(False),
    ):
        ev.check(runner.head is None, "No shortlist on the target")
        plan = runner.w3_prefill_plan()
        print("ready", torch.cuda.max_memory_allocated(), flush=True)
        methods = check.MODES[:1] if a.scalar else check.MTP
        for name in methods:
            verified = {}
            for k, inputs in prompts.items():
                with session(api, att, runner, plan, name) as calls:
                    item = proof(runner, inputs, k, tok)
                if a.scalar:
                    d["proof"][k] = item
                else:
                    study.equal(
                        item,
                        reference["proof"][k],
                        "Wrong target proof " + name + " " + k,
                    )
                stamp = history(runner, name, item["tokens"])
                verified[k] = stamp | {
                    "proof": ev.fingerprint(item),
                    "mixer": dict(calls),
                }
                print(
                    "proof",
                    name,
                    k,
                    item["tokens"],
                    item["eos"],
                    stamp["periodic"],
                    stamp["widths"],
                    item.get("structured"),
                    dict(calls),
                    flush=True,
                )
            d["verified_cases"][name] = verified
        for name, k in check.order(a.scalar):
            gold = d["proof"][k]
            with session(api, att, runner, plan, name) as calls:
                row = timed(runner, prompts[k], gold, k)
            row.update(
                mode=name,
                case=k,
                mixer=dict(calls),
                **history(runner, name, gold["tokens"]),
            )
            study.equal(
                d["verified_cases"][name][k]["history"],
                row["history"],
                "Changed timed blocks",
            )
            d["runs"].append(row)
            print(
                "sample",
                name,
                k,
                *(round(v, 2) for v in check.rates(row, gold["tokens"], k).values()),
                flush=True,
            )


@torch.inference_mode()
def run(a):
    r.setup()
    fixture = bench.tokens(a.fixtures)
    manifest = bench.manifest(fixture)
    ev.check(ev.fingerprint(manifest) == check.FIXTURE, "Different fixture")
    ref, source, _ = check.quality.target(a.inputs, check.PROFILE, True)
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / ("scalar.json" if a.scalar else "mtp.json")
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Use a new folder")
    path = a.private / (check.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == source, "Wrong W3 cache")
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        config=check.policy(),
        source=source,
        fixtures=manifest,
        scalar=a.scalar,
        proof={},
        verified_cases={},
        runs=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    ev.check(d["revision"] == ref["revision"], "Different model")
    if not a.scalar:
        reference = ev.read(a.folder / "scalar.json")
        check.validate(reference, reference, a.inputs, True, True)
        d.update(proof=reference["proof"], anchor=reference["verified"])
    else:
        reference = d
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    torch.cuda.reset_peak_memory_stats()
    modules = dash.modules()
    api = modules[0]
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    tensors = {
        k: torch.tensor([v], device="cuda", dtype=torch.long)
        for k, v in fixture.items()
    }
    execute(model, modules, a, d, tensors, tok, reference)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(
        check.validate(ev.read(pending), reference, a.inputs, True, a.scalar)["counts"],
        flush=True,
    )
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "fixtures", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--scalar", action="store_true")
    run(p.parse_args())
