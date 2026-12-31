"""Fixed text windows for a single stream and ten synchronous GB10 requests."""

import argparse
import gc
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer, BatchEncoding

import accelerated
import accuracy
import batch_run
import book_check as audit
import book_inputs as book
import boundary
import evidence as ev
import greedy_check as greedy
import record as r
import study
import summarize
import verify_weights


def timed(worker, items, index, depth):
    start = r.clock()
    ids, _, _, times = batch_run.query(worker, items, book.TG, full=False, fixed=True)
    end = r.clock()
    ev.check(
        len(times) == book.TG and all(len(t) == book.TG for t in ids),
        "Incorrect stream length",
    )
    return {
        "first": index,
        "ttft": times[0] - start,
        "decode": times[-1] - times[0],
        "total": end - start,
        "tokens": [accuracy.digest(row) for row in ids],
        "steps": accelerated.coverage(worker, depth, book.TG) if depth else None,
    }


def check_wide(worker, inputs, reference):
    observed = []
    for j in range(0, len(inputs), book.WIDTH):
        xs = inputs[j : j + book.WIDTH]
        ids, values, slots, _ = batch_run.query(
            worker, xs, book.TG, full=True, fixed=True
        )
        for x, tokens, mat, slot in zip(xs, ids, values, slots, strict=True):
            raw = torch.cat(mat).view(book.TG, ev.V).float()
            processed = raw.clone()
            processed[:, list(ev.EOS)] = -torch.inf
            n = x.size(1) + book.TG - 1
            ev.check(slot.length == n == int(slot.position.item()), "Position")
            state = r.cache_stamp(r.from_runner(slot, n), n)
            row = boundary.stats(tokens, raw, processed, x, state)
            row["ids_sha256"] = accuracy.digest(x[0].tolist())
            observed.append(row)
    study.equal(observed, reference, "Concurrent logits, scores and final state")
    return ev.fingerprint(observed)


def serial(api, model, inputs, prior, data, a):
    if a.profile != "lossless-plus":
        data["restored"] = verify_weights.verify(
            api, model, a.root, a.private, lossless=False
        )
        study.equal(data["restored"], prior["weights"], "restored reference")
    rows = []
    with torch.inference_mode():
        for j, x in enumerate(inputs):
            prompt = BatchEncoding(
                {"input_ids": x, "attention_mask": torch.ones_like(x)}
            )
            row = boundary.native(model, prompt, book.TG)
            row["ids_sha256"] = accuracy.digest(x[0].tolist())
            rows.append(row)
            print("serial", a.profile, j + 1, flush=True)
    data["fixed"] = rows


def candidate(api, model, inputs, warm, control, prior, data, a):
    exact = a.profile == "lossless-plus"
    att = study.experiment.kernel()
    rms = kernels.get_local_kernel(summarize.RMS / "build")
    data["control"] = control["verified"]
    data["modes"] = {}
    data["binary_build"] = study.experiment.check_build(greedy.RUST)
    binary = kernels.get_local_kernel(greedy.RUST / "build")
    for mt in (False, True):
        draft = (
            api.load_mtp(a.root, depth=5, adaptive=True, binary=binary) if mt else None
        )
        torch.cuda.reset_peak_memory_stats()
        with (
            torch.inference_mode(),
            api.decoder(
                model,
                att,
                rms=rms,
                router=True,
                accelerated=True,
                capacity=4096,
                draft=draft,
                screen_head=exact,
                retain_prefill=exact,
            ) as runner,
        ):
            ev.check(runner.front is not None, "Missing expert prefill")
            if mt:
                data.update(
                    method="resident-rust-mtauto" if exact else "rust-mtauto",
                    binary={
                        "index": runner.head.index.nbytes if exact else 0,
                        "retained": runner.prefill_bytes,
                        "bytes": draft.nbytes,
                    },
                )
            for mode in ("mtp",) if mt else ("single", "ten"):
                size = book.WIDTH if mode == "ten" else 1
                worker = runner if size == 1 else runner.batch(size)
                batch_run.query(worker, warm[:size], book.TG, full=False, fixed=True)
                if size > 1:
                    data["full"] = check_wide(worker, inputs, control["fixed"])
                shots = []
                for j in range(0, book.SAMPLES, size):
                    shot = timed(worker, inputs[j : j + size], j, 5 if mt else 0)
                    audit.check_ids(shot, j, size, control["fixed"])
                    shots.append(shot)
                    print(
                        mode,
                        j,
                        round(size * 1e9 * (book.TG - 1) / shot["decode"], 2),
                        flush=True,
                    )
                data["modes"][mode] = shots
                del worker
            data.setdefault("peak_bytes", []).append(torch.cuda.max_memory_allocated())
        del draft, runner
        gc.collect()
        torch.cuda.empty_cache()
    data["weights"] = verify_weights.verify(
        api, model, a.root, a.private, lossless=exact
    )
    study.equal(data["weights"], prior["weights"], "target weights")


def run(a):
    r.setup()
    dest = a.out / a.profile / (a.mode + ".json")
    ev.check(not dest.exists(), "Use a new measurement path")
    native = a.mode == "control"
    stock = native and a.profile == "lossless-plus"
    name = "reference" if stock else a.profile
    base = ev.read(a.records / "reference.json")
    prior = ev.read(a.records / (name + ".json"))
    ev.validate(prior, base)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    requests = list(book.requests(tok, a.text))
    prompts = [m for _, m in requests]
    ev.check(ev.fingerprint(prompts) == book.EXPECTED, "Changed prompt sampling")
    ids = [torch.tensor([x], device="cuda", dtype=torch.int64) for x, _ in requests]
    warm, inputs = ids[: book.WIDTH], ids[book.WIDTH :]
    data = r.environment(
        [summarize.SOURCES.get(f, ev.HERE) / f for f in sorted(audit.SOURCES)]
    )
    data.update(
        profile=name,
        prompts=prompts,
        traces_sha256=ev.fingerprint(prior["traces"]),
        build={
            p.name: study.experiment.check_build(p)
            for p in (ev.HERE, summarize.ATTN, summarize.RMS)
        },
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    if stock:
        model = r.b.load_model(a.root)
    else:
        model = (
            api.load_lossless(a.root, dense="extended")
            if a.profile == "lossless-plus"
            else api.load_cache(a.root, a.private / (name + ".safetensors"))
        )
        api.prepare_(model)
    if native:
        serial(api, model, inputs, prior, data, a)
    else:
        control = ev.read(dest.parent / "control.json")
        audit.reference(control, base if name == "lossless-plus" else prior, True)
        candidate(api, model, inputs, warm, control, prior, data, a)
    data["verified"] = ev.fingerprint(data)
    if native:
        audit.reference(data, prior, True)
    else:
        audit.validate(data, control, prior, True)
    r.save(dest, data)
    print("verified", name, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("control", "candidate"))
    cli.add_argument("profile", choices=audit.PROFILES)
    for key in ("root", "text", "records", "private", "out"):
        cli.add_argument(key, type=Path)
    run(cli.parse_args())
