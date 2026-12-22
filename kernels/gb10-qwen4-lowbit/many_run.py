"""Exact Qwen4 scaling, one model, one GB10, disjoint request state."""

import argparse
import importlib
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import batch_check as batch
import batch_run as client
import boundary
import evidence as ev
import expert_run as layouts
import holdout
import many_check as check
import record as r
import study
import summarize
import verify_weights
import wiki_trace


def inputs(root, answers, positions):
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    cases = list(holdout.questions(r.q))
    work = []
    for i in positions:
        task, subject, key, prompt, _ = cases[i]
        expected = answers["results"][i]
        x = r.q.encode(tok, prompt)
        ev.check(
            (task, subject, key)
            == tuple(expected[k] for k in ("task", "subject", "row"))
            and accuracy.digest(x.input_ids[0].tolist()) == expected["ids_sha256"]
            and x.input_ids.size(1) + max(batch.COUNT, holdout.LIMITS[task]) - 1
            <= 2048,
            "Different input at holdout position " + str(i),
        )
        work.append(x)
    return tok, work


def native(a, tok, work, record, base):
    model = r.b.load_model(a.root)
    study.equal(r.native_stamp(model, tok), base["traces"], "native traces")
    record.update(selection=check.selected(), fixed=[])
    with torch.inference_mode():
        for j, x in enumerate(work):
            row = boundary.native(model, x, batch.COUNT)
            row["ids_sha256"] = accuracy.digest(x.input_ids[0].tolist())
            record["fixed"].append(row)
            print("native", j + 1, x.input_ids.size(1), flush=True)


def proof(group, indices, work, fixed):
    xs = [work[i].input_ids for i in indices]
    ids, mats, slots, _ = client.query(group, xs, batch.COUNT, full=True, fixed=True)
    result = []
    for j, x, tokens, logits, slot in zip(indices, xs, ids, mats, slots, strict=True):
        n = x.size(1) + batch.COUNT - 1
        ev.check(slot.length == n == int(slot.position.item()), "Wrong slot length")
        state = r.cache_stamp(r.from_runner(slot, n), n)
        raw = torch.cat(logits).view(batch.COUNT, ev.V).float()
        scores = raw.clone()
        scores[:, list(ev.EOS)] = -torch.inf
        trace = boundary.stats(tokens, raw, scores, x, state)
        trace["ids_sha256"] = accuracy.digest(x[0].tolist())
        study.equal(
            trace,
            fixed[j],
            "fixed logits, processed scores, tokens and all private state",
        )
        result.append(trace)
    return result


def fixed_passes(api, runner, work, record, native):
    batch_cls = importlib.import_module(api.__name__ + ".batch").Batch
    fixed = native["fixed"]
    for step, method in enumerate(check.ORDER):
        width = check.WIDTH[method]
        print("prepare", step, method, width, flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = r.clock()
        if method == "D":
            group = batch_cls(runner, width, combine_experts=False)
        else:
            group = runner.batch(width)
        prep = (r.clock() - start) / 1e9
        schedule = check.groups(step)
        guards = client.guards(group, [work[j].input_ids for j in schedule[0]])
        serial = []
        for indices in schedule:
            serial.extend(proof(group, indices, work, fixed))
        before = runner.head.projected
        timed = [client.timed(group, row, work, fixed) for row in schedule]
        observation = {
            "step": step,
            "method": method,
            "width": group.width,
            "combined": group.combine_experts,
            "expert_width": group.width
            if group.combine_experts
            else max(sum(group.part_sizes[span]) for span in group.stripes),
            "guard_count": guards,
            "full": ev.fingerprint(serial),
            "timed": timed,
            "setup_s": prep,
            "screened": runner.head.projected - before,
            "peak_bytes": torch.cuda.max_memory_allocated(),
        }
        check.check_run(observation, step, fixed, record["storage"]["total"])
        record["runs"].append(observation)
        print(
            "timed",
            step,
            method,
            batch.rates(timed, width, requests=check.N),
            observation["peak_bytes"],
            flush=True,
        )
        del group
        accelerated.release()


def open_proof(group, xs, limit, indices, labels, buffer):
    expected = check.natural_case(indices, labels)
    tokens, logits = group.generate(xs, limit, output_logits=True)
    records = []
    for i, ids, scores, prompt in zip(indices, tokens, logits, xs, strict=True):
        raw = torch.cat(scores).view(len(ids), ev.V).float()
        if not torch.isfinite(raw).all() or raw.argmax(dim=-1).tolist() != ids:
            raise RuntimeError("Wrong greedy prediction")
        row = {
            "ids_sha256": accuracy.digest(prompt[0].tolist()),
            "output_sha256": accuracy.digest(ids),
            "length": len(ids),
            "eos": ids[-1] in accuracy.EOS,
            "logits_sha256": wiki_trace.digest(raw, buffer),
        }
        study.equal(row, check.natural_case([i], labels)[0], "raw output or EOS")
        records.append(row)
    study.equal(records, expected, "natural responses in order")
    return ev.fingerprint(records)


def open_passes(runner, work, record, labels):
    buffer = torch.empty(64 * 2**20, dtype=torch.uint8, device="cpu")
    record["setup_s"] = {}
    for j, indices in enumerate(check.natural_groups()):
        width = len(indices)
        print("prepare natural", j, width, flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = r.clock()
        group = runner.batch(width)
        setup = (r.clock() - start) / 1e9
        xs = [work[i].input_ids for i in indices]
        limit = holdout.LIMITS[labels[indices[0]]["task"]]
        full = open_proof(group, xs, limit, indices, labels, buffer)
        before = runner.head.projected
        start = r.clock()
        ids, _ = group.generate(xs, limit)
        end = r.clock()
        ev.check(len(group.arrivals) == max(map(len, ids)), "Stopped at the wrong step")
        row = {
            "requests": indices,
            "width": group.width,
            "first_ns": group.arrivals[0] - start,
            "last_ns": group.arrivals[-1] - start,
            "total_ns": end - start,
            "output_sha256": [accuracy.digest(t) for t in ids],
            "lengths": [len(t) for t in ids],
            "limit": limit,
            "full": full,
            "screened": runner.head.projected - before,
            "peak_bytes": torch.cuda.max_memory_allocated(),
        }
        check.check_tail(row, indices, labels)
        record["runs"].append(row)
        record["setup_s"].setdefault(str(width), []).append(setup)
        print(
            "natural",
            j,
            width,
            sum(row["lengths"]),
            round((end - start) / 1e9, 3),
            flush=True,
        )
        del group
        accelerated.release()


def candidate(a, tok, work, record, reference, prior, answers):
    record["reference_sha256"] = reference["verified"]

    def capture(api, runner):
        if a.mode == "fixed":
            fixed_passes(api, runner, work, record, reference)
        else:
            open_passes(runner, work, record, answers["results"])

    measured(a, tok, record, prior, capture)


def measured(a, tok, record, prior, capture):
    """Use the same pinned no-draft target and audit it after the last pass."""
    api = kernels.get_local_kernel(ev.HERE / "build")
    att = study.experiment.kernel()
    rms = kernels.get_local_kernel(summarize.RMS / "build")
    model = api.load_lossless(a.root, dense="extended")
    api.prepare_(model, rust_experts=True)
    record.update(
        qkv_native=layouts.qkv_size(model),
        extra_native=layouts.attention_size(api, model),
        runs=[],
    )
    layouts.switch_qkv(api, model, True)
    layouts.switch_attention(api, model, True)
    record.update(
        qkv=layouts.qkv_size(model),
        extra=layouts.attention_size(api, model),
        storage=layouts.sizes(model),
    )
    accelerated.release()
    start = r.clock()
    with (
        torch.inference_mode(),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            screen_head=True,
            screen_bits=4,
            rust_gate_kv=True,
            retain_prefill=True,
            capacity=2048,
        ) as runner,
    ):
        record.update(
            capture_s=(r.clock() - start) / 1e9,
            prefill_bytes=runner.prefill_bytes,
            head_bytes=runner.head.index.nbytes,
            screen_bits=4,
            gate_kv=layouts.gate_layout(runner),
            capacity=runner.capacity,
            draft=runner.predictor is not None,
        )
        check.layout(record, prior)
        study.equal(
            r.runner_stamp(runner, tok), prior["traces"], "serial logits and caches"
        )
        capture(api, runner)
    del runner
    accelerated.release()
    record["weights"] = verify_weights.verify(
        api, model, a.root, a.private, lossless=True
    )
    study.equal(record["weights"], prior["weights"], "lossless payload")


def main(a):
    dest = a.out / (a.mode + ".json")
    if dest.exists():
        raise FileExistsError(dest)
    r.setup()
    base, target, answers = check.controls(a.records, a.holdout, True)
    reference = a.mode == "reference"
    prior = base if reference else target
    data = r.environment(
        [summarize.SOURCES.get(k, ev.HERE) / k for k in sorted(check.SOURCES)]
    )
    data.update(
        profile=prior["profile"],
        traces_sha256=ev.fingerprint(prior["traces"]),
        answers_sha256=answers["verified"],
        build={
            p.name: study.experiment.check_build(p)
            for p in (ev.HERE, summarize.ATTN, summarize.RMS)
        },
    )
    positions = range(450) if a.mode == "natural" else check.selected()
    tok, work = inputs(a.root, answers, positions)
    if reference:
        native(a, tok, work, data, prior)
    else:
        control = ev.read(a.out / "reference.json")
        check.audit_reference(control, base, answers, True)
        candidate(a, tok, work, data, control, prior, answers)
    data["verified"] = ev.fingerprint(data)
    if reference:
        check.audit_reference(data, base, answers, True)
    else:
        validate = check.natural if a.mode == "natural" else check.validate
        print(validate(data, control, base, target, answers, git=True))
    r.save(dest, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("reference", "fixed", "natural"))
    for name in ("root", "records", "private", "holdout", "out"):
        p.add_argument(name, type=Path)
    main(p.parse_args())
