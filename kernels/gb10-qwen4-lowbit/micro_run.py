"""Measure the parity-encoded four-bit Qwen4 expert codec on GB10."""

import argparse
import hashlib
from contextlib import ExitStack
from pathlib import Path

import kernels
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

import accelerated
import accuracy
import evidence as ev
import final_eval
import h16_run
import holdout
import micro_check as check
import micro_reference as reference
import record as r
import retrieval_check
import rust_evaluation
import search_check
import study
import wiki_trace


def non_experts(path):
    # Compare exact serialized values. Do not load two models onto the GPU.
    h = hashlib.sha256()
    with safe_open(path, framework="pt", device="cpu") as data:
        for key in sorted(data.keys()):
            if ".mlp.experts." in key:
                continue
            t = data.get_tensor(key)
            h.update(repr((key, tuple(t.shape), str(t.dtype))).encode())
            h.update(accuracy.bits(t).numpy())
    return h.hexdigest()


def sample(api, reader, index, w, buffer):
    i = index // 2
    label = "gate_up_proj" if not index % 2 else "down_proj"
    tensor = reader.tensor(
        f"{api.loader.PREFIX}{i}.mlp.experts.{label}", w.shape, torch.bfloat16
    )
    expert = (i * 73 + index % 2 * 127 + 9) % 256
    # One complete 16-row tile per matrix, including all 32-wide groups.
    expected = reference.cpu_encoder(tensor[expert : expert + 1, :16].clone())
    actual = w.low[expert : expert + 1, :1].cpu()
    study.equal(expected.shape, actual.shape, "Packed word shape")
    ev.check(torch.equal(expected, actual), "Different CPU and Rust words")
    raw = api.kernels.unpack(w)
    rust = api.microscale.audit_weights(w)
    ev.check(
        torch.equal(raw.view(torch.int16), rust.view(torch.int16)),
        "Mismatched native restoration",
    )
    del rust
    # Uniform row spacing with an offset that depends only on layer number.
    first = (29 * i + index % 2 * 13) % 128
    original = tensor[:, first::128].contiguous().to(w.low.device).float()
    decoded = raw[:, first::128].float()
    mag = original.square().sum(dtype=torch.float64).item()

    def err(z):
        return (original - z).square().sum(dtype=torch.float64).item()

    return {
        "index": index,
        "matrix": label,
        "expert": expert,
        "cpu_words": expected.numel(),
        "cpu_sha256": accuracy.checksum(expected),
        "rust_sha256": accuracy.checksum(actual),
        "decoded": wiki_trace.digest(raw, buffer),
        "values": raw.numel(),
        "bytes": w.nbytes,
        "first": first,
        "reference_power": mag,
        "sample": original.numel(),
        "ordinary": err(reference.mxfp4(original, False)),
        "midmax": err(reference.mxfp4(original)),
        "parity": err(decoded),
    }


def convert(a, api, path, prior):
    if path.exists() or not path.parent.is_dir():
        raise ValueError(
            "Use an empty local cache destination and existing private directory"
        )
    base = a.private / "ring-mid.safetensors"
    ev.check(
        study.file_hash(base) == prior["cache"]["sha256"],
        "Expected the measured W3 cache",
    )
    torch.cuda.reset_peak_memory_stats()
    model, elapsed = h16_run.clock(lambda: api.load_microscale(a.root))
    data = {
        "convert_s": elapsed,
        "model_bytes": sum(v.nbytes for v in model.state_dict().values()),
        "peak": torch.cuda.max_memory_allocated(),
        "prior": prior["verified"],
    }
    print("converted", elapsed, data["model_bytes"], flush=True)
    source = h16_run.matrices(model)
    ev.check(len(source) == 80, "Missing Qwen4 expert matrices")
    buffer = torch.empty(8 * 2**20, dtype=torch.uint8, device="cpu")
    payload = [wiki_trace.digest(w.low, buffer) for w in source]
    _, data["save_s"] = h16_run.clock(lambda: api.save_cache(model, path))
    del model, source
    accelerated.release()
    data["cache"] = study.file_hash(path)
    data["cache_bytes"] = path.stat().st_size
    data["non_expert"] = non_experts(path)
    data["prior_non_expert"] = non_experts(base)
    ev.check(
        data["non_expert"] == data["prior_non_expert"], "Non-expert weights changed"
    )
    model, data["load_s"] = h16_run.clock(lambda: api.load_cache(a.root, path))
    reader = api.loader._Shards(a.root)
    rows = []
    for i, w in enumerate(h16_run.matrices(model)):
        ev.check(
            type(w) is api.microscale.Expert and w.check() == check.SHAPES[i],
            "Bad cache projection",
        )
        row = sample(api, reader, i, w, buffer)
        row.update(packed=payload[i], reloaded=wiki_trace.digest(w.low, buffer))
        ev.check(row["packed"] == row["reloaded"], "Payload changed in cache")
        rows.append(row)
        if len(rows) % 10 == 0:
            print("matrices", len(rows), flush=True)
    data["matrices"] = rows
    return data


def classic(a, api, att, rms, model, tok):
    api.interleave_(model)
    with api.decoder(model, att, rms=rms, router=True) as runner:
        traces = r.runner_stamp(runner, tok)
        print("classic traces", flush=True)
        torch.cuda.empty_cache()
        wiki = accuracy.wikitext(model, tok, a.private / "wiki")
        print("WikiText-2", accuracy.distribution(wiki["blocks"]), flush=True)
    return {"traces": traces, "wiki": wiki}


def evaluate(
    a, api, att, rms, rust, model, tok, control, base, *, profile=check.PROFILE
):
    cases = list(holdout.questions(r.q))
    bits = check.expert_check.PACK
    data = {
        "control": base["verified"],
        "protocol": base["protocol"],
        "classic": control["verified"],
        "depth": 7,
        "projection_bits": bits,
        "inputs": holdout.INPUT_SHA,
    }
    _, data["prepare_s"] = h16_run.clock(lambda: api.prepare_(model))
    draft = api.load_mtp(
        a.root, depth=7, adaptive=True, binary=rust, projection_bits=tuple(bits)
    )
    data["draft_bytes"] = draft.nbytes
    data["packed_layers"] = sum(
        isinstance(m, rust.DraftVector) for m in draft.network.modules()
    )
    rows = []
    histories = []
    coverage = []
    with ExitStack() as stack:
        with api.front.observe(graph_only=True) as calls:
            runner = stack.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    accelerated=True,
                    draft=draft,
                    screen_head=False,
                    retain_prefill=True,
                    capacity=2048,
                )
            )
        data["calls"] = [name for name in calls if name.startswith(("p4_", "w3_"))]
        data["prefill_bytes"] = runner.prefill_bytes
        ev.check(runner.head is None, "Do not screen full vocabulary rows")
        observed = r.runner_stamp(runner, tok)
        study.equal(observed, control["traces"], "Classic IDs, logits and cache")
        data["traces"] = ev.fingerprint(observed)
        print("verified", len(data["calls"]), "expert calls", flush=True)
        buffer = torch.empty(8 * 2**20, dtype=torch.uint8, device="cpu")
        for i, case in enumerate(cases):
            row, _, ids = final_eval.answer(None, runner, tok, case, buffer)
            rows.append(row)
            histories.append(ids)
            coverage.append(
                {
                    "row_digest": ev.fingerprint(row),
                    "ids_sha256": row["ids_sha256"],
                    "output_sha256": row["output_sha256"],
                    "eos": row["eos"],
                    "logits_sha256": row["logits_sha256"],
                    "output_tokens": len(ids),
                    "projected": 0,
                    **accelerated.coverage(runner, 7, len(ids)),
                }
            )
            if (i + 1) % 25 == 0:
                print("answers", i + 1, sum(r["correct"] for r in rows), flush=True)
        data["results"] = rows
        data["full"] = coverage
        r.save(a.private / "holdout" / (profile + ".json"), histories)
        torch.cuda.reset_peak_memory_stats()
        data["timed"] = rust_evaluation.time_ids(runner, tok, cases, rows, 7)
        data["peak"] = torch.cuda.max_memory_allocated()
    # Catch unintended writes from any expert or graph.
    if profile != check.PROFILE:
        return data
    slab = torch.empty(8 * 2**20, dtype=torch.uint8, device="cpu")
    data["after"] = [wiki_trace.digest(w.low, slab) for w in h16_run.matrices(model)]
    return data


@torch.inference_mode()
def run(a):
    r.setup()
    ref, base, prior = check.controls(a.records, a.panel, a.parity, True)
    dst = a.out / (a.mode + ".json")
    ev.check(not dst.exists(), "Use a fresh measurement path")
    path = a.private / (check.PROFILE + ".safetensors")
    data = r.environment(
        [retrieval_check.source(name) for name in sorted(check.SOURCES)]
    )
    data.update(
        profile=check.PROFILE,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    api, rust, att, rms = [
        kernels.get_local_kernel(p / "build") for p in search_check.BUILDS
    ]
    if a.mode == "weights":
        data.update(convert(a, api, path, prior))
    else:
        weights = ev.read(a.out / "weights.json")
        check.weights(weights, ref, prior, True)
        ev.check(study.file_hash(path) == weights["cache"], "Different packed model")
        data.update(weights=weights["verified"])
        model = api.load_cache(a.root, path)
        tok = AutoTokenizer.from_pretrained(
            a.root / "tokenizer-compat", local_files_only=True
        )
        if a.mode == "classic":
            data.update(classic(a, api, att, rms, model, tok))
        else:
            control = ev.read(a.out / "classic.json")
            check.classic(control, weights, ref, True)
            data.update(evaluate(a, api, att, rms, rust, model, tok, control, base))
    data["verified"] = ev.fingerprint(data)
    r.save(dst.with_suffix(".pending"), data)
    if a.mode == "weights":
        check.weights(data, ref, prior, True)
    elif a.mode == "classic":
        check.classic(data, weights, ref, True)
    else:
        check.answers(data, weights, control, base, ref, True)
    dst.with_suffix(".pending").replace(dst)
    print("verified", a.mode, data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "records", "panel", "parity", "out", "private"):
        p.add_argument(n, type=Path)
    p.add_argument("mode", choices=("weights", "classic", "answers"))
    run(p.parse_args())
