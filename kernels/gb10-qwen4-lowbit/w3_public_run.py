"""Time the two cyclic W3 operators in both orders on the tagged public panel."""

import argparse
import importlib
from contextlib import ExitStack
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import evidence as ev
import h16_run as mma
import public_local
import public_suite
import record as r
import retrieval_check
import study
import w3_public_check as check


def scores(runner, tok, question):
    tag, _, text = question
    prompt = (
        tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )["input_ids"]
        .contiguous()
        .cuda()
    )
    ids, saved = runner.generate(prompt, 512, output_logits=True)
    n = len(ids)
    length = prompt.size(1) + n - 1
    ev.check(
        n >= 2 and runner.length == length == runner.position.item(),
        "Missing final target state",
    )
    logits = torch.cat(saved).reshape(n, -1).float()
    ev.check(
        logits.shape == (n, ev.V)
        and torch.isfinite(logits).all()
        and logits.argmax(-1).tolist() == ids,
        "Invalid scores or greedy IDs",
    )
    return {
        "tag": tag,
        "ids_sha256": accuracy.digest(prompt[0].tolist()),
        "output_sha256": accuracy.digest(ids),
        "stop": "stop" if ids[-1] in ev.EOS else "length",
        "output_tokens": n,
        "logits": accuracy.checksum(logits),
        "state": r.cache_stamp(r.from_runner(runner, length), length),
        **accelerated.coverage(runner, 7, n),
    }


@torch.inference_mode()
def trial(i, method, api, binary, att, rms, root, path, tok, questions, control):
    use = method == "C"
    packed = check.w3.expert_check.PACK
    row = {"index": i, "method": method}
    model, row["load_s"] = mma.clock(lambda: api.load_cache(root, path))
    _, row["prepare_s"] = mma.clock(lambda: api.prepare_(model, rust_w3=use))
    row["storage"] = mma.inspect(model, ring=True)
    weights = mma.matrices(model)
    row["rust_matrices"] = sum(getattr(w, "rust_w3", False) for w in weights)
    draft, row["draft_s"] = mma.clock(
        lambda: api.load_mtp(
            root, depth=7, adaptive=True, binary=binary, projection_bits=tuple(packed)
        )
    )
    row["draft_bytes"] = draft.nbytes
    row["packed_layers"] = sum(
        isinstance(m, binary.DraftVector) for m in draft.network.modules()
    )
    start = r.clock()
    with ExitStack() as stack:
        with api.front.observe(graph_only=True) as hits:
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
        row["capture_s"] = (r.clock() - start) / 1e9
        row["calls"] = [
            k
            for k in hits
            if k
            in (
                "w3_up",
                "w3_down",
                "tc_up",
                "tc_down",
                "ph_up",
                "ph_down",
                "pw_up",
                "pw_down",
            )
        ]
        row["prefill_bytes"] = runner.prefill_bytes
        check.w3.setup(row)
        traces = r.runner_stamp(runner, tok)
        study.equal(traces, control["traces"], "Fixed W3 prompts")
        row["traces"] = ev.fingerprint(traces)
        if i < 2:
            row["full"] = []
            for question in questions:
                row["full"].append(scores(runner, tok, question))
                print(
                    i,
                    "verified positions",
                    question[0],
                    row["full"][-1]["output_tokens"],
                    flush=True,
                )
        for j in (1, 2):
            public_local.measure(
                runner, tok, f"[request krew-w{j}]\nCount from one to fifty.", 128
            )
        data = []
        for tag, kind, text in questions:
            value = public_local.measure(runner, tok, text, 512)
            value.update(
                tag=tag,
                kind=kind,
                **accelerated.coverage(runner, 7, value["output_tokens"]),
            )
            data.append(value)
            print(i, method, tag, round(value["decode_tok_s"], 3), flush=True)
        row["public"] = {
            "source": public_suite.SOURCE,
            "sha256": public_suite.BENCH_SHA,
            "samples": data,
        }
    if i < 2:
        restore = (
            importlib.import_module(api.__name__ + ".w3").audit_weights
            if use
            else api.kernels.unpack
        )
        row["weights"] = [accuracy.checksum(restore(w)) for w in weights]
    return row


def run(a):
    out = a.out / "public.json"
    step = a.out / "public.partial"
    ev.check(not out.exists() and not step.exists(), "Use a clean path")
    r.setup()
    control, study_run, prior = check.controls(a.panel, a.records, True)
    path = a.private / "ring-mid.safetensors"
    study.equal(study.file_hash(path), control["cache"]["sha256"], "W3 cache")
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    packages = check.w3.core.BUILDS
    data.update(
        build={p.name: study.experiment.check_build(p) for p in packages},
        cache=control["cache"]["sha256"],
        fixed=study_run["verified"],
        baseline=prior["verified"],
        runs=[],
    )
    modules = [kernels.get_local_kernel(p / "build") for p in packages]
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    questions = list(public_suite.standard_inputs(a.source, 2))
    for i, key in enumerate(check.ORDER):
        print("begin", i, key, flush=True)
        data["runs"].append(
            trial(i, key, *modules, a.root, path, tok, questions, control)
        )
        r.save(step, data)
        check.partial(data["runs"], control, study_run, prior)
        accelerated.release()
    data["verified"] = ev.fingerprint(data)
    check.verify(data, control, study_run, prior, True)
    r.save(step, data)
    step.rename(out)
    print("verified", data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "panel", "records", "private", "source", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
