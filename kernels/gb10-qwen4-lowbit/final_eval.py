"""Evaluate fixed finalists on new KMMLU questions and matched KO/EN arithmetic."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accuracy
import grading
import holdout
import record as r
import study
import wiki_trace


@torch.inference_mode()
def answer(model, runner, tok, case, buffer):
    task, subject, idx, prompt, gold = case
    x = r.q.encode(tok, prompt)
    limit = holdout.LIMITS[task]
    if x.input_ids.size(1) + limit - 1 > 2048:
        raise ValueError("Out of context range")
    start = r.clock()
    if runner is None:
        generated, logits = r.native(model, x, limit)
    else:
        generated, scores = runner.generate(x.input_ids, limit, output_logits=True)
        logits = torch.cat(scores).view(len(generated), -1).float()
    duration = (r.clock() - start) / 1e9
    if logits.shape != (len(generated), 248320) or not torch.isfinite(logits).all():
        raise ValueError("Expected finite whole-vocabulary scores")
    if logits.argmax(dim=-1).tolist() != generated:
        raise RuntimeError("Greedy output does not match raw argmax")
    item = {
        "task": task,
        "subject": subject,
        "row": idx,
        "ids_sha256": accuracy.digest(x.input_ids[0].tolist()),
        "length": len(generated),
        "eos": generated[-1] in accuracy.EOS,
        "output_sha256": accuracy.digest(generated),
        "logits_sha256": wiki_trace.digest(logits, buffer),
    }
    text = tok.decode(generated, skip_special_tokens=True)
    if task == "kmmlu":
        first = r.q.grade_choices(
            logits[0, 32:36].tolist(), generated[0], [32, 33, 34, 35], gold
        )
        option = grading.leading(text)
        item.update(
            correct=option == gold,
            first=first["correct"],
            choice=first["choice_correct"],
            option_logits=first["scores"],
            letter=option,
        )
    else:
        item.update(holdout.arithmetic(text, gold, item["eos"]))
    return item, duration, generated


def measure(a):
    r.setup()
    if a.profile == "reference" and (a.engine != "classic" or a.cache):
        raise ValueError("Use the native, uncached reference")
    if a.profile == "lossless-plus" and a.cache:
        raise ValueError("Lossless weights use the original checkpoint")
    if a.engine.startswith("df") and a.dflash_root is None:
        raise ValueError("Provide a pinned local DFlash2 draft")
    output = a.folder / (a.profile + ".json")
    private = a.private / "holdout" / (a.profile + ".json")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    questions = list(holdout.questions(r.q))
    if len(questions) != 450:
        raise RuntimeError("Expected 450 held-out test cases")
    api = kernels.get_local_kernel(r.HERE / "build")
    data = study.environment(api)
    data["profile"] = a.profile
    data["protocol"] = {
        "kmmlu": [r.q.DATASET, r.q.DATA_REV],
        "ko": list(holdout.KOREAN),
        "en": list(holdout.ENGLISH),
        "limits": holdout.LIMITS,
        "seed": holdout.SEED,
        "inputs": holdout.INPUT_SHA,
        "counts": holdout.COUNTS,
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                Path(grading.__file__),
                Path(holdout.__file__),
                Path(wiki_trace.__file__),
            )
        },
    }
    data["engine"] = "native" if a.profile == "reference" else a.engine
    data["cache"] = a.cache
    data["results"] = []
    data["seconds"] = []
    tokens = []
    record = json.loads((a.records / f"{a.profile}.json").read_text())
    if record["profile"] != a.profile or (
        a.profile != "reference" and not record.get("verified")
    ):
        raise ValueError("Run the full study before the independent evaluation")
    data["study_traces"] = study.signature(record["traces"])
    control = None
    if a.profile == "reference":
        model = r.b.load_model(a.root)
        ctx = nullcontext()
    else:
        control = json.loads((a.folder / "reference.json").read_text())
        if not control.get("verified") or data["protocol"] != control["protocol"]:
            raise ValueError("Run a matching baseline first")
        rms = study.experiment.RMS
        data["build"][rms.name] = study.experiment.check_build(rms)
        path = a.private / (a.profile + ".safetensors")
        if a.profile != "lossless-plus" and a.cache:
            model = api.interleave_(api.load_cache(a.root, path))
        else:
            model = study.load(api, a.root, a.profile, a.records, a.private, {}, False)
        if a.engine != "classic":
            api.prepare_(model)
        draft = None
        if a.engine.startswith("mtp"):
            draft = api.load_mtp(a.root, depth=int(a.engine[-1]))
        if a.engine.startswith("df"):
            draft = api.load_dflash(
                a.root,
                a.dflash_root,
                depth=7 if a.engine == "dfauto" else int(a.engine[-1]),
                adaptive=a.engine == "dfauto",
            )
            data["draft_sha256"] = api.parallel.DIGEST
        ctx = api.decoder(
            model,
            study.experiment.kernel(),
            rms=kernels.get_local_kernel(rms / "build"),
            router=True,
            accelerated=a.engine != "classic",
            draft=draft,
        )
    if output.is_file():
        if not a.resume:
            raise ValueError(
                "Record exists. Use --resume only with the same experiment."
            )
        prior = json.loads(output.read_text())
        for key in data:
            if key not in ("results", "seconds"):
                study.equal(data[key], prior[key], key)
        data["results"] = prior["results"]
        data["seconds"] = prior["seconds"]
        tokens = json.loads(private.read_text())[: len(data["results"])]
        for row, ids in zip(data["results"], tokens, strict=True):
            study.equal(row["output_sha256"], accuracy.digest(ids), "restart tokens")
        if len(data["seconds"]) != len(tokens):
            raise ValueError("Missing request timings")
    buffer = torch.empty(64 * 2**20, dtype=torch.uint8, device="cpu")
    start = r.clock()
    with torch.inference_mode(), ctx as decoder:
        if decoder is not None:
            study.equal(r.runner_stamp(decoder, tok), record["traces"], "study traces")
        for i, case in enumerate(questions):
            if i < len(data["results"]):
                continue
            row, duration, ids = answer(model, decoder, tok, case, buffer)
            data["seconds"].append(duration)
            tokens.append(ids)
            data["results"].append(row)
            if control and a.profile == "lossless-plus":
                study.equal(row, control["results"][i], f"answer {i}")
            if (i + 1) % 10 == 0:
                staged_ids = private.with_suffix(".part")
                r.save(staged_ids, tokens)
                staged_ids.replace(private)
                staged = output.with_suffix(".part")
                r.save(staged, data)
                staged.replace(output)
                print(i + 1, "elapsed", (r.clock() - start) / 1e9, flush=True)
    data["summary"] = holdout.validate(data, control or data)
    data["verified"] = study.signature(data)
    r.save(output, data)
    print(
        a.profile,
        "complete",
        {name: s["correct"]["correct"] for name, s in data["summary"].items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "profile", choices=["reference", "lossless-plus", *study.MIXED, *study.UNIFORM]
    )
    parser.add_argument("folder", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("private", type=Path)
    parser.add_argument(
        "--engine",
        choices=(
            "classic",
            "stream",
            "mtp1",
            "mtp2",
            "mtp3",
            "dfauto",
            *[f"df{d}" for d in range(1, 8)],
        ),
        default="classic",
    )
    parser.add_argument("--dflash-root", type=Path)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    measure(args)
