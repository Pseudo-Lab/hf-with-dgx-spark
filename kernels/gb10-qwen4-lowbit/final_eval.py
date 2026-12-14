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


@torch.inference_mode()
def answer(model, runner, tok, case):
    task, subject, idx, prompt, gold = case
    x = r.q.encode(tok, prompt)
    limit = holdout.LIMITS[task]
    if x.input_ids.size(1) + limit - 1 > 2048:
        raise ValueError("Out of context range")
    if runner is None:
        generated, logits = r.native(model, x, limit)
    else:
        generated, scores = runner.generate(x.input_ids, limit, output_logits=True)
        logits = torch.cat(scores).view(len(generated), -1).float()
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
        "logits_sha256": accuracy.checksum(logits),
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
            letter=option,
        )
    else:
        item.update(holdout.arithmetic(text, gold, item["eos"]))
    return item


def measure(a):
    r.setup()
    output = a.folder / (a.profile + ".json")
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
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(grading.__file__), Path(holdout.__file__))
        },
    }
    data["results"] = []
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
        ctx = api.decoder(
            model,
            study.experiment.kernel(),
            rms=kernels.get_local_kernel(rms / "build"),
            router=True,
        )
    if output.is_file():
        if not a.resume:
            raise ValueError(
                "Record exists. Use --resume only with the same experiment."
            )
        prior = json.loads(output.read_text())
        for key in data:
            if key != "results":
                study.equal(data[key], prior[key], key)
        data["results"] = prior["results"]
    start = r.clock()
    with torch.inference_mode(), ctx as decoder:
        if decoder is not None:
            study.equal(r.runner_stamp(decoder, tok), record["traces"], "study traces")
        for i, case in enumerate(questions):
            if i < len(data["results"]):
                continue
            row = answer(model, decoder, tok, case)
            data["results"].append(row)
            if control and a.profile == "lossless-plus":
                study.equal(row, control["results"][i], f"answer {i}")
            if (i + 1) % 10 == 0:
                staged = output.with_suffix(".part")
                r.save(staged, data)
                staged.replace(output)
                print(i + 1, "elapsed", (r.clock() - start) / 1e9, flush=True)
    data["summary"] = holdout.validate(data, control or data)
    data["verified"] = study.signature(data["results"])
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
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    measure(args)
