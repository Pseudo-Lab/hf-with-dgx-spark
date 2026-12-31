"""Generate real continuations, then grade only explicit leading option labels."""

import argparse
import json
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accuracy
import grading
import record as r
import study


@torch.inference_mode()
def answers(decoder, tok, expected):
    rows = []
    for (subject, index, prompt, gold), first in zip(
        r.q.questions(), expected, strict=True
    ):
        x = r.q.encode(tok, prompt)
        ids, logits = decoder.generate(x.input_ids, 32, output_logits=True)
        if not (
            ids[0] == first["token_id"]
            and first["subject"] == subject
            and first["row"] == index
            and accuracy.checksum(logits[0].float()) == first["logits_sha256"]
            and accuracy.digest(x.input_ids[0].tolist()) == first["ids_sha256"]
        ):
            raise RuntimeError(f"Unexpected first step: {subject}, row {index}")
        text = tok.decode(ids, skip_special_tokens=True)
        option = grading.leading(text)
        rows.append(
            {
                "subject": subject,
                "row": index,
                "output": ids,
                "letter": option,
                "correct": option == gold,
                "eos": ids[-1] in accuracy.EOS,
            }
        )
        if not len(rows) % 50:
            print("completed", len(rows), flush=True)
    return rows


def evaluate(root, files, private, profile):
    r.setup()
    control = json.loads((files / (profile + ".json")).read_text())
    if "verified" not in control:
        raise ValueError("Run study.py and its independent checks first")
    api = kernels.get_local_kernel(r.HERE / "build")
    data = study.environment(api)
    data["build"][study.experiment.RMS.name] = study.experiment.check_build(
        study.experiment.RMS
    )
    study.equal(data["build"], control["build"], "kernels")
    data["profile"] = profile
    data["sources"].update(
        r.environment([Path(__file__), Path(grading.__file__)])["sources"]
    )
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    path = private / (profile + ".safetensors")
    if "cache" in control and path.is_file():
        model = api.interleave_(api.load_cache(root, path))
    else:
        model = study.load(api, root, profile, files, private, {}, False)
    rms = kernels.get_local_kernel(study.experiment.RMS / "build")
    with (
        torch.inference_mode(),
        api.decoder(model, study.experiment.kernel(), rms=rms, router=True) as decoder,
    ):
        data["answers"] = answers(decoder, tok, control["quality"]["kmmlu"])
    r.save(files / (profile + "-answers.json"), data)
    print(
        profile,
        "correct",
        sum(a["correct"] for a in data["answers"]),
        "unparsed",
        sum(a["letter"] == "other" for a in data["answers"]),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "profile", choices=["lossless-plus", *study.MIXED, *study.UNIFORM]
    )
    parser.add_argument("files", type=Path)
    parser.add_argument("private", type=Path)
    args = parser.parse_args()
    evaluate(args.root, args.files, args.private, args.profile)
