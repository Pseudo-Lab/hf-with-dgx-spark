"""Collect every generated KMMLU logit from the stock Transformers decoder."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import evidence as ev
import grading
import record as r


def row(logits, ids, first, answer):
    # Shape, first step, every later ID, and a checksum over every raw FP32
    # logit. Keeping token IDs allows regrading without retaining the prompts.
    ev.check(
        logits.shape == (len(ids), ev.V)
        and 1 <= len(ids) <= 32
        and logits.dtype == torch.float32
        and torch.isfinite(logits).all().item()
        and logits.argmax(-1).tolist() == ids,
        "Unexpected greedy output",
    )
    ev.check(
        first["logits_sha256"] == accuracy.checksum(logits[0])
        and first["token_id"] == ids[0],
        "First step disagrees with the previously measured control",
    )
    ev.check(ids == answer["output"], "Different generated response")
    return {
        "subject": first["subject"],
        "row": first["row"],
        "ids_sha256": first["ids_sha256"],
        "tokens": len(ids),
        "output_sha256": accuracy.digest(ids),
        "logits_sha256": accuracy.checksum(logits),
    }


@torch.inference_mode()
def measure(tok, generate, reference, natural):
    traces = []
    items = zip(
        r.q.questions(),
        reference["quality"]["kmmlu"],
        natural["answers"],
        strict=True,
    )
    for (subject, index, prompt, gold), first, answer in items:
        ev.check(
            (subject, index)
            == (first["subject"], first["row"])
            == (answer["subject"], answer["row"]),
            "Inputs changed",
        )
        x = r.q.encode(tok, prompt)
        ev.check(
            accuracy.digest(x.input_ids[0].tolist()) == first["ids_sha256"],
            "Prompt changed",
        )
        ids, logits = generate(x)
        text = tok.decode(ids, skip_special_tokens=True)
        letter = grading.leading(text)
        ev.check(
            (answer["letter"], answer["correct"], answer["eos"])
            == (letter, letter == gold, ids[-1] in ev.EOS),
            "Grade changed",
        )
        traces.append(row(logits, ids, first, answer))
        if not len(traces) % 50:
            print("completed", len(traces), flush=True)
    return traces


def run(root, records, out):
    r.setup()
    data = r.environment(
        [
            Path(s)
            for s in (
                __file__,
                r.__file__,
                accuracy.__file__,
                grading.__file__,
                r.q.__file__,
                r.b.__file__,
            )
        ]
    )
    baseline = ev.read(records / "reference.json")
    natural = ev.read(records / "lossless-plus-answers.json")
    ev.continuations(natural, ev.read(records / "lossless-plus.json"), natural)
    data.update(
        profile="reference",
        prompts_sha256=ev.fingerprint(baseline["quality"]["kmmlu"]),
        continuations_sha256=ev.fingerprint(natural["answers"]),
    )
    for key in ("model", "revision", "torch_git", "transformers", "gpu", "driver"):
        ev.check(data[key] == baseline[key], f"Changed environment {key}")
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    model = r.b.load_model(root)
    data["traces"] = measure(tok, lambda x: r.native(model, x, 32), baseline, natural)
    data["verified"] = ev.fingerprint(data["traces"])
    r.save(out, data)
    print(
        "verified",
        len(data["traces"]),
        sum(t["tokens"] for t in data["traces"]) * ev.V,
        data["verified"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.root, args.records, args.out)
