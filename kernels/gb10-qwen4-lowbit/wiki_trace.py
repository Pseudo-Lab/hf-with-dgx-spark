"""Hash every BF16 logit, including the last position of each WikiText block."""

import argparse
import hashlib
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import evidence as ev
import record as r
import study


def digest(scores, buffer):
    """Hash the unchanged bytes in order, reusing a fixed host allocation."""
    h = hashlib.sha256()
    for block in accuracy.bits(scores).split(buffer.numel()):
        slab = buffer[: block.numel()]
        slab.copy_(block)
        h.update(slab.numpy())
    return h.hexdigest()


@torch.inference_mode()
def measure(model, tok, reference, private, expected=None):
    traces = []
    buffer = torch.empty(64 * 2**20, dtype=torch.uint8, device="cpu")

    def capture(*args, **kwargs):
        index = len(traces)
        inputs = kwargs["input_ids"]
        result = model(*args, **kwargs)
        scores = result.logits
        if (
            inputs.ndim != 2
            or inputs.size(0) != 1
            or scores.dtype != torch.bfloat16
            or scores.shape != (*inputs.shape, ev.V)
        ):
            raise ValueError("Unexpected full-model output shape")
        # Hash in original token-major order. No lossy cast and no decoding
        # of the target token. A separate slice of logits goes to the scorer.
        row = {
            "block": index,
            "tokens": inputs.numel(),
            "input_sha256": accuracy.checksum(inputs),
            "bf16_sha256": digest(scores, buffer),
        }
        if expected is not None:
            study.equal(row, expected[index], f"full logits at block {index}")
        traces.append(row)
        return result

    measured = accuracy.wikitext(capture, tok, private / "wiki")
    study.equal(measured, reference["wiki"], "previous WikiText measurements")
    if expected is not None:
        study.equal(traces, expected, "corpus fingerprints")
    if len(traces) != 146 or sum(t["tokens"] for t in traces) != 297193:
        raise ValueError("Incomplete WikiText evaluation")
    return traces


def run(root, records, private, out):
    r.setup()
    baseline = ev.read(records / "reference.json")
    ev.validate(baseline, baseline)
    data = r.environment(
        [Path(s) for s in (__file__, r.__file__, accuracy.__file__, r.b.__file__)]
    )
    for key in (
        "model",
        "revision",
        "gpu",
        "driver",
        "torch_git",
        "transformers",
        "triton",
    ):
        study.equal(data[key], baseline[key], key)
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    model = r.b.load_model(root)
    data.update(
        profile="reference",
        corpus_sha256=ev.fingerprint(baseline["wiki"]),
        dtype="torch.bfloat16",
    )
    data["blocks"] = measure(model, tok, baseline, private)
    data["verified"] = ev.fingerprint(data["blocks"])
    r.save(out, data)
    print(
        "verified",
        len(data["blocks"]),
        ev.V * sum(x["tokens"] for x in data["blocks"]),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("private", type=Path)
    parser.add_argument("out", type=Path)
    opt = parser.parse_args()
    run(opt.root, opt.records, opt.private, opt.out)
