"""Measure the stock checkpoint on the fixed public tasks, without any replacement."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import evidence as ev
import public_local
import public_suite
import quick_suite
import record as r
import study
import trace_check


class Original:
    """Adapt Transformers greedy generation to the same streaming clock."""

    accepted = ()

    def __init__(self, model):
        self.model = model

    def generate(self, source, limit, *, streamer):
        sequences = self.model.generate(
            input_ids=source,
            attention_mask=torch.ones_like(source),
            generation_config=r.q.greedy(self.model, limit),
            streamer=streamer,
        )
        return sequences[0, source.size(1) :].tolist(), None


@torch.inference_mode()
def run(root, records, public, quick, out):
    if out.exists():
        raise ValueError("Use a new output path")
    r.setup()
    base = ev.read(records / "reference.json")
    ev.validate(base, base)
    files = [Path(__file__)] + [
        Path(module.__file__)
        for module in (
            accelerated,
            accuracy,
            public_local,
            public_suite,
            quick_suite,
            r,
            r.b,
            r.q,
        )
    ]
    result = r.environment(files)
    trace_check.environment(result, base)
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    model = r.b.load_model(root)
    traces = r.native_stamp(model, tok)
    study.equal(traces, base["traces"], "stock output, scores and caches")
    result.update(profile="reference", traces_sha256=ev.fingerprint(traces))
    decoder = Original(model)
    result["public"] = accelerated.public(decoder, 0, tok, public, None)
    result["quick"] = quick_suite.run(decoder, tok, quick, 0, accelerated.coverage)
    quick_suite.compare(result["quick"], result["quick"])
    result["verified"] = ev.fingerprint(result)
    r.save(out, result)
    print("verified", result["verified"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "records", "public", "quick", "out"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    run(a.root, a.records, a.public, a.quick, a.out)
