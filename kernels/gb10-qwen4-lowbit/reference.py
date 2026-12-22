"""Collect an unmodified Transformers control from the local BF16 checkpoint."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import record as r


def baseline(root, output, private, *, repeats=3):
    r.setup()
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    start = r.clock()
    model = r.b.load_model(root)
    torch.cuda.empty_cache()
    data = r.environment(
        [
            Path(__file__),
            Path(r.__file__),
            Path(accuracy.__file__),
            Path(r.q.__file__),
            Path(r.b.__file__),
        ]
    )
    data.update(
        profile="reference",
        load_s=(r.clock() - start) / 1e9,
        model_bytes=sum(t.nbytes for t in model.state_dict().values()),
        parameters=sum(t.numel() for t in model.parameters()),
    )
    print("loaded", data["load_s"], data["model_bytes"], flush=True)
    with torch.inference_mode():
        data["traces"] = r.native_stamp(model, tok)
        r.save(output, data)
        data["timing"] = r.timings(
            tok, lambda x, n, f: r.b.generate(model, x, n, f), data["traces"], repeats
        )
        r.save(output, data)
        data["quality"] = accuracy.run_quality(tok, lambda x, n: r.native(model, x, n))
        r.save(output, data)
        torch.cuda.empty_cache()
        data["wiki"] = accuracy.wikitext(model, tok, private, baseline=True)
        print("wiki", accuracy.distribution(data["wiki"]["blocks"]), flush=True)
        r.save(output, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("private", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    baseline(args.root, args.output, args.private, repeats=args.repeats)
