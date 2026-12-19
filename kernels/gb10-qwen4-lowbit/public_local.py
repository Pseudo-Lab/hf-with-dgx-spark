"""Use the same GPUwerk questions in process, with the default thinking template."""

import argparse
import hashlib
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accuracy
import evidence
import public_suite as suite
import record as r
import study


def measure(decoder, tok, text, limit):
    source = (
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
    timer = r.b.TokenTimer()
    start = r.clock()
    ids, _ = decoder.generate(source, limit, streamer=timer)
    end = r.clock()
    if len(ids) < 2 or len(timer.times) != len(ids) + 1:
        raise ValueError("Missing streamed tokens")
    n = len(ids)
    return {
        "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "ids_sha256": suite.ids_sha(source[0].tolist()),
        "prompt_tokens": source.size(1),
        "output_tokens": n,
        "output_sha256": suite.ids_sha(ids),
        "stop": "stop" if ids[-1] in accuracy.EOS else "length",
        "ttft_ms": (timer.times[1] - start) / 1e6,
        "decode_tok_s": (n - 1) * 1e9 / (timer.times[-1] - timer.times[1]),
        "total_ms": (end - start) / 1e6,
    }


def run(a):
    r.setup()
    api = kernels.get_local_kernel(r.HERE / "build")
    data = study.environment(api)
    for path in (Path(__file__), Path(suite.__file__)):
        data["sources"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    data["profile"] = a.profile
    rms = study.experiment.RMS
    data["build"][rms.name] = study.experiment.check_build(rms)
    cases = list(suite.standard_inputs(a.source, a.runs))
    control = evidence.read(a.records / (a.profile + ".json"))
    if not control.get("verified") or control["profile"] != a.profile:
        raise ValueError("Verify this model first")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    if a.cache:
        model = api.interleave_(
            api.load_cache(a.root, a.private / (a.profile + ".safetensors"))
        )
    else:
        model = study.load(api, a.root, a.profile, a.records, a.private, {}, False)
    with (
        torch.inference_mode(),
        api.decoder(
            model,
            study.experiment.kernel(),
            rms=kernels.get_local_kernel(rms / "build"),
            router=True,
        ) as decoder,
    ):
        study.equal(r.runner_stamp(decoder, tok), control["traces"], "control")
        for i in (1, 2):
            measure(decoder, tok, f"[request krew-w{i}]\nCount from one to fifty.", 128)
        results = []
        for tag, kind, text in cases:
            row = measure(decoder, tok, text, 512)
            row.update(tag=tag, kind=kind)
            results.append(row)
            print(
                tag,
                kind,
                row["output_tokens"],
                round(row["decode_tok_s"], 3),
                flush=True,
            )
    data["public"] = {
        "source": suite.SOURCE,
        "sha256": suite.BENCH_SHA,
        "samples": results,
    }
    r.save(a.out, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "profile", choices=["lossless-plus", *study.MIXED, *study.UNIFORM]
    )
    parser.add_argument("records", type=Path)
    parser.add_argument("private", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--runs", type=int, default=2)
    run(parser.parse_args())
