"""Exercise graph reset, single-token prefill and the inclusive 2048-token limit."""

import argparse
import hashlib
import json
from pathlib import Path

import kernels
import torch
from transformers import BatchEncoding

import accuracy
import record as r
import study
from limits_check import CASES


def inputs(size, index):
    # Deliberately repeat the first request after the long, unrelated stream.
    rng = torch.Generator().manual_seed(714 + index % (len(CASES) - 1))
    ids = torch.randint(0, 248000, (1, size), generator=rng)
    return BatchEncoding(
        {"input_ids": ids.cuda(), "attention_mask": torch.ones_like(ids).cuda()}
    )


def stats(output, raw, scores, source, state):
    if not (
        raw.dtype == scores.dtype == torch.float32
        and raw.shape == scores.shape == (len(output), 248320)
    ):
        raise ValueError("Unexpected generation shape")
    if not torch.isfinite(raw).all() or scores.argmax(-1).tolist() != output:
        raise ValueError("Nonfinite logits or unexpected greedy outputs")
    if set(output) & set(accuracy.EOS):
        raise ValueError("EOS suppression failed")
    return {
        "prompt": source.size(1),
        "output": len(output),
        "prompt_sha256": accuracy.checksum(source),
        "output_sha256": accuracy.digest(output),
        "raw_sha256": [accuracy.checksum(part) for part in raw.split(128)],
        "scores_sha256": [accuracy.checksum(part) for part in scores.split(128)],
        "state": state,
    }


@torch.inference_mode()
def native(model, x, count):
    ids, logits, scores, cache = r.native(model, x, count, fixed=True, inspect=True)
    length = x["input_ids"].size(1) + count - 1
    state = r.cache_stamp(r.cached(cache), length) if count > 1 else None
    return stats(ids, logits, scores, x["input_ids"], state)


@torch.inference_mode()
def candidate(decoder, x, count):
    ids, saved = decoder.generate(x["input_ids"], count, fixed=True, output_logits=True)
    raw = torch.cat(saved).view(count, -1).float()
    scores = raw.clone()
    scores[:, list(accuracy.EOS)] = -torch.inf
    state = None
    if count > 1:
        length = x["input_ids"].size(1) + count - 1
        if (decoder.length, decoder.position.item()) != (length, length):
            raise RuntimeError("Wrong position")
        state = r.cache_stamp(r.from_runner(decoder, length), length)
    return stats(ids, raw, scores, x["input_ids"], state)


def reject(operation, exception):
    try:
        operation()
    except exception:
        return
    raise RuntimeError("Expected an unsupported call to be rejected")


def guards(decoder):
    x = inputs(2, 1)["input_ids"]
    invalid = [
        (x, 2048),
        (x.expand(2, 2), 1),
        (x.int(), 2),
        (x.cpu(), 2),
        (x[:, :0], 2),
        (x, 0),
        (x, True),
        (torch.full_like(x, 248320), 1),
        (-x, 1),
        (x.repeat(1, 4)[:, ::2], 1),
    ]
    for a, b in invalid:
        reject(lambda a=a, b=b: decoder.generate(a, b), ValueError)
    with torch.cuda.stream(torch.cuda.Stream()):
        reject(lambda: decoder.generate(x, 2), RuntimeError)
    handle = decoder.model.lm_head.register_forward_hook(lambda *a: None)
    try:
        reject(lambda: decoder.generate(x, 2), RuntimeError)
    finally:
        handle.remove()
    return len(invalid) + 2


def run(root, profile, folder, private):
    r.setup()
    api = kernels.get_local_kernel(r.HERE / "build")
    data = study.environment(api)
    data["sources"]["boundary.py"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    limits = Path(__file__).with_name("limits_check.py")
    data["sources"][limits.name] = hashlib.sha256(limits.read_bytes()).hexdigest()
    data["profile"] = profile
    data["cases"] = []
    path = folder / (profile + ".json")
    if profile == "reference":
        model = r.b.load_model(root)
        for i, (size, count) in enumerate(CASES):
            print(profile, size, count, flush=True)
            data["cases"].append(native(model, inputs(size, i), count))
            r.save(path, data)
    else:
        base = json.loads((folder / "reference.json").read_text())
        if not base["verified"] or base["revision"] != data["revision"]:
            raise RuntimeError("Finish the matching boundary baseline first")
        model = study.load(api, root, profile, folder, private, data, False)
        rms = study.experiment.RMS
        data["build"][rms.name] = study.experiment.check_build(rms)
        with (
            torch.inference_mode(),
            api.decoder(
                model,
                study.experiment.kernel(),
                rms=kernels.get_local_kernel(rms / "build"),
                router=True,
            ) as decoder,
        ):
            data["rejected"] = guards(decoder)
            for i, (size, count) in enumerate(CASES):
                print(profile, size, count, flush=True)
                row = candidate(decoder, inputs(size, i), count)
                data["cases"].append(row)
                r.save(path, data)
                study.equal(row, base["cases"][i], f"case {i}")
        reject(lambda: decoder.generate(inputs(1, 1)["input_ids"], 1), RuntimeError)
        data["rejected"] += 1
    study.equal(data["cases"][0], data["cases"][-1], "reset")
    data["verified"] = study.signature(data["cases"])
    r.save(path, data)
    print("verified", profile, data["verified"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("profile", choices=("reference", "lossless-plus"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("private", type=Path)
    args = parser.parse_args()
    # Loading under inference_mode would hide tensor version counters.
    with torch.inference_mode(False):
        run(args.root, args.profile, args.folder, args.private)
