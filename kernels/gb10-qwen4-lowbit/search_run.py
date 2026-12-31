"""Alternate two draft projectors against one unchanged target in the same process."""

import argparse
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import evidence as ev
import greedy_check
import record as r
import retrieval_check
import search_check as check
import study
import verify_weights


def run(args):
    if args.output.exists():
        raise ValueError("Choose a new matched-search output")
    r.setup()
    previous = check.controls(args.records, args.public_control, git=True)
    _, control, original = previous
    args.profile = greedy_check.PROFILE
    data = r.environment([retrieval_check.source(f) for f in sorted(check.SOURCES)])
    data.update(
        build={p.name: study.experiment.check_build(p) for p in check.BUILDS},
        profile=args.profile,
        control=original["verified"],
        runs=[],
    )
    api, rust, attention, rms = [
        kernels.get_local_kernel(p / "build") for p in check.BUILDS
    ]
    tok = AutoTokenizer.from_pretrained(
        args.root / "tokenizer-compat", local_files_only=True
    )
    model = accelerated.new_model(api, args, control, data)
    for i, projector in enumerate(check.ORDER):
        start = r.clock()
        draft = api.load_mtp(
            args.root, depth=5, adaptive=True, binary=rust if projector == "B" else None
        )
        row = {
            "run": i,
            "search": projector,
            "draft_bytes": draft.nbytes,
            "draft_s": (r.clock() - start) / 1e9,
        }
        t = r.clock()
        with (
            torch.inference_mode(),
            api.decoder(
                model,
                attention,
                rms=rms,
                router=True,
                accelerated=True,
                draft=draft,
                screen_head=True,
                capacity=2048,
            ) as runner,
        ):
            row["capture_s"] = (r.clock() - t) / 1e9
            row["index_bytes"] = runner.head.index.nbytes
            row["prefill_bytes"] = runner.prefill_bytes
            traces = r.runner_stamp(runner, tok)
            study.equal(traces, control["traces"], "native 128-token scores and caches")
            row["traces_sha256"] = ev.fingerprint(traces)
            # public() performs the same two 128-token warmups, checks each
            # prompt and each generated continuation against Transformers.
            row["before"] = r.hardware()
            row["public"] = accelerated.public(
                runner, 5, tok, args.prompts, original["public"]["samples"]
            )
            row["after"] = r.hardware()
        del runner, draft
        accelerated.release()
        data["runs"].append(row)
        print(
            "completed",
            i,
            projector,
            check.aggregate(row["public"]["samples"]),
            flush=True,
        )

    restored = verify_weights.verify(api, model, args.root, args.private, lossless=True)
    study.equal(restored, control["weights"], "Target storage after eight rounds")
    data["weights"] = ev.fingerprint(restored)
    data["verified"] = ev.fingerprint(data)
    check.validate(data, *previous, git=True)
    r.save(args.output, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "records", "private", "public_control", "prompts", "output"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
