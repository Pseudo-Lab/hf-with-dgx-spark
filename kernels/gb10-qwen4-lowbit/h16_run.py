"""A same-cache crossover for Qwen4, H16 CUDA Rust and adaptive MTP."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import answer_trace
import evidence as ev
import h16_check as check
import record as r
import retrieval_check
import study
import wiki_trace


def matrices(model):
    return [
        w
        for layer in model.model.language_model.layers
        for w in (layer.mlp.experts.up, layer.mlp.experts.down)
    ]


def matrix_digests(matrices, restore):
    """Use the same ordered host staging as the full-logit audit.

    Keep one decoded BF16 matrix at a time. This helper is called only
    outside the generation timers and never changes the decoding model.
    """
    scratch = torch.empty(8 * 2**20, dtype=torch.uint8, device="cpu")
    return [wiki_trace.digest(restore(w), scratch) for w in matrices]


def decoded(api, model, *, independent):
    restore = (lambda w: w.reference()) if independent else api.kernels.unpack
    return matrix_digests(matrices(model), restore)


def inspect(model, *, ring=False, control=None):
    widths = check.widths(control)
    experts = matrices(model)
    mask = getattr(model, "_gb10_h16_mask", (0 if ring else 3,) * 40)
    ev.check(
        all(
            w.bits == widths[i]
            and w.group == 128
            and (
                getattr(w, "trellis", False)
                and w.cyclic
                and w.shape == shape
                and not hasattr(w, "scheme")
                if not mask[i // 2] & (2 if i % 2 == 0 else 1)
                else w.scheme == "h16" and w._check() == shape
            )
            for i, (w, shape) in enumerate(zip(experts, check.SHAPES, strict=True))
        ),
        "Expected 80 cyclic matrices in plan order",
    )
    return {
        "model": sum(t.nbytes for t in model.state_dict().values()),
        "experts": sum(w.nbytes for w in experts),
        "fragments": sum(getattr(w, "fragment_words", False) for w in experts),
    }


def clock(fn):
    start = r.clock()
    value = fn()
    return value, (r.clock() - start) / 1e9


def observe(data, runner, tok, control, natural, draft, first):
    traces = r.runner_stamp(runner, tok)
    study.equal(traces, control["traces"], "All H16 logits, scores, IDs and cache")
    data["traces_sha256"] = ev.fingerprint(traces)

    def timed(x, n, forced):
        ids, meta = r.stream_runner(runner, x, n, forced)
        # Reading the state implies synchronization. Do it after
        # the measured wall and streaming intervals have both ended.
        length = x.input_ids.size(1) + n - 1
        if runner.length != length or runner.position.item() != length:
            raise RuntimeError("Incorrect committed generation length")
        cache = r.cache_stamp(r.from_runner(runner, length), length)
        meta.update(state=cache, output=ev.fingerprint(ids))
        if draft is not None:
            meta.update(accelerated.coverage(runner, 7, n))
        return ids, meta

    data["timing"] = r.timings(tok, timed, traces)
    if first:
        quality = r.runner_quality(runner, tok)
        study.equal(quality, control["quality"], "KMMLU first logits and JSON")
        data["quality_sha256"] = ev.fingerprint(quality)
        data["answers"] = answer_trace.measure(
            tok, lambda x: accelerated.generate(runner, x), control, natural
        )


@torch.inference_mode()
def trial(i, key, api, rust, att, rms, root, path, tok, control, natural):
    data = {"index": i, "method": key}
    model, data["load_s"] = clock(lambda: api.load_cache(root, path))
    if control["profile"] == check.JOINT:
        study.equal(
            list(model._gb10_h16_mask), control["options"]["h16_mask"], "H16 mask"
        )
    study.equal(inspect(model), check.layout(control, False), "Input storage")
    first = i == check.ORDER.index(key)
    if key == "B" and first:
        data["before"] = decoded(api, model, independent=True)

    def prepare():
        if key in "CD":
            api.prepare_(model, rust_h16=True)
        else:
            api.interleave_(model)
            if key == "B":
                api.interleave_h16_(model)

    _, data["prepare_s"] = clock(prepare)
    data["storage"] = inspect(model)
    study.equal(
        data["storage"], check.layout(control, key != "A"), "Storage after conversion"
    )
    if key == "B" and first:
        data["after"] = decoded(api, model, independent=False)
        study.equal(data["before"], data["after"], "Permuted BF16 experts")
        print("verified 80 matrices", flush=True)
    accelerated.release()
    draft = None
    if key == "D":
        draft, data["draft_s"] = clock(
            lambda: api.load_mtp(
                root, depth=7, adaptive=True, binary=rust, projection_bits=(8, 4)
            )
        )
    data["draft_bytes"] = draft.nbytes if draft is not None else 0
    start = r.clock()
    with ExitStack() as stack:
        with api.front.observe(
            graph_only=control["profile"] == check.JOINT
        ) as captures:
            runner = stack.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    accelerated=key in "CD",
                    draft=draft,
                )
            )
        data["capture_s"] = (r.clock() - start) / 1e9
        data["calls"] = [
            v for v in captures if v in ("ph_up", "ph_down", "tc_up", "tc_down")
        ]
        check.conversion(data, first, control)
        observe(data, runner, tok, control, natural, draft, first)
    return data


def run(a):
    output = a.folder / "crossover.json"
    part = a.folder / "partial.json"
    ev.check(not output.exists() and not part.exists(), "Choose a new output directory")
    r.setup()
    control, natural = check.controls(a.control, a.records, True, joint=a.joint)
    path = a.private / (control["profile"] + ".safetensors")
    study.equal(study.file_hash(path), control["cache"]["sha256"], "H16 cache hash")
    data = r.environment(
        [retrieval_check.source(name) for name in sorted(check.sources(control))]
    )
    data.update(
        build={p.name: study.experiment.check_build(p) for p in check.BUILDS},
        cache=control["cache"]["sha256"],
        control=control["verified"],
        runs=[],
    )
    api, rust, att, rms = [kernels.get_local_kernel(p / "build") for p in check.BUILDS]
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    for i, key in enumerate(check.ORDER):
        print("trial", i, key, flush=True)
        data["runs"].append(
            trial(i, key, api, rust, att, rms, a.root, path, tok, control, natural)
        )
        r.save(part, data)
        check.partial(data["runs"], control, natural)
        accelerated.release()
    data["verified"] = ev.fingerprint(data)
    check.evaluate(data, control, natural, git=True)
    r.save(part, data)
    part.rename(output)
    print("verified", data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "control", "records", "private", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("--joint", action="store_true")
    run(p.parse_args())
