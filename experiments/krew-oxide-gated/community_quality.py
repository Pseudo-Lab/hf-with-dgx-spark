"""Compare answer correctness when the only changed layer is the RMSNorm gate.

Use a temporary offline Hub cache for the reviewed Rust build. Only the
pinned local *datasets* may resolve via the separate dataset cache. Never
feed reference tokens, labels or prompts into weight conversion or drafting.
"""

import argparse
import json
import sys
import tempfile
from collections import Counter
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import community_probe as probe

require = probe.require
stamp = probe.layer.stamp
PACKAGES = ("gb10-qwen4-lowbit", "gb10-binary-draft", "gb10-qwen4-attention")
FILES = (
    "record.py",
    "holdout.py",
    "grading.py",
    "final_eval.py",
    "accuracy.py",
    "wiki_trace.py",
    "../gb10-rmsnorm-gated/quality.py",
    "../gb10-rmsnorm-gated/benchmark_model.py",
)
PANEL = probe.DEFAULT.parent / "holdout/reference.json"
TRACES = probe.DEFAULT / "trace.json"


def overlap(x, y):
    n = 0
    for a, b in zip(x, y, strict=False):
        if a != b:
            break
        n += 1
    return n


def load_questions(r, holdout, cache):
    import huggingface_hub as hub

    original = hub.hf_hub_download

    def local(*args, **kwargs):
        require(
            kwargs.get("repo_type") == "dataset"
            and kwargs.get("local_files_only") is True,
            "Expected the frozen evaluation datasets",
        )
        return original(*args, **kwargs, cache_dir=cache)

    with (
        patch.object(hub, "hf_hub_download", local),
        patch.object(r.q, "hf_hub_download", local),
    ):
        cases = list(holdout.questions(r.q))
    require(len(cases) == 450, "Incomplete paired sample")
    return cases


def gate(torch, mod, method, counts, x, g, w, eps, activation):
    require(
        eps == 1e-6
        and activation == "sigmoid"
        and x.dtype == g.dtype == w.dtype == torch.bfloat16,
        "Unexpected Qwen4 gate",
    )
    capture = torch.cuda.is_current_stream_capturing()
    counts["capture" if capture else "host"] += 1
    if method == "ordinary":
        import tvm_ffi

        # Capture uses a non-default PyTorch stream. Bind the generic FFI
        # operation to it just as the ordered Python entry point does.
        with tvm_ffi.use_torch_stream():
            y = mod.rms_norm(x, w, eps, casting_mode="llama", in_place=False)
        return (y * g.float().sigmoid()).bfloat16()
    require(method == "ordered", "Unknown gate")
    return mod.rms_norm_gated_gb10(x, g, w, eps, activation)


def collect(a, meta, mod, low, cases, baseline):
    import accuracy
    import final_eval
    import kernels
    import record as r
    import study
    import torch
    from transformers import AutoTokenizer

    r.setup()
    tok = AutoTokenizer.from_pretrained(
        a.model / "tokenizer-compat", local_files_only=True
    )
    model = low.load_lossless(a.model, dense="extended")
    low.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    binary, att = [
        kernels.get_local_kernel(a.packages / name / "build") for name in PACKAGES[1:]
    ]
    draft = low.load_mtp(
        a.model, depth=7, adaptive=True, binary=binary, projection_bits=(8, 4)
    )
    mod.prepare_gated_gb10()
    setup = Counter()
    adapter = SimpleNamespace(
        rms_norm_gated_gb10=partial(gate, torch, mod, a.method, setup)
    )

    def reject():
        raise RuntimeError("Rebuilt the table in the measured path")

    controls = json.loads(a.traces.read_text())
    require(
        controls["files"] == meta["files"],
        "Use the same reviewed RMSNorm build for both probes",
    )
    run = {}
    run["packages"] = {
        p: study.experiment.check_build(a.packages / p) for p in PACKAGES
    }
    run["sources"] = {
        name: probe.digest(a.packages / PACKAGES[0] / name) for name in FILES
    }
    run.update(
        method=a.method,
        checkpoint=r.b.REVISION,
        model=r.b.MODEL,
        kernels=kernels.__version__,
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(),
        trace=controls["verified"],
        control=baseline["verified"],
        protocol=baseline["protocol"],
    )
    with (
        torch.inference_mode(),
        patch.object(mod.gated_gb10, "prepare", reject),
        low.decoder(
            model,
            att,
            rms=adapter,
            router=True,
            accelerated=True,
            draft=draft,
            screen_head=True,
            screen_bits=4,
            retain_prefill=True,
            rust_gate_kv=True,
            capacity=2048,
        ) as runner,
    ):
        require(setup["capture"] >= 30, "No gate in CUDA graphs")
        traces = r.runner_stamp(runner, tok)
        expected = {
            k: case[a.method]["trace"] for k, case in controls["model"]["cases"].items()
        }
        study.equal(
            traces,
            expected,
            "The optimized decoder and original full-model probes disagree",
        )
        run.update(fixed=stamp(traces), setup=dict(setup))
        print("verified direct traces", a.method, run["setup"], flush=True)
        setup.clear()
        buffer = torch.empty(64 * 2**20, dtype=torch.uint8, device="cpu")
        rows = []
        tokens = []
        for i, case in enumerate(cases):
            before = runner.head.projected
            item, _, ids = final_eval.answer(None, runner, tok, case, buffer)
            require(runner.head.projected == before, "Unexpected output screening")
            if a.method == "ordered":
                study.equal(
                    item,
                    baseline["results"][i],
                    "Different original decision or logits",
                )
            rows.append(item)
            tokens.append(ids)
            if (i + 1) % 25 == 0:
                print(a.method, i + 1, sum(int(x["correct"]) for x in rows), flush=True)
        run.update(results=rows, calls=dict(setup))
    # Do not open the private baseline token file until all generations finish.
    original = json.loads((a.private / "holdout/reference.json").read_text())
    run["common_prefix"] = []
    for target, ours, base, obs in zip(
        original, tokens, baseline["results"], rows, strict=True
    ):
        require(
            accuracy.digest(target) == base["output_sha256"]
            and accuracy.digest(ours) == obs["output_sha256"],
            "Different private tokens",
        )
        run["common_prefix"].append(overlap(target, ours))
    return run, tokens


def main(a):
    a.packages = a.packages.resolve()
    script = a.packages / PACKAGES[0]
    sys.path.insert(0, str(script))
    with tempfile.TemporaryDirectory() as tmp:
        target, meta = probe.stage(a.folder, tmp)
        import holdout
        import kernels
        import record as r
        import rust_check

        cases = load_questions(r, holdout, a.datasets)
        baseline = json.loads(PANEL.read_text())
        *_, original, _ = rust_check.controls(r.REPORT, PANEL.parent, git=True)
        require(original == baseline, "Different frozen evaluation")
        print("frozen panel", len(cases), baseline["verified"], flush=True)
        if a.inputs_only:
            return
        require(a.method and a.out and a.model and a.private, "Missing study arguments")
        private = a.private / "holdout" / ("community-rs-" + a.method + ".json")
        require(not a.out.exists() and not private.exists(), "Choose fresh paths")
        mod = kernels.get_kernel(probe.REPO, version=1, trust_remote_code=[probe.REPO])
        require(
            Path(mod.__file__).resolve() == target / "__init__.py" and meta["gated"],
            "Unexpected module",
        )
        low = kernels.get_local_kernel(script / "build")
        run, tokens = collect(a, meta, mod, low, cases, baseline)
        private.parent.mkdir(exist_ok=True)
        with private.open("x") as f:
            json.dump(tokens, f, allow_nan=False)
        meta.update(runner=probe.digest(Path(__file__)), quality=run)
        meta["verified"] = stamp(meta)
        with a.out.open("x") as f:
            json.dump(meta, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
        print(a.method, run["calls"], "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--packages", type=Path, required=True)
    p.add_argument("--traces", type=Path, default=TRACES)
    p.add_argument("--datasets", type=Path, required=True)
    p.add_argument("--inputs-only", action="store_true")
    p.add_argument("--method", choices=("ordered", "ordinary"))
    p.add_argument("--model", type=Path)
    p.add_argument("--private", type=Path)
    p.add_argument("--out", type=Path)
    main(p.parse_args())
