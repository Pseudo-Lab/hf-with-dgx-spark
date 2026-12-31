"""Compare Qwen4 generation and PyTorch CUDA allocations with one layer change.

Run with python -IB and an already cached checkpoint. Both paths share one
model and the prepared sigmoid table. The CUDA peak excludes file-backed
CPU weights, driver allocations and the rest of GB10's unified memory.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_hf_snapshot as snap
from check_hf_snapshot import require

MODES = ("baseline", "single")


def compare(packages):
    root = packages.resolve() / "gb10-rmsnorm-gated"
    repo, commit, _ = snap.package(root)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True)
    require(commit == head.strip(), "Build and checkout differ")
    record = root.parents[1] / "reports/qwen4-gb10/gb10-01/generation.json"
    subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", ".", str(record)],
        cwd=root,
        check=True,
    )
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(root))
    import benchmark_model as b
    import torch
    import verify_single as single

    # Only check outputs against these IDs. Never pass them to generate().
    expected = b.replay_sequences(record, 32)
    model, tokenizer, old, gates = b.load_runtime()
    select = single.prepare(model, old)
    results = {
        "model": b.MODEL,
        "revision": b.REVISION,
        "repo": repo,
        "commit": commit,
        "builder": snap.BUILDER,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "arch": platform.machine(),
        "gpu": torch.cuda.get_device_name(),
        "driver": subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": b.transformers.__version__,
        "triton": b.triton.__version__,
        "kernels": b.kernels.__version__,
        "layers": len(model.model.language_model.layers),
        "gates": gates,
        "batch": 1,
        "dtype": "bfloat16",
        "cpu_threads": torch.get_num_threads(),
        "new_tokens": 32,
        "cases": {},
    }
    for name, prompt in b.PROMPTS.items():
        inputs = single.q.encode(tokenizer, prompt)
        case = {"input_tokens": inputs["input_ids"].size(1), "warmup": {}, "runs": []}
        # Count actual dispatches outside the timing window.
        for mode in MODES:
            select(mode)
            audit = single.SingleAudit()
            with audit.watch():
                ids, _ = b.generate(model, inputs, 32)
            require(ids == expected[name], f"Different {mode} warm-up output")
            require(
                audit.calls == (0 if mode == "baseline" else gates * 32),
                "Dispatch changed",
            )
            case["warmup"][mode] = audit.results()
        for index in range(12):
            order = MODES if index % 2 == 0 else MODES[::-1]
            row = {"order": order}
            for mode in order:
                select(mode)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                ids, timings = b.generate(model, inputs, 32)
                peak = torch.cuda.max_memory_allocated()
                matches = ids == expected[name]
                require(matches, f"Different {name} output in {mode} pair {index + 1}")
                row[mode] = {
                    **timings,
                    "before_bytes": before,
                    "peak_bytes": peak,
                    "matches_prior_baseline": matches,
                }
            case["runs"].append(row)
            print(name, index + 1, file=sys.stderr)
        results["cases"][name] = case
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, default=snap.PACKAGES)
    args = parser.parse_args()
    print(json.dumps(compare(args.packages), indent=2, allow_nan=False))
