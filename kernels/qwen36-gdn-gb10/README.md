# Qwen3.6-27B GDN prefill on GB10

[Measured results and CPU verification](../../reports/qwen36-gdn-gb10/README.md)

Use a dedicated NVIDIA GB10 with sufficient free unified memory for BF16 inference and disk space for about 56 GB of weights plus dependencies. The experiment used Ubuntu arm64, Python 3.12.3, PyTorch 2.12.1+cu130, Transformers 5.27.1, kernels 0.19.1, Triton 3.7.1 and Accelerate 1.16.0. Use a compatible NVIDIA driver, GCC and Python development headers. The original machine used Ubuntu runtime package 3.12.3-1ubuntu0.17 with 3.12.3-1ubuntu0.19 headers in a private include directory. Missing Python.h stops Triton driver initialization.

Use a fresh output directory for each experiment. From the repository root, with Python 3.12 and matching development headers available, run the commands in one Bash shell. The scripts fetch model weights and executable Hub kernels. Review those dependencies before use.

```bash
set -euo pipefail
src="$PWD/kernels/qwen36-gdn-gb10"
out=$(mktemp -d "$PWD/qwen36-run.XXXXXXXX")
cd "$out"
python3.12 -m venv env
source env/bin/activate
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_DISABLE_TELEMETRY=1
python -m pip install --only-binary :all: 'torch==2.12.1+cu130' --index-url https://download.pytorch.org/whl/cu130
python -m pip install --only-binary :all: 'torch==2.12.1' 'transformers==5.27.1' 'kernels==0.19.1' 'triton==3.7.1' 'accelerate==1.16.0'
python -c 'import torch; from triton.runtime import driver; print(driver.active.get_current_target()); assert torch.cuda.get_device_capability(0)==(12,1)'
for order in 1 2 3 4; do python -u "$src/measure.py" "$order"; done
python "$src/summarize.py" > summary.json
```

The model revision is 1cda14dd71a3f47115850eb790f416f165da1cb5. No adapter was merged. CPU-generated random token IDs use seed 1 + input length. Each timed forward is bracketed by GPU synchronization. Warm-ups, tracing and cache checks are excluded from the timer.

The harness keeps Hub kernels enabled and removes the SM121 Atlas mapping only in runs 1 and 4. Confirm the traced functions and revisions match the historical record before comparing. Hub resolution may change over time.

| Path | Traced function | Observed revision |
|---|---|---|
| Atlas-Inference/gdn | _gdn_run | 7f064fcd95d78738918f1f52894699e6566249c3 |
| kernels-community/fla | chunk_gated_delta_rule | 14c59d36abbf3a0762d10ea79f0d796bbfc436e2 |

Keep the generated .pt files local. The JSONL file contains timings, input digests and per-process cache checks. The summary contains paired statistics and last-position output checks.
