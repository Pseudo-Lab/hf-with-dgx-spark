# Qwen4 gated RMSNorm on NVIDIA GB10

[Source](../../kernels/gb10-rmsnorm-gated/torch-ext/gb10_rmsnorm_gated/single.py) · [Build config](../../kernels/gb10-rmsnorm-gated/build.toml) · [Kernel card and Transformers example](../../kernels/gb10-rmsnorm-gated/CARD.md) · [Tests](../../kernels/gb10-rmsnorm-gated/tests)

Our [KREW](https://huggingface.co/huggingface-KREW) project targets DGX Spark users who want faster inference while retaining the outputs of their existing PyTorch model. Our first candidate is `huggingface-KREW/gb10-rmsnorm-gated`. We tested local builds with `kernel-builder` 0.19.1. The candidate needs a fresh sandboxed build before publication.

## Why another gated norm?

Qwen4 rounds to BF16 after normalization and again after multiplying by the weight. Fusing the operations can change those intermediate results. [Our Triton kernel](../../kernels/gb10-rmsnorm-gated/torch-ext/gb10_rmsnorm_gated/single.py) keeps both rounding steps and the FP32 reduction order of the tested PyTorch build. It uses one warp per 128-channel row and a 256 KiB sigmoid table. After a per-device check, the supported path runs in one launch. Unsupported inputs fall back to eager PyTorch.

We tested **one DGX Spark**, CUDA 13.0, PyTorch 2.14.1+cu130, Triton 3.8.0 and Transformers 5.27.1 with [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8). The claim applies to the `RMSNormGatedGB10` inference path on this stack.

## End-to-end latency

We replaced gated RMSNorm in 30 linear-attention blocks, keeping the full 40-layer decoder. Both paths generated 32 greedy tokens with batch size one and thinking disabled. After one warm-up per path, we varied execution order over 12 paired runs per prompt. We timed synchronized `generate()` calls including prefill and decoding. Model loading, tokenization, compilation and the initial device check were outside the timing window.

| Input | Eager median | KREW median | Median paired reduction (IQR) | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Korean, 49 tokens | 2,631.94 ms | 2,596.23 ms | 1.55% (1.02–1.69%) | 12/12 |
| Code, 847 tokens | 3,342.68 ms | 3,289.22 ms | 1.51% (1.03–2.74%) | 11/12 |

[Raw timing pairs](../../reports/qwen4-gb10/gb10-01/single/timings.json) · [Build and environment](../../reports/qwen4-gb10/gb10-01/single/summary.json) · [Measurement code](../../kernels/gb10-rmsnorm-gated/verify_single.py)

### Two-path repeat on the proposed build

On December 31, we [repeated the comparison](comparison.json) on the same Spark with just eager PyTorch and KREW. The first experiment rotated four implementations. In the repeat, each path ran first six times per prompt. Both builds have identical [operator source](../../kernels/gb10-rmsnorm-gated/torch-ext/gb10_rmsnorm_gated/). Transformers used its PyTorch implementations of causal convolution and the gated delta rule for both paths.

| Input | Eager median | KREW median | Median paired reduction (IQR) | Faster pairs | Peak allocation, both paths |
| --- | ---: | ---: | ---: | ---: | ---: |
| Korean, 49 tokens | 2,557.84 ms | 2,516.84 ms | 1.66% (1.30–2.05%) | 11/12 | 66.248 GiB |
| Code, 847 tokens | 3,210.34 ms | 3,157.35 ms | 1.44% (1.24–1.79%) | 12/12 | 66.417 GiB |

All 48 timed generations matched the original 32 token IDs for their prompt. KREW took 5.25 ms longer in one short-prompt pair. Reductions are medians of paired percentages, computed as `100 × (1 − KREW time / eager time)`.

Peak memory is the median of per-request `torch.cuda.max_memory_allocated()` values. Both paths share a loaded model and the 256 KiB sigmoid table. The metric excludes driver allocations and the file-backed CPU n-gram weights. It cannot measure total unified memory use on GB10.

## Bitwise comparison

In a separate [128-step trace](../../reports/qwen4-gb10/gb10-01/hf-fla/trace.json), we evaluated the same gate inputs with eager PyTorch, KREW and the [tested FLA v3 revision](https://huggingface.co/kernels/kernels-community/fla/tree/8ece54e6ffeceb91ce2d1ceaaa007033c10562ae). KREW matched all 141,312,000 BF16 values checked. The FLA path differed on 48,455,367. The two fused paths had overlapping decoding rates in [a separate speed comparison](../../reports/qwen4-gb10/hf-fla.md#속도). These observations cover two prompts and do not establish a quality advantage or equivalence for unseen inputs.

We also [rehearsed loading by version and revision](mapping.json) from an offline Hub cache on the full model. For a fixed three-token input, each mode matched the original model on 32 generated IDs, 7,946,240 FP32 logits, 4,177,920 BF16 gate outputs and 132 cache tensors. Each mapped run used 960 kernel launches and zero eager reference calls after initialization.

In [separate task checks](../../reports/qwen4-gb10/gb10-01/single/quality.json), the first generated token and its complete vocabulary scores matched on all 250 multiple-choice questions. The full token sequence matched on all 32 array-generation tasks. This includes incorrect answers.

The [standalone test](standalone.py) exposes just the installed PyTorch and kernels distributions and their default dependencies to an isolated interpreter. With Transformers and NumPy absent, four synthetic inputs matched eager PyTorch on all 4,722,688 BF16 values. This checks the operator independently of the model.

<details>
<summary>Check the numbers without a GPU</summary>

From the repository root, with Python 3.11+ and the Git history available, run

```bash
python3 -IBS - <<'PY'
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles

root = Path("reports/qwen4-gb10/gb10-01")
audit = Path("docs/hf-krew")
repeat = json.loads((audit / "comparison.json").read_text())
assert repeat["script_sha256"] == hashlib.sha256((audit / "compare.py").read_bytes()).hexdigest()
first = json.loads((root / "single/timings.json").read_text())
for case in [*first.values(), *repeat["cases"].values()]:
    runs = case["runs"]
    assert len(runs) == 12
    assert all(r[k]["matches_prior_baseline"] for r in runs for k in ("baseline", "single"))
    base = [r["baseline"]["total_ms"] for r in runs]
    fast = [r["single"]["total_ms"] for r in runs]
    change = [100 * (1 - f / b) for b, f in zip(base, fast)]
    print(case["input_tokens"], median(base), median(fast),
          quantiles(change, method="inclusive"), sum(x > 0 for x in change), len(runs))
    if "peak_bytes" in runs[0]["baseline"]:
        for k in ("baseline", "single"):
            print(k, "median peak GiB", median(r[k]["peak_bytes"] for r in runs) / 2**30)
cases = json.loads((root / "hf-fla/trace.json").read_text())["cases"].values()
print(sum(30 * 4096 * (c["prompt"] + 127) for c in cases))
for key in ("krew", "fla"):
    print(key, sum(c["totals"][key] for c in cases))
PY
(cd kernels/gb10-qwen4-lowbit && python3 -BES fla_check.py --git)
python3 -BES docs/check_hf_layer.py --record docs/hf-krew/mapping.json --git
```

</details>

### Reproduce on DGX Spark

Follow [steps 1 and 2 and the download command in step 4](../../kernels/gb10-rmsnorm-gated/README.md) to prepare Python, the kernel build and the pinned checkpoint in the Hugging Face cache. The BF16 weights take about 114 GB on disk. Allow another 41 GB for a temporary file backing the CPU n-gram table. For a layer-only check, run [the standalone benchmark](../../kernels/gb10-rmsnorm-gated/benchmarks/benchmark.py) from the package directory.

For the two-path comparison, run the following from the repository root with the virtual environment activated. The [prompts](../../kernels/gb10-rmsnorm-gated/benchmark_model.py) are public. The [comparison](compare.py) checks generated IDs against the [original run](../../reports/qwen4-gb10/gb10-01/generation.json) after each request. Each path chooses its own tokens for 32 greedy steps.

```bash
out=$(mktemp -d)
python -IB docs/hf-krew/compare.py > "$out/comparison.json"
```
