# Qwen-Image VAE single-image benchmark

The 136-condition grid covers an earlier version of the [kernel package](../../kernels/gb10-qwen-image-vae). The [B200 recheck](#b200-eager-recheck) below covers the updated package on 12 conditions. Both the before and after builds were loaded with `get_local_kernel` and wrapped with `kernelize_vae` in eager and compiled modes. The recorded refactor uses baseline commit `981a168` and refactor commit `de9332ad407c582717efa5cde31f5e31e6c6f595`. The historical correctness checks used a separate run.

## Workloads

The benchmark uses the VAE from [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6/vae), Diffusers 0.39.0, PyTorch 2.13.0 with CUDA 13.0, cuDNN 92000 and Triton 3.7.1. GPUs are NVIDIA GB10 and B200. It compares the stock Hugging Face Diffusers VAE, the Qwen family of the vLLM-Omni channels_last fast path at [revision 608aa16](https://github.com/vllm-project/vllm-omni/tree/608aa16ffea57ecafd71a9081cc95a5643bcd4b2/vllm_omni/diffusion/distributed/autoencoders/wan_vae_fastpath), and the image-only implementation.

Encoder and decoder calls are measured independently on synthetic input. The encoder receives normalized RGB pixels and returns the complete posterior parameters. The decoder receives independently generated Gaussian latents and returns clamped RGB output. Each call handles one temporal frame per image.

Eager mode covers BF16 and FP16, batch sizes 1, 2, 4 and 8, and four resolutions in width × height order. These are 1024 × 1024, 1280 × 720, 1920 × 1080 and 360 × 640. The BF16 torch.compile comparison covers 1024 × 1024 batch 1 and 1920 × 1080 batch 2. It uses the default mode and static shapes. The Triton implementation recorded zero graph breaks and zero recompilations during measurement. The vLLM-Omni path had graph breaks, so its reported times include Python and eager execution.

## Historical measurements

Each of 136 conditions was measured with seeds 8513, 8629 and 8741 in separate processes. Each process ran multiple shapes. Diffusers, vLLM-Omni and the two refactor builds received the same two inputs. The before build is a control. Each process recorded five synchronized wall-clock calls per implementation and condition after warmup, alternating the two inputs and rotating execution order. Each time is for the full batch. Model loading and compilation are excluded.

The benchmark recorded 8,160 individual calls (136 conditions × 4 implementations × 3 seeds × 5 calls). The three implementations shown in the PR account for 6,120 calls. Peak extra memory is the maximum increase in PyTorch allocated memory from the amount live immediately before a call. It excludes model weights already resident and allocator reservations. The per-process allocation caps were 86 GiB on GB10 and 120 GiB on B200 in both modes.

All four implementations completed 128 eager conditions across BF16 and FP16 and eight compiled BF16 conditions. In 10 B200 eager conditions, the paired-seed 95% Student t interval for the after build’s time reduction against vLLM-Omni includes zero. Each interval uses three per-seed averages and has no multiple-comparison adjustment. These cases do not establish a speed difference.

The before and after builds matched bit for bit on both warm inputs in all 408 seed records, and timed calls matched their corresponding warm outputs. The recorded comparisons do not establish perceptual equivalence on real images.

## Historical package checks

Separate correctness checks used the real Qwen-Image checkpoint, loaded via `get_local_kernel` with Kernels 0.19.0 on GB10 and 0.19.1 on B200. These checks do not measure throughput. Each check compares the full posterior parameters or clamped pixels with the same-dtype Diffusers eager result. The normalized RMSE is the RMSE divided by the root mean square of the reference, floored at 1e-8. Each check also compared two package calls with identical inputs.

| Precision | Eager comparisons on GB10 + B200 | Max normalized RMSE | B200 fullgraph comparisons | Max normalized RMSE |
|---|---:|---:|---:|---:|
| BF16 | 4 + 6 | 0.004906 | 4 | 0.004421 |
| FP16 | 4 + 6 | 0.000676 | 0 | — |

The table rounds nonzero maxima up. All 24 checks had finite outputs with the expected shape and dtype, and repeated calls agreed exactly. The four fullgraph checks used `torch.compile(fullgraph=True, dynamic=False)` with BF16 at 1024 × 1024 batch 1 and 1920 × 1080 batch 2. The package outputs matched the earlier timing prototype exactly in all four checks. These checks were separate from the refactor timing run.

For each operation, a CPU generator was seeded with `8513 * 10**9 + batch * 10**7 + 4096 * height + width`. The inputs were uniform RGB pixels in `[-1, 1]` or standard normal latents, converted to the selected dtype before transfer to CUDA. TF32 was disabled. These measurements do not cover every size in the timing grid.

A separate eager check compared the packaged BF16 and FP16 paths with the timed prototype on each GPU at 424 × 248 batch 2, 1024 × 1024 batch 1 and 1920 × 1080 batch 2. All 24 encoder and decoder comparisons matched exactly.

## B200 eager recheck

On 2026-12-21 we reran all ten cases whose original interval against vLLM-Omni included zero and two controls selected before the rerun. The controls were BF16 1024×1024 batch 1, one per operation. We kept the historical results intact.

Both passes used the same checkpoint and software versions as the grid, B200 GPU 3, and three implementations. Each seed (8513, 8629, 8741, 8863, 8969) ran in a fresh process per dtype. Each implementation warmed up on two inputs, then alternated those inputs over ten timed calls. Execution order rotated after each round. The timer covered the whole batch from a synchronized start until CUDA completion. Each pass recorded 1,800 calls.

The first pass loaded the updated sources in an existing build layout. The second used a fresh `build.sh` package with verified file digests. Both used `get_local_kernel` and `kernelize_vae`. All six runtime source files matched. Only packaging metadata and the generated operator ID differed. The same seeds were reused, so the two passes are reported separately.

For each seed, time reduction is `100 × (1 − mean candidate time / mean baseline time)`. The table shows means in ms for the fresh build pass. Reductions are percentages. The two fresh-build comparisons show the mean ± sample SD in percentage points and the paired 95% Student t interval over five seed estimates (4 degrees of freedom). Historical and first-pass columns show means against vLLM-Omni. The intervals are per condition, without a multiple-comparison correction.

| Operation | W×H | B | HF ms | vLLM-Omni ms | Build ms | Build vs HF | Historical vs Omni | First vs Omni | Build vs Omni |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| encode BF16 | 1024×1024 | 8 | 231.750 | 105.446 | 100.507 | 56.63 ± 0.39 [56.15, 57.12] | 4.83 | 4.66 | 4.68 ± 0.78 [3.72, 5.65] |
| encode BF16 | 1280×720 | 1 | 27.652 | 14.020 | 12.893 | 53.38 ± 0.16 [53.18, 53.57] | 7.09 | 8.37 | 8.04 ± 0.33 [7.63, 8.46] |
| encode BF16 | 1280×720 | 2 | 53.183 | 25.226 | 23.840 | 55.17 ± 0.18 [54.95, 55.40] | 4.47 | 5.57 | 5.49 ± 0.97 [4.28, 6.70] |
| encode FP16 | 360×640 | 4 | 26.389 | 8.597 | 7.618 | 71.14 ± 0.84 [70.09, 72.18] | 15.78 | 13.33 | 11.39 ± 2.22 [8.63, 14.16] |
| encode FP16 | 1280×720 | 1 | 27.533 | 10.659 | 9.290 | 66.26 ± 0.41 [65.75, 66.77] | 9.48 | 12.18 | 12.83 ± 1.64 [10.80, 14.87] |
| encode FP16 | 1280×720 | 2 | 53.113 | 18.656 | 16.895 | 68.19 ± 0.16 [68.00, 68.38] | 11.81 | 9.58 | 9.43 ± 1.02 [8.16, 10.70] |
| encode FP16 | 1280×720 | 4 | 103.222 | 34.994 | 31.655 | 69.33 ± 0.24 [69.03, 69.63] | 6.06 | 9.51 | 9.54 ± 0.40 [9.05, 10.04] |
| encode FP16 | 1920×1080 | 4 | 249.644 | 97.811 | 90.083 | 63.92 ± 0.24 [63.62, 64.21] | 10.37 | 7.84 | 7.89 ± 1.11 [6.51, 9.27] |
| decode FP16 | 360×640 | 4 | 40.851 | 10.451 | 8.137 | 80.08 ± 0.15 [79.89, 80.27] | 17.49 | 21.00 | 22.11 ± 1.36 [20.43, 23.80] |
| decode FP16 | 1920×1080 | 2 | 187.363 | 52.991 | 45.839 | 75.53 ± 0.14 [75.36, 75.71] | 10.12 | 13.45 | 13.50 ± 0.28 [13.16, 13.84] |
| encode BF16 (control) | 1024×1024 | 1 | 30.961 | 15.950 | 14.457 | 53.31 ± 0.15 [53.12, 53.50] | 9.61 | 9.50 | 9.36 ± 0.46 [8.79, 9.94] |
| decode BF16 (control) | 1024×1024 | 1 | 47.038 | 13.892 | 11.496 | 75.56 ± 0.07 [75.48, 75.64] | 17.34 | 16.48 | 17.24 ± 0.83 [16.20, 18.27] |

All 12 intervals against vLLM-Omni were above zero in both passes. On the ten selected conditions the fresh build's mean reduction ranged from 4.68% to 22.11%. These cases were selected for uncertainty and do not estimate performance across the full grid.

There were 341 telemetry samples in the fresh build pass. Only the ten benchmark PIDs appeared on the selected GPU, at most one at a time. In 242 samples with a compute process and nonzero GPU utilization, the median SM clock was 1,965 MHz (1,657–1,965), memory clock 3,996 MHz, utilization 99%, power 790 W and temperature 53 °C. Sampling may miss short events. The historical grid lacks equivalent telemetry, so the cause of its variability remains unknown.

### Correctness checks on the updated package

We compared full posterior parameters on identical images and RGB outputs on common Gaussian latents. The largest normalized RMSE against same-dtype Diffusers over the warm inputs of the 12 conditions was 0.001982 for BF16 encode, 0.004398 for BF16 decode, 0.000299 for FP16 encode and 0.000605 for FP16 decode (rounded up). Every timed output matched its corresponding warm output.

The [regression tests](../../kernels/gb10-qwen-image-vae/tests) also exercise a smaller randomly initialized model. A fixed 2% cutoff between two BF16 decoders rejected a case where their errors relative to FP32 were 1.73% (package) and 1.87% (Diffusers). The test uses the same rounded weights and inputs upcast to FP32. If the original dtype's RMSE against FP32 is `e` (floored at 1e-7), the package must remain within `2e` of the same-dtype output and `1.5e` of FP32. These are empirical regression limits. We checked both limits on ten initializations of the small model and three seeds with the released weights at 424×248, batch 2, for both operations and both dtypes. Zeroed and uniformly shifted outputs failed the tests.
