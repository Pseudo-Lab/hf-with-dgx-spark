# Qwen-Image VAE single-image benchmark

The eager measurements cover the single-frame prototype. The compiled measurements use the [kernel package](../../kernels/gb10-qwen-image-vae) with `kernelize_vae` and Triton helpers for padding, residual addition and upsampling. The timing harness imported the built Python modules directly. The separate package checks below used `get_local_kernel`.

## Workloads

The benchmark uses the VAE from [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6/vae), Diffusers 0.39.0, PyTorch 2.13.0 with CUDA 13.0, cuDNN 92000 and Triton 3.7.1. GPUs are NVIDIA GB10 and B200. It compares the stock Hugging Face Diffusers VAE, the Qwen family of the vLLM-Omni channels_last fast path at [revision 608aa16](https://github.com/vllm-project/vllm-omni/tree/608aa16ffea57ecafd71a9081cc95a5643bcd4b2/vllm_omni/diffusion/distributed/autoencoders/wan_vae_fastpath), and the image-only implementation.

Encoder and decoder calls are measured independently on synthetic input. The encoder receives normalized RGB pixels and returns the complete posterior parameters. The decoder receives independently generated Gaussian latents and returns clamped RGB output. Each call handles one temporal frame per image.

Eager mode covers BF16 and FP16, batch sizes 1, 2, 4 and 8, and four resolutions in width × height order. These are 1024 × 1024, 1280 × 720, 1920 × 1080 and 360 × 640. The BF16 torch.compile comparison covers 1024 × 1024 batch 1 and 1920 × 1080 batch 2. It uses the default mode and static shapes. The Triton implementation recorded zero graph breaks and zero recompilations during measurement. The vLLM-Omni path had graph breaks, so its reported times include Python and eager execution.

## Measurements

Each of 136 conditions uses independent processes with seeds 8513, 8629 and 8741. The reported implementations receive the same two inputs. The compile run also interleaved the previous mixed PyTorch/Triton implementation as a control. Its calls are excluded from these tables. Each process records five synchronized wall-clock calls per implementation after warmup, alternating input and execution order. Each time is for the full batch. Model loading and compilation are excluded.

[summary.csv](summary.csv) contains one row per condition. A row is complete when all three seeds have five stable calls for every implementation and meet the benchmark's validation checks. The issues field records exclusions. It also records each implementation's time mean and sample standard deviation across seed means, peak extra allocated memory, and output error metrics. hf_saving_pct is the image implementation's paired time reduction against HF. oss_saving_pct is its paired reduction against vLLM-Omni. oss_vs_hf_saving_pct is vLLM-Omni's paired reduction against HF. Each is the mean of three per-seed percentages. A negative value indicates a slowdown. Confidence interval fields give the 95% half-width in percentage points using Student's t distribution with two degrees of freedom.

[measurements.csv](measurements.csv) contains the 6,120 timed individual calls. peak_extra_mib is the maximum increase in PyTorch allocated memory from the amount live immediately before a call. It excludes model weights already resident and allocator reservations. The allocation caps were 86 GiB on GB10 and 136 GiB on B200 for eager and 120 GiB on B200 for compile.

BF16 and FP16 passed all 128 eager conditions. BF16 passed all eight compiled conditions.

For each seed, output shape, finiteness and repeatability were checked. Encoder metrics cover posterior moments, mean and clamped log variance. The encoder screen uses normalized RMSE limits of 2% for BF16 and 1% for FP16. These are empirical thresholds and do not establish perceptual equivalence on real images.

## Final package checks

[outputs.csv](../../kernels/gb10-qwen-image-vae/validation/outputs.csv) records separate correctness runs with the real Qwen-Image checkpoint, loaded via `get_local_kernel` with Kernels 0.19.0 on GB10 and 0.19.1 on B200. These checks do not measure throughput. Each row compares the full posterior parameters or clamped pixels with the same-dtype Diffusers eager result. The normalized RMSE is the RMSE divided by the root mean square of the reference, floored at 1e-8. The last column compares two package calls with identical inputs.

| Precision | Eager comparisons on GB10 + B200 | Max normalized RMSE | B200 fullgraph comparisons | Max normalized RMSE |
|---|---:|---:|---:|---:|
| BF16 | 4 + 6 | 0.004906 | 4 | 0.004421 |
| FP16 | 4 + 6 | 0.000676 | 0 | — |

The table rounds nonzero maxima up. All 24 checks had finite outputs with the expected shape and dtype, and repeated calls agreed exactly. The four fullgraph checks used `torch.compile(fullgraph=True, dynamic=False)` with BF16 at 1024 × 1024 batch 1 and 1920 × 1080 batch 2. The package outputs matched the benchmark implementation exactly in all four checks.

For each operation, a CPU generator was seeded with `8513 * 10**9 + batch * 10**7 + 4096 * height + width`. The inputs were uniform RGB pixels in `[-1, 1]` or standard normal latents, converted to the selected dtype before transfer to CUDA. TF32 was disabled. These measurements do not cover every size in the timing grid.

A separate eager check compared the packaged BF16 and FP16 paths with the timed prototype on each GPU at 424 × 248 batch 2, 1024 × 1024 batch 1 and 1920 × 1080 batch 2. All 24 encoder and decoder comparisons matched exactly.
