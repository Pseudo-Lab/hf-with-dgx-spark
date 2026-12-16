# Wan2.1 VAE 단일 프레임 커널

[전체 벤치마크](../../reports/wan-vae-gb10/README.md) · [패키지 검증 기록](validation/b200-bf16.csv) · [커널 소스](torch-ext/wan_vae_kernel/)

## 실행 방법

GB10 또는 B200에서 기존 Diffusers Wan2.1 VAE를 사용합니다. 검증 환경은 Python 3.12, PyTorch 2.13.0+cu130, Triton 3.7.1, Diffusers 0.39.0, Hugging Face `kernels` 0.19.1입니다.

1. Python 3.11 이상과 setuptools, [Hugging Face kernel-builder](https://huggingface.co/docs/kernels/main/en/builder/build)가 있는 환경에서 저장소 루트를 기준으로 실행합니다.

   ```bash
   bash kernels/gb10-wan-vae/build.sh
   ```

2. 기존 파이프라인에서 CUDA로 옮긴 VAE에 한 번 적용합니다. `torch.compile`을 사용한다면 컴파일 전에 적용합니다.

   ```python
   from pathlib import Path
   from kernels import get_local_kernel

   kernel = get_local_kernel(Path("kernels/gb10-wan-vae").resolve())
   kernel.enable(pipe.vae)
   ```

3. 단독으로 사용할 때도 Diffusers의 기존 호출 방식을 유지합니다.

   ```python
   import torch

   vae = pipe.vae.eval()
   latents = torch.randn(1, 16, 1, 18, 32, device=vae.device, dtype=vae.dtype)
   with torch.inference_mode():
       image = vae.decode(latents).sample
   assert image.shape == (1, 3, 1, 144, 256)
   kernel.disable(vae)
   ```

`kernel.enable(vae)`는 같은 객체를 반환합니다. 저장된 모델을 다시 불러오면 새 객체에 다시 적용합니다. 모델의 모듈이나 장치를 교체하기 전에 `kernel.disable(vae)`로 원복합니다. 패키지는 로컬 빌드로 사용하며 `local/wan-vae-kernel`은 테스트용 별칭입니다.

## Dispatch

- Use the standard Diffusers 0.39 Wan2.1 `AutoencoderKLWan` in evaluation mode with weights already on GB10 (SM121) or B200 (SM100). A different model, unsupported device, missing Triton, or a preexisting instance override of `_decode` leaves the existing path in place.
- The fast path consumes contiguous latents `[B, 16, 1, h, w]` with the same device and dtype as the weights. It produces `[B, 3, 1, 8*h, 8*w]`. BF16, FP16 and FP32 are supported. Batch and resolution are selected by the caller. As usual, the backend and available memory limit the size.
- Multiple latent frames, training, enabled gradients, CUDA autocast, slicing, tiling and noncontiguous inputs use the original Diffusers decode path. Standard Diffusers validation still applies.
- The model owns the weights. A separate decoder view shares the parameter dictionaries. Each call reads the active temporal slice of each causal convolution. The residual blocks use implicit spatial padding and fused normalization, SiLU and bias/residual operations. The two edge convolutions retain explicit spatial padding.
- The original benchmark prepacked 30 weight slices once. The plugin materializes each slice on demand so weight updates are visible. Benchmark time and memory figures for that earlier runner do not measure this wrapper. Low-precision outputs can differ from Diffusers because of rounding.

## Optional compilation

```python
kernel.enable(vae)
decode = torch.compile(
    vae.decode,
    fullgraph=True,
    dynamic=False,
    options={"emulate_precision_casts": True, "layout_optimization": False},
)
with torch.inference_mode():
    image = decode(image_latents).sample
```

These settings match the single-frame validation. Different shapes can trigger compilation. Keep `vae.decode` available for video and other fallback cases.

## Package verification

The official `kernels` 0.19.1 loader resolved both the local path and the local repository alias on the B200 and Spark hosts. Spark was checked with CUDA hidden while another job was running. The eight tests and the following GPU checks ran on a B200.

With the Wan2.1-T2V-1.3B checkpoint, package outputs matched the previous optimized runner bit for bit in BF16, FP16 and FP32. Eager checks used B1 at 144×256 and 8×8, B2 at 248×424 and B4 at 96×160. Fullgraph Inductor checks used B1 at 144×256. A two-latent-frame input yielded the same five decoded frames as unmodified Diffusers. These comparisons do not establish bitwise equivalence to Diffusers for single images.

The [paired B200 measurements](validation/b200-bf16.csv) cover two batch-one BF16 eager cases. Each independent process used one seed (8513, 8629, 8741), two warmups and five measured calls per implementation, rotating the order. HF is Diffusers, OSS is the local vLLM-Omni port, and plugin is the kernel loaded through `get_kernel`. Times are synchronized wall-clock means. Savings are the mean of per-seed percentage reductions.

| Output H × W | HF ms | OSS ms | Plugin ms | Saved vs HF | Saved vs OSS |
|---|---:|---:|---:|---:|---:|
| 144 × 256 | 5.958 | 6.874 | 4.585 | 22.8% | 33.4% |
| 1024 × 1024 | 46.880 | 36.076 | 18.608 | 60.3% | 48.4% |

## Build and test

The CUDA variant uses `[torch-noarch]`. Triton compiles kernels at runtime. The builder revision is `21bdf69d97a289b9c581a0c60f63deed131647d5` in `flake.lock`. The build script generates the Python project and the namespaced operators, builds the CUDA variant, hashes its contents and checks the result. Run the following from the repository root after building.

```bash
cd kernels/gb10-wan-vae
LOCAL_KERNELS="local/wan-vae-kernel=$PWD" HF_HUB_OFFLINE=1 python -m unittest discover -s tests -v
```

The tests create a small Wan VAE without downloading model weights. See [NOTICE](NOTICE) for attribution and [LICENSE](LICENSE) for license terms.
