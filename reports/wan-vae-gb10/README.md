# GB10과 B200에서 Wan2.1 VAE 단일 프레임 디코딩 비교

[실행 가이드](../../kernels/gb10-wan-vae/README.md) · [패키지 소스](../../kernels/gb10-wan-vae/torch-ext/wan_vae_kernel/) · [조건별 결과](summary.csv) · [회차별 측정값](measurements.csv) · [패키지 검증 기록](../../kernels/gb10-wan-vae/validation/b200-bf16.csv)

## 두 실험의 차이

단일 프레임을 디코딩할 때 첫 프레임 앞의 두 값은 0입니다. 제안 구현은 시간축의 마지막 가중치만 사용해 30개 convolution의 시간축 길이를 3에서 1로 줄입니다. 이 중 28개는 공간 padding을 convolution에 맡깁니다.

- **최적화 실험**에서는 30개 가중치 슬라이스를 미리 복사했습니다. 아래 432개 조건은 이 구현을 측정했습니다. 복사한 가중치는 FP16과 BF16에서 44.1 MiB, FP32에서 88.2 MiB를 별도로 차지합니다.
- **배포용 패키지**는 모델의 가중치가 바뀌면 반영하도록 호출마다 슬라이스를 읽습니다. B200에서 BF16, eager, batch 1로 144×256과 1024×1024를 따로 측정했습니다. 패키지 실행 시간은 [별도 표](../../kernels/gb10-wan-vae/README.md#package-verification)를 참고하세요.

## 432개 조건

Wan2.1-T2V-1.3B의 VAE에 무작위 latent를 입력했습니다. 출력 해상도 12개, batch 1·2·4, BF16·FP16·FP32, GB10·B200, eager·torch.compile을 조합했습니다. 실행 환경은 PyTorch 2.13.0+cu130, Triton 3.7.1, Diffusers 0.39.0입니다. Inductor는 `fullgraph=True`, `dynamic=False`, `emulate_precision_casts=True`, `layout_optimization=False`를 사용했습니다.

| GPU | 실행 모드 | HF 대비 단축률 중앙값 | vLLM-Omni 이식본 대비 단축률 중앙값 | 평균 시간 1위 |
|---|---|---:|---:|---:|
| GB10 | eager | 67.4% | 52.3% | 108/108 |
| GB10 | torch.compile | 47.2% | 50.2% | 108/108 |
| B200 | eager | 61.4% | 51.1% | 106/108 |
| B200 | torch.compile | 47.4% | 53.2% | 105/108 |

## 원자료 읽는 법

[measurements.csv](measurements.csv)는 432개 조건에서 seed 3개와 회차 5개를 조합한 6,480행입니다. 한 행에 동일 입력으로 측정한 구현별 시간이 들어 있습니다.

- `hf`는 Diffusers 원본, `oss`는 [vLLM-Omni](https://github.com/vllm-project/vllm-omni/tree/0f4942faead2873238c02f97fd2f8e19a2ee07fb/vllm_omni/diffusion/distributed/autoencoders/wan_vae_fastpath)의 네 가지 연산을 같은 모델에 이식한 구현, `implicit`은 제안한 실험 구현입니다.
- `source=raw`는 새로 측정한 348개 조건입니다. `source=reused`는 이전 실험에서 동일한 조건과 seed로 측정한 84개 조건입니다. 후자의 `explicit` 열도 보존했으며, 순위 계산에는 위 세 구현만 사용했습니다.
- `height`와 `width`는 출력 이미지의 높이와 너비입니다. `order`는 해당 회차의 실행 순서입니다. `*_ms`는 CUDA 동기화를 포함한 배치 전체의 디코딩 시간입니다. `*_mib`는 실행 직전 대비 PyTorch의 최대 추가 할당량입니다.
- seed 8513·8629·8741은 별도 프로세스에서 실행했습니다. 입력 두 개로 예열한 뒤 두 입력을 번갈아 사용하고 매 회차에 실행 순서를 바꿨습니다. seed별로 5회 시간의 평균을 구하고 `100 × (1 − 제안 구현 평균 / 비교군 평균)`을 계산했습니다. 세 단축률의 평균이 조건별 단축률입니다. 각 표 행은 108개 조건의 중앙값입니다.

[summary.csv](summary.csv)는 조건별 평균 시간, seed 간 표준편차, 단축률의 95% t 신뢰구간과 정확도 지표를 담습니다. 출력은 [-1, 1]로 제한한 뒤 같은 latent를 FP32로 변환해 실행한 HF eager 결과와 비교했습니다. `exact_hf`는 같은 정밀도의 HF eager와 비트 단위로 일치한 출력 텐서 수입니다. 실제 생성 이미지의 지각 품질과 영상 생성 성능은 이 실험에서 평가하지 않았습니다.
