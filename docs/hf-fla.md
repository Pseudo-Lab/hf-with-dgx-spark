# Qwen 4에서 Hugging Face 게이트를 교체할 때의 BF16 재현 예제

[실제 모델 결과](../reports/qwen4-gb10/hf-fla.md) · [가중치 없는 재현 코드](../kernels/gb10-qwen4-lowbit/fla_witness.py) · [GPU 실행 기록](../reports/qwen4-gb10/gb10-01/hf-fla/witness.json) · [KREW 커널](../kernels/gb10-rmsnorm-gated/torch-ext/gb10_rmsnorm_gated/single.py) · [Hugging Face 기여 후보](hf-patches.md)

**작은 BF16 행렬 한 개면 중간 반올림 두 곳을 따로 확인할 수 있다.** Qwen4-35B-A3B의 대형 가중치를 받거나 답변을 생성하지 않아도 된다. [Transformers의 원래 층](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L103-L120)과 [FLA의 등록된 층](https://huggingface.co/kernels/kernels-community/fla/blob/8ece54e6ffeceb91ce2d1ceaaa007033c10562ae/build/torch-cuda/layers.py#L9-L23)이 같은 이름으로 대응해도 BF16으로 돌아가는 시점이 다르다. [FLA 내부 계산](https://huggingface.co/kernels/kernels-community/fla/blob/8ece54e6ffeceb91ce2d1ceaaa007033c10562ae/build/torch-cuda/modules/norm/fused_norm_gate.py#L81-L107)은 가중치와 게이트를 FP32에서 곱하고, 최종 저장 시 입력 형식으로 바꾼다.

## 왜 두 입력인가

`x`는 32행 128열이다. 각 행의 앞 64개 값은 1, 뒤 64개 값은 2다. 각 제곱, 부분합, 평균 2.5는 FP32로 정확히 표현된다. 따라서 제곱합을 더하는 순서로 아래 차이를 설명할 수 없다. 층의 엡실론은 0.000001이다. 가중치와 게이트는 표에 적은 하나의 값을 각각 모든 원소에 사용한다.

| 가중치 | 게이트 입력 | 두 번 모두 | 정규화 직후만 | 가중치 곱 직후만 | 최종 저장만 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.640625 | 0 | `3e50` | `3e50` | `3e4f` | `3e4f` |
| 0.5390625 | 1 | `3e80` | `3e7f` | `3e80` | `3e7f` |

표는 첫 열의 BF16 비트를 16진수로 쓴 것이다. 각 조건에서 행의 뒤쪽 64개 값은 정확히 두 배이고 비트 표현에 `0x80`을 더한 값이다. 첫 예제에서는 정규화 직후, 둘째에서는 가중치 곱 직후의 반올림 한 번을 생략하면 출력이 달라진다. 모두 1 ULP 차이다. 이 두 예제에서 Transformers와 KREW가 첫 결과 열에, FLA v3가 마지막 열에 일치했다. 이 작은 입력만으로 임의의 벡터나 모든 소프트웨어 버전에서의 동작을 일반화하지 않는다.

## 체크포인트 없이 재현

아래는 [고정된 환경](../kernels/gb10-rmsnorm-gated/requirements.txt)을 사용한다. 첫 명령은 표준 라이브러리로 공개 기록과 두 스칼라 증명을 확인한다. 두 번째는 CPU에서 실제 Transformers 층을 실행한다.

```bash
cd kernels/gb10-qwen4-lowbit
python -BES fla_witness.py --verify
python -B fla_witness.py
```

GPU 검사는 [빌드된 로컬 게이트](../kernels/gb10-rmsnorm-gated/README.md)와 FLA 및 einops의 고정 CUDA 패키지를 사용한다. 온라인 작업은 공개 스냅숏을 처음 받을 때 한 번이다. 받기 전에 [버전과 메타데이터 해시](../kernels/gb10-qwen4-lowbit/fla_package.py)를 확인한다. 내려받은 빌드의 코드를 실행하므로 사용할 리비전을 먼저 검토한다.

```bash
export PACKAGES="$(mktemp -d)"
python -B fla_package.py "$PACKAGES" --fetch
export HF_HUB_OFFLINE=1
export LOCAL_KERNELS="kernels-community/fla=$PACKAGES/fla/build:kernels-community/einops=$PACKAGES/einops/build"
python -B fla_package.py "$PACKAGES"
python -B fla_witness.py --gpu "$PACKAGES" --out "$PACKAGES/witness.json"
python -BES fla_witness.py --verify "$PACKAGES/witness.json"
```

`--fetch`는 익명으로 kernel 형식의 저장소에서 지정한 리비전만 받는다. 333개와 19개 파일의 SHA-256과 파일 목록을 각각 고정된 메타데이터에 대조한다. GPU 예제는 [공식 매핑 API](https://huggingface.co/docs/transformers/en/kernel_doc/loading_kernels)를 사용해 `RMSNormGated` 자리만 바꾸고 `use_fallback=False`로 호출한다. KREW 내부의 일반 구현 경로도 사전 검사 직후부터 막는다.

## Discussion draft for the integration maintainers

**Could the RMSNormGated mapping document intermediate BF16 rounding?**

On a DGX Spark with GB10, PyTorch 2.14.1+cu130, Transformers 5.27.1 and kernels 0.19.1, I compared `Qwen4MoeTextRMSNormGated` with `FusedRMSNormGated` from [kernels-community/fla v3](https://huggingface.co/kernels/kernels-community/fla/blob/8ece54e6ffeceb91ce2d1ceaaa007033c10562ae/build/torch-cuda/layers.py). The [Transformers mapping](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/integrations/hub_kernels.py#L189-L209) selects a fused implementation whose intermediate precision differs from this model's eager forward.

A checkpoint-free reproduction uses 32 identical BF16 rows, each containing 64 ones and 64 twos, epsilon 1e-6 and sigmoid gating. Use uniform BF16 weights and gate inputs. For (weight, gate) = (0.640625, 0) the first BF16 word is `0x3e50` in eager mode and `0x3e4f` with FLA. For (0.5390625, 1) it is `0x3e80` and `0x3e7f` respectively. Every partial sum of squares is exact. The examples isolate the casts after normalization and after the weight product. The linked test also checks the two single-cast counterfactuals.

Would a short note next to the mapping on expected numerical tolerance and a small test covering these cases be useful? I would keep the existing fused default. A separate inference-only layer can preserve the two conversions for users who need model-specific reproducibility. Exact matching on other inputs also depends on reciprocal RMS and sigmoid evaluation.

이 글은 검토용 초안이다. FLA의 허용 오차 정책을 위반했다고 단정하지 않는다. 유지관리자에게 전달하기 전에는 현행 매핑과 이미 열린 논의를 확인한다. [라이브러리 자체](hf-benchmark-output.md)의 출력 검증 문제와 구분한다.
