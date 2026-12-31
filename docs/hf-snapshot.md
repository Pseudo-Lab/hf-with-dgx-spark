# Hugging Face 커널 네 개를 게시 전에 확인하기

[2026년 12월 31일의 배포 검토](hf-krew/README.md)와 [빌더의 전송 파일 대조](hf-krew/reproduce.md)에서 현재 후보의 파일 수와 공개 전 조건을 확인할 수 있다. 아래 실험의 파일 수는 각 실험에 명시된 소스 커밋 기준이다.

[로컬 검사기](check_hf_snapshot.py) · [CPU 테스트](test_hf_snapshot.py) · [모델 카드의 출력 대조](../kernels/gb10-qwen4-lowbit/verify_example.py) · [빌드와 예시](../kernels/gb10-qwen4-lowbit/README.md)

**여기서 만든 저장소 이름은 후보이며 공개 배포한 주소가 아니다.** [kernels-community의 기여 안내](https://github.com/huggingface/kernels-community/blob/main/CONTRIBUTING.md)는 직접 관리하는 커널을 자체 GitHub 조직에서 개발하고 Hub의 자체 네임스페이스에 게시하도록 권한다. KREW가 먼저 확인할 부분은 네 빌드를 같은 환경에서 함께 불러와 원본과 같은 결과를 내는지다.

자체 커널을 배포하려면 [Hub의 커널 저장소 안내](https://huggingface.co/docs/kernels/migration)에 따라 게시할 계정이나 조직의 커널 생성 권한과 저장소 유형을 확인한다. 이 로컬 검사는 Hub의 쓰기 권한을 확인하지 않는다. `huggingface/kernels` 공통 코드의 [기여 절차](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/CONTRIBUTING.md#open-an-issue-first)에서는 [huggingface/kernels#1124](https://github.com/huggingface/kernels/issues/1124)에서 [작은 CPU 재현 예제](hf-benchmark-issue.md)를 바탕으로 범위를 논의한다. 메인테이너가 범위에 동의한 후 추천 여부와 생성형 AI 사용 공개 항목을 확인한다. 자체 커널 배포와 공통 라이브러리 수정은 별도 절차다.

## 네 패키지를 다시 빌드한 뒤

아래 명령은 검토한 로컬 소스와 [고정된 빌드 환경](../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)을 사용한다. 저장소 루트에서 실행한다. `CKPT`는 원본 체크포인트와 [로컬 토크나이저](../kernels/gb10-qwen4-lowbit/README.md)를 준비한 경로다.

```bash
# GPU 없이 합성 빌드로 정상 동작과 거부 조건, 커밋 경계 확인
python3 -BES docs/test_hf_snapshot.py

# 기존 실물 빌드와 소스, 빌드의 해시 목록을 대조
python3 -IBS docs/check_hf_snapshot.py --files-only

# GB10의 프로젝트 가상 환경에서 캐시의 모듈과 내보낸 함수 확인
python -IB docs/check_hf_snapshot.py

# 추가로 실제 40개 층을 거쳐 ID 전용 생성과 전체 로짓 생성 대조
python -IB docs/check_hf_snapshot.py --model "$CKPT"
```

각 실행은 빈 임시 폴더로 시작한다. `HF_HUB_OFFLINE=1`로 두고 사용자 캐시, 로그인 토큰, `LOCAL_KERNELS` 재지정을 사용하지 않는다. 스크립트는 [빌더의 카드와 벤치마크 배치](https://github.com/huggingface/kernels/blob/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f/kernel-builder/src/upload.rs#L700-L826)를 따라 `README.md`, `benchmarks/benchmark.py`와 `build/torch-cuda`를 복사한다. `v1`과 빌드 커밋을 임시 캐시의 두 참조로 쓴다. 실제 Hub에서 게시 후 생기는 커밋 ID와 다르다.

- 메타데이터에서 패키지 이름, 버전, 라이선스, CUDA 백엔드, 커널과 빌더의 커밋 및 수정 여부를 확인한다. 네 빌드의 소스 커밋은 같아야 한다. Python·PTX 파일이 현재 소스와 같은지, 생성된 파일을 포함해 SHA-256이 기록과 일치하는지 검사한다.
- 카드에서 저장소명과 버전을 치환한 뒤 빌더 출력과 대조한다. 캐시 디렉터리는 제외하고 이전 빌드에서 남은 추가 모듈, 미기록 파일, 변조된 파일과 심볼릭 링크는 검사에서 거부한다. 이 검사는 프로젝트의 평면 파일 구성에 맞췄다.
- `get_kernel`에는 해당 저장소 하나만 허용 목록으로 지정한다. `version=1`과 `revision=…`을 각각 사용하고 두 경우 모두 임시 스냅샷의 `__init__.py`에서 모듈이 로드됐는지 검사한다. [공식 캐시 해석기](https://github.com/huggingface/kernels/blob/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f/kernels/src/kernels/_internals/resolver.py#L207-L263)를 사용한다.

## GB10에서 확인한 결과

| `huggingface-KREW/` 아래 후보 | 빌드 파일 | 카드와 벤치마크 포함 | 내보낸 함수 |
| --- | ---: | ---: | --- |
| `gb10-rmsnorm-gated` | 8 | 10 | `rms_norm_gated_gb10` |
| `gb10-qwen4-attention` | 35 | 37 | `decode_attention` |
| `gb10-binary-draft` | 8 | 10 | `prepare_binary_draft` |
| `gb10-qwen4-lowbit` | 46 | 48 | `load_lossless` |
| 합계 | 97 | 105 | |

[빌드 소스 ce78fa8](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/ce78fa87153ca2577fe4eee8e6b8589afabf6a58/kernels)에서 네 모듈을 버전과 커밋으로 모두 읽었다. Python 3.12, `kernels==0.19.1`, `huggingface-hub==2.7.0`, NVIDIA GB10 환경이다. [원본을 별도로 실행해 고정한 해시](../kernels/gb10-qwen4-lowbit/verify_example.py)와 대조했을 때 `[1, 2, 3]` 뒤의 **32개 토큰 ID와 원시 FP32 로짓 7,946,240개**가 일치했다. ID만 요청할 때 작동한 W4 선별이 전체 로짓 요청에서는 꺼지는지도 확인했다.

이 검사는 파일 선택과 클라이언트 호환성, 해당 환경의 로컬 실행을 다룬다. Hub 쓰기 권한, 서명, 게시자 신뢰, 실제 네트워크 전송이나 다른 GPU 지원은 확인하지 않는다. [Hub 요구 사항](https://huggingface.co/docs/kernels/kernel-requirements)을 검토한 뒤 실제 게시할 때에는 배포 커밋과 권한, 로그인 없는 새 환경에서의 다운로드를 따로 확인해야 한다.

## 한 파일로 저장한 3·4비트 모델까지 확인하기

[1d4fa05의 네 패키지](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/1d4fa050feec64e099ca6204fa8409aa39176b1e/kernels)를 다시 빌드한 뒤 [전문가별 3·4비트 선택](../reports/qwen4-gb10/expert-widths.md#한-파일로-저장하고-다시-불러오기)을 검증했다. 이 빌드에는 RMSNorm 10개, 어텐션 42개, 초안 10개, 저비트 85개로 총 **147개 파일**이 있다. 각 패키지의 상대 경로와 파일별 SHA-256을 묶어 고정했다. 위 105개 파일 표는 이전 커밋에 해당한다.

[검증 코드](check_hf_experts.py) · [오류를 주입한 검사](test_hf_experts.py) · [expert4](../reports/qwen4-gb10/gb10-01/expert-snapshot/expert4.json) · [expert35](../reports/qwen4-gb10/gb10-01/expert-snapshot/expert35.json)

- 먼저 각 모델에서 별도 프로세스의 `generate.py --cached`로 한국어 49토큰과 코드 847토큰을 입력했다. 일반 생성 명령은 자연 종료를 허용했으며 두 요청 모두 128토큰에 도달했다. CUDA Rust MTP7의 초안 깊이, 어휘와 검증 횟수를 확인하고 출력 ID를 같은 양자화 모델의 독립 복원 결과와 대조했다.
- 이어서 빈 오프라인 Hub 캐시로 `get_kernel`을 실행했다. 각 패키지에서 `version=1`과 `revision`이 같은 경로로 연결되는지 확인하고 후자로 모델을 실행했다. 두 모델 **각각** 생성 ID 256개, FP32 로짓 63,569,920개와 EOS를 가린 점수, 최종 캐시 7종의 유효 원소 45,736,000개가 기준과 일치했다. CLI에서는 ID만 검증한다. 전체 로짓과 상태의 일치는 두 번째 실행을 통해 확인한다.
- 이 검사는 공개 Hub 업로드, 실제 태그나 권한을 요구하지 않는다. `v1`은 로컬 별칭이다. `--cached`에는 본인이 만든 로컬 가중치 파일을 지정한다. 같은 양자화 결과의 전달 과정을 확인하는 검사이며, 양자화로 인한 원본 BF16 대비 차이는 [문항별 비교](../reports/qwen4-gb10/expert-widths.md#같은-300점-안에서-바뀐-답)에 있다.

```bash
# 저장소 루트에서 모델 없이 재검산
python3 -BES docs/test_hf_experts.py
python3 -BES docs/check_hf_experts.py --git

# 새로 기록할 때만 GB10, 네 빌드, 원본 모델, 해당 파일과 일치하는 기록이 필요하다.
# pyarrow 22.0.0이 보이는 평가 환경에서 실행한다. 아래는 가상환경에 설치한 경우다.
# 이 측정에서는 -IB에서 평가용 pyarrow만 별도로 sys.path에 추가했다.
# BUILD는 위 1d4fa05의 kernels 디렉터리다. FRESH는 비어 있는 출력 폴더다.
for profile in expert4 expert35; do
  python -IB docs/check_hf_experts.py "$FRESH" --inputs "$INPUTS" \
    --record "$profile" --packages "$BUILD" --model "$CKPT" \
    --weights "$PRIVATE/expert-cache/$profile.safetensors" || exit 1
done
python3 -BES docs/check_hf_experts.py "$FRESH" --inputs "$INPUTS" --git
```

`INPUTS`에는 [실행 기록](../reports/qwen4-gb10/gb10-01)의 `expert-widths`와 `expert-cache`가 들어간다. 캐시 파일 전체의 해시가 일치해야 한다. 다른 파일을 직접 만들었으면 먼저 [변환과 재로딩](../kernels/gb10-qwen4-lowbit/expert_cache_run.py)을 다시 실행해 그 파일에 맞는 기록을 사용한다. 개인 가중치 파일은 공개하지 않는다.

### 짧은 혼합 투영을 추가한 빌드

[eb778c6](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/eb778c666bc58f2788cd959addbc1e8b7906ae14/kernels)은 저비트 86개를 포함해 **148개 파일**이다. 같은 두 개인 파일을 읽고 CLI에 `--rust-mixed-decode`를 추가했다. `get_kernel`로 구성한 디코더는 캡처 전에 `api.mixed_decode()`를 켰다. [기존 오프라인 설정](#한-파일로-저장한-34비트-모델까지-확인하기)과 같이 16행 그래프는 만들지 않는다. 실제 성능을 비교할 때 준비한 [추가 16행 그래프](../reports/qwen4-gb10/mixed-decode.md#첫-실행에서-확인한-그래프-구성)와 구별된다.

| 모델 | 캡처한 1~8행 혼합 투영 | CLI의 생성 ID | 오프라인 패키지의 FP32 로짓과 점수 각 | 캐시 원소 |
|---|---:|---:|---:|---:|
| [expert4](../reports/qwen4-gb10/gb10-01/mixed-snapshot/expert4.json) | 616 | 256 | 63,569,920 | 45,736,000 |
| [expert35](../reports/qwen4-gb10/gb10-01/mixed-snapshot/expert35.json) | 568 | 256 | 63,569,920 | 45,736,000 |

각 층에서 혼합 가중치가 있는 투영만 새 커널을 호출했고 순서까지 대조했다. 두 생성의 토큰, 초안 통계, 로짓과 최종 상태가 앞선 각 양자화 모델의 기록과 일치했다. 이 경로의 모델에는 실제 가중치가 필요하다. 가중치 없이 확인하려면 [12개 합성 작업](../reports/qwen4-gb10/mixed-decode.md#hugging-face에서-같은-혼합-가중치로-비교하기)을 사용한다.

```bash
python3 -BES docs/check_hf_experts.py --git --mixed-decode

# 다시 측정할 때는 BUILD를 eb778c6에서 빌드한 kernels 경로로 지정한다.
for profile in expert4 expert35; do
  python -IB docs/check_hf_experts.py "$FRESH" --mixed-decode --inputs "$INPUTS" \
    --record "$profile" --packages "$BUILD" --model "$CKPT" \
    --weights "$PRIVATE/expert-cache/$profile.safetensors" || exit 1
done
python3 -BES docs/check_hf_experts.py "$FRESH" --mixed-decode --inputs "$INPUTS" --git
```

### 공개 가중치 없이 검증하는 전문가 배율 계산

[118f835](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/118f835186cee657db43b6118bd3e158972cfa05/kernels/gb10-qwen4-lowbit)에서 `ExpertScale` 8개를 더했다. 2비트와 3비트 전문가 한 개 분량의 입력을 합성해 8,192개 그룹의 FP16 배율과 FP32 오차·에너지, 후보 비용을 바이트 단위로 대조한다. 0.19.1과 개발판, 비트 비교 패치에서 각각 127개를 검증했다. [GPU 중앙값과 실험 범위](../reports/qwen4-gb10/packing.md#hugging-face에서-23비트-배율과-후보-순위-검증하기)와 [CPU에서 실행하는 검산](check_hf_panel_fit.py)을 함께 제공한다.

## Transformers의 RMSNormGated 매핑

[상위 PR #1110과 병합판 #1114의 오프라인 전환 시험](hf-offline-fallback.md)에서는 v1을 사용하다가 캐시에 없는 v2를 요청하고 다시 v1을 선택했다. 같은 Qwen 4 인스턴스에서 전용 커널이 960회 → 0회 → 960회 호출됐고 모두 원본의 생성 ID·로짓·게이트 출력·캐시와 일치했다. 병합판에서 모의 HTTP 429 이후에도 원래 연산으로 복귀했고 v1을 선택하면 다시 전용 커널을 960회 호출했다.

[검증 코드](check_hf_layer.py) · [원본과 두 매핑의 해시](../reports/qwen4-gb10/gb10-01/hf-mapping.json) · [패키지 카드의 적용법](../kernels/gb10-rmsnorm-gated/CARD.md#using-the-gb10-layer-in-transformers) · [Hugging Face의 레이어 매핑 안내](https://github.com/huggingface/kernels/blob/main/docs/source/layers.md)

[로컬 빌드 73f0742](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/73f074246424eec8ecfdc4425d1fa8a95cfceb5d/kernels)로 오프라인 Hub 캐시를 구성했다. `kernels 0.19.1`의 `LayerRepository`에서 버전 1과 빌드 커밋을 따로 지정했다. `use_kernel_mapping`의 키는 Transformers가 찾는 `RMSNormGated`이고, 실제로 선택하는 `layer_name`은 **`RMSNormGatedGB10`**이다. 이전 실험에 쓰던 `RMSNormGated` 구현은 생성 토큰을 바꿀 수 있다.

일반 Transformers 모델의 40개 층은 유지하고, 선형 어텐션의 정규화 30곳에만 `kernelize`를 적용했다. [예제 입력 ID](../kernels/gb10-qwen4-lowbit/verify_example.py)로 32토큰을 생성한 뒤 매번 원래의 `forward`를 복원했다. 두 매핑 각각에서 다음을 확인했다.

| 대상 | 조건별 관찰 수 | 결과 |
| --- | ---: | --- |
| 전용 커널 실행 | 960회 | 최초 준비 후 기준식 호출 0회 |
| 레이어 출력 BF16 | 4,177,920개 | 바이트 해시 일치 |
| 전체 어휘 로짓 FP32 | 7,946,240개 | 바이트 해시 일치 |
| 그리디 결과와 처리한 점수 | 32위치 | 생성 ID 및 점수 해시 일치 |
| 캐시 | 132개 텐서 | 종류별 모양, 자료형, 내용의 해시 일치 |

일회성 합성 입력 검사와 시그모이드 표 준비를 마친 뒤, 기준식을 다시 부르면 즉시 실패하게 했다. 출력 수집과 호출 계측이 들어가므로 이 수치를 속도 측정에 사용하지 않았다. 이 검사는 고정된 입력의 호환성에 한정된다.

```bash
# 저장소에 포함된 해시와 이전 커밋의 소스 확인
python3 -BES docs/test_hf_layer.py
python3 -BES docs/check_hf_layer.py --git

# 위와 같은 네 패키지와 원본 모델로 새 경로에 다시 기록
python -IB docs/check_hf_layer.py --model "$CKPT" --out "$NEW_RECORD" --git
```

## 직접 만든 커널과 공통 도구 개선의 기여 경로

[세 사람이 나눠 확인할 수정안과 버전별 결과](hf-patches.md)에서 0.19.1과 개발판 세 커밋에 적용할 순서와 확인 방법을 정리했다.

[TVM FFI 휠과 Rust CUDA 빌드](hf-tvm-rust.md)에서 패키지 의존성, 로더 위치, 링크 순서와 로컬 설치 문제를 재현했다. 두 버전의 빌더를 수정한 사본에서 CPU 예제 네 개를 각각 새 환경에 설치하고 출력 비트를 확인했다.

[Hugging Face의 기여 지침](https://github.com/huggingface/kernels/blob/main/CONTRIBUTING.md)에 따라 공통 도구 변경은 먼저 문제를 재현한 이슈로 논의하고 유지보수자의 범위 동의와 기여자 등록 절차를 확인한다. 이 저장소에는 검토용 패치와 재현 결과만 두었다. 출력 버퍼 문제는 [huggingface/kernels#1124](https://github.com/huggingface/kernels/issues/1124)에 보고했다. 코드 PR, 커널, 측정 데이터셋은 올리지 않았다.

| 기여 후보 | 가장 작은 검토 단위 |
| --- | --- |
| [설치 전 CUDA 대상 검사](hf-cuda-target.md) | 지정한 GPU를 지원하지 않는 빌드가 있으면 잠금 파일의 본문을 받기 전에 중단한다. |
| [SDK 버전 표기](hf-kernel-builder-variant.md) | CLI가 디렉터리의 점 표기와 Nix의 밑줄 표기를 같은 빌드로 연결하는지 확인한다. |
| [아키텍처 명칭](hf-kernel-builder-archs.md) | 문서 예시를 파서와 맞추거나 별칭을 허용하는 두 대안을 구분한다. |
| [실제 출력 보존](hf-benchmark-output.md) | 기준 함수가 출력과 겹치는 곳에 써도 실제 커널 결과를 검사한다. |
| [비트 검사](hf-benchmark-bits.md) | 기존 허용오차 비교는 두고 원시 비트 비교를 선택 사항으로 제공한다. |
| [측정 파일 호환성](hf-benchmark-reader.md) | 로컬과 Hub에서 저장한 JSONL의 파라미터·하드웨어 정보를 똑같이 읽는다. |
| [Python 캐시 파일](hf-kernel-builder-bytecode.md) | 업로드 목록을 만들 때 해시와 다운로드가 이미 제외하는 캐시 파일을 뺀다. |
| [빌드별 커밋 경계](hf-kernel-builder-batches.md) | 업로드가 중단돼도 한 빌드의 파일을 두 커밋으로 나누지 않는다. |
| [파일 수 사전 검사](hf-kernel-builder-file-limit.md) | 전송할 커밋마다 예상 파일 수가 지정한 한도를 넘는지 검사한다. |

## 버전과 커밋으로 불러온 어텐션 커널을 전체 모델에 적용하기

[검사기](check_hf_inline_load.py) · [기록](../reports/qwen4-gb10/gb10-01/hf-inline-load.json) · [검사한 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/93bd67ca84f68f59921eefa75e22c5c254eae4ab/kernels/gb10-qwen4-attention) · [카드의 예시](../kernels/gb10-qwen4-attention/CARD.md)

**두 선택 방법 모두 Transformers 원본 BF16의 결과를 그대로 냈다.** 빈 임시 캐시에 네 빌드의 파일 172개를 준비했다. 이 캐시에서 `huggingface-KREW/gb10-qwen4-attention`을 `version=1`과 `revision="93bd67ca84f68f59921eefa75e22c5c254eae4ab"`으로 각각 선택하고 실제 가져온 모듈의 경로도 검사했다. 버전과 커밋은 이 검사에서만 채운 로컬 참조다. 네트워크와 로그인 정보를 쓰지 않았다.

| 입력 | 카드처럼 한 번 실행 | `generate`로 128토큰 생성 | 두 경로에서 각각 확인한 호출 |
|---|---|---|---|
| 49토큰 | 일치 | 일치 | 두 긴 입력용 커널 모두 0회 |
| 코드 847토큰 | 일치 | 일치 | `fused_delta_inline` 30회, `delta_scan` 30회 |

- [카드](../kernels/gb10-qwen4-attention/CARD.md)처럼 `logits_to_keep=1`로 전방 계산한 결과는 두 입력에서 로짓 496,640개와 캐시 원소 43,054,400개다. 최적화 범위를 빠져나온 뒤에도 같은 계산을 반복해 원상 복구를 확인했다.
- 생성은 두 입력 모두 EOS를 제한해 정확히 128토큰씩 진행했다. 각 선택 방법에서 ID 256개, FP32 로짓과 후처리 점수 각 63,569,920개, 최종 캐시 원소 45,736,000개를 원본의 값 또는 원본 바이트의 해시와 대조했다. 동일한 결과를 두 번 합산하지 않았다.
- 어텐션의 DeltaNet 감쇠와 스캔을 선택해 검증한 실험이다. 전체 모델 비교에 사용한 기준값 계산은 검사기 안에서만 한다. 시간 측정과 분리했다. [속도 측정은 별도 W3 실험](../reports/qwen4-gb10/context.md#deltanet-감쇠를-사용할-때-계산하기)에 있다.

기록만 검사하려면 저장소 루트에서 아래 두 줄을 실행한다.

```bash
python3 -BES docs/check_hf_inline_load.py --git
python3 -BES docs/test_hf_inline_load.py
```

전체 모델을 재실행하려면 같은 소스 커밋에서 빌드한 네 패키지가 필요하다. `CKPT`는 토크나이저를 포함한 고정 모델 폴더다. `WORK`에 기존 기록이 없는 이름을 사용한다. `pyarrow`까지 설치한 실험용 가상 환경에서는 아래처럼 실행한다. 검증 장비에서는 평가용 패키지를 별도 경로에 설치해 `PYTHONPATH`와 `python -PBu`를 사용했다.

```bash
export PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.775
python -IBu docs/check_hf_inline_load.py --git --model "$CKPT" \
    --record "$WORK/inline.json"
python3 -BES docs/check_hf_inline_load.py --git --record "$WORK/inline.json"
```

## 네 패키지를 불러와 Qwen 4 전체를 실행하기

로컬 스냅샷을 `kernels 0.19.1`의 `get_kernel`로 선택한 뒤 Qwen4-35B-A3B에 적용했다. [검사기](check_hf_spark.py)는 실행마다 새 임시 캐시를 만들고 오프라인 모드에서 `huggingface-KREW` 아래의 후보 이름을 쓴다. 패키지별로 명시한 한 저장소만 신뢰하고 불러온 모듈의 실제 경로와 진입점을 검사한다. 저비트 패키지 112개, 어텐션 45개, RMSNorm 10개, 이진 초안 모델 10개로 두 프로세스가 같은 [소스 커밋](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/3d9b8730419da926dea73bc75dcd1cfee13da9be/kernels)의 177개 파일을 사용했다. Hub에는 게시하지 않았다.

| 전체 모델 | 오프라인 선택 | 생성 ID | 첫 토큰 ms | 전체 초 | 전체 토큰/초 | 첫 토큰 이후 토큰/초 |
|---|---|---:|---:|---:|---:|---:|
| [무손실 BF16](../reports/qwen4-gb10/gb10-01/hf-spark/bf16.json) | `version=1` | 7,630 | 241.46 | 16.473 | 463.19 | 470.05 |
| [W3와 공유 전문가](../reports/qwen4-gb10/gb10-01/hf-spark/w3-shared.json) | `revision`에 40자리 커밋 지정 | 7,230 | 117.88 | 7.354 | 983.08 | 999.11 |

두 실행은 98토큰 JSON 요청과 `--reuse-preflight`를 썼다. 각 모델에서 기존 [직접 로드한 CLI 기준](../reports/qwen4-gb10/basalt-speed.md#두-명령으로-재현하기)과 생성 ID 전체의 SHA-256, 길이, 종료 여부, 검증 블록 수와 채택 수 등이 일치했다. 두 모델은 서로 다른 답변을 생성한다. 이 표는 패키지 연결을 검사한 단일 실행으로, 두 선택 방법의 속도 비교나 모든 로짓의 재검증에는 쓸 수 없다. 시간은 로드와 그래프 준비를 마친 뒤부터 쟀다.

검산은 저장소 루트에서 실행한다.

```bash
python3 -BES docs/check_hf_spark.py --git
python3 -BES docs/test_hf_spark.py
```

다시 실행할 때는 고정된 네 패키지와 모델, [실험 입력](../reports/qwen4-gb10/basalt-speed.md#재현)을 준비하고 새 결과 폴더를 지정한다. `OUT`에는 기존 기준 기록이 있어야 한다. 새 프로세스마다 로더를 초기화한다.

```bash
export PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.775
python -PBu docs/check_hf_spark.py --git --measure bf16 --folder "$NEW" \
    --inputs "$OUT" --root "$CKPT" --fixtures "$FIX"
python -PBu docs/check_hf_spark.py --git --measure w3-shared --folder "$NEW" \
    --inputs "$OUT" --root "$CKPT" --fixtures "$FIX" --cached "$PRIV/ring-mid.safetensors"
python3 -BES docs/check_hf_spark.py --git --folder "$NEW" --inputs "$OUT"
```

## 반복되는 JSON을 1,024행으로 검증하기

같은 네 패키지의 새 빌드에서 실제 `--spark-1024` 명령을 [각각 두 프로세스에서 실행했다](../reports/qwen4-gb10/spark-1024.md). [검사기](check_hf_wide.py)는 모델별로 두 설정을 순서를 바꿔 실행하고 전체 생성 ID, 각 위치의 전 어휘 로짓, 최종 캐시를 대조한다. JSON 200항목을 생성할 때 준비가 끝난 뒤 첫 토큰을 포함한 처리량은 무손실 BF16에서 **767.68토큰/초**, W3에서 **1,183.49토큰/초**였다. 평균 9.939초와 6.109초다. **모델을 처음 불러와 한 번만 생성하는 경우**에는 양쪽 모두 128행 설정이 빨랐다. [실측과 반복 횟수별 계산](../reports/qwen4-gb10/spark-start.html)은 파일을 저장해 오프라인에서 열 수 있다.
