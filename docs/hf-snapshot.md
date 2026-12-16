# Hugging Face 커널 네 개를 게시 전에 확인하기

[로컬 검사기](check_hf_snapshot.py) · [CPU 테스트](test_hf_snapshot.py) · [모델 카드의 출력 대조](../kernels/gb10-qwen4-lowbit/verify_example.py) · [빌드와 예시](../kernels/gb10-qwen4-lowbit/README.md)

**여기서 만든 저장소 이름은 후보이며 공개 배포한 주소가 아니다.** [kernels-community의 기여 안내](https://github.com/huggingface/kernels-community/blob/main/CONTRIBUTING.md)는 직접 관리하는 커널을 자체 GitHub 조직에서 개발하고 Hub의 자체 네임스페이스에 게시하도록 권한다. KREW가 먼저 확인할 부분은 네 빌드를 같은 환경에서 함께 불러와 원본과 같은 결과를 내는지다.

## 네 패키지를 다시 빌드한 뒤

아래 명령은 검토한 로컬 소스와 [고정된 빌드 환경](../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)을 사용한다. 저장소 루트에서 실행한다. `CKPT`는 원본 체크포인트와 [로컬 토크나이저](../kernels/gb10-qwen4-lowbit/README.md)를 준비한 경로다.

```bash
# GPU 없이 합성 빌드로 정상 동작과 거부 조건 등 여덟 건 확인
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

## 직접 만든 커널과 공통 도구 개선의 기여 경로

[TVM FFI 휠과 Rust CUDA 빌드](hf-tvm-rust.md)에서 패키지 의존성, 로더 위치, 링크 순서와 로컬 설치 문제를 재현했다. 두 버전의 빌더를 수정한 사본에서 CPU 예제 네 개를 각각 새 환경에 설치하고 출력 비트를 확인했다.

[Hugging Face의 기여 지침](https://github.com/huggingface/kernels/blob/main/CONTRIBUTING.md)에 따라 공통 도구 변경은 먼저 문제를 재현한 이슈로 논의하고 유지보수자의 범위 동의와 기여자 등록 절차를 확인한다. 이 저장소에는 검토용 패치와 재현 결과만 두었다. HF 이슈, PR, 커널, 측정 데이터셋을 외부에 등록하지 않았다.

| 기여 후보 | 가장 작은 검토 단위 |
| --- | --- |
| [아키텍처 명칭](hf-kernel-builder-archs.md) | 문서 예시를 파서와 맞추거나 별칭을 허용하는 두 대안을 구분한다. |
| [비트 검사](hf-benchmark-bits.md) | 기존 허용오차 비교는 두고 원시 비트 비교를 선택 사항으로 제공한다. |
| [측정 파일 호환성](hf-benchmark-reader.md) | 로컬과 Hub에서 저장한 JSONL의 파라미터·하드웨어 정보를 똑같이 읽는다. |
| [Python 캐시 파일](hf-kernel-builder-bytecode.md) | 업로드 목록을 만들 때 해시와 다운로드가 이미 제외하는 캐시 파일을 뺀다. |
