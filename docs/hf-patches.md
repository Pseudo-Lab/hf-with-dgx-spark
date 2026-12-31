# Hugging Face Kernels 기여 후보를 함께 검증한 결과

**[호환성 검증과 복사 비용](verify-buffer/compat/README.md) · [두 수정 후보 비교](verify-buffer/choices/README.md)**

첫 복사 패치를 그대로 쓰면 검증 단계에서 실제 출력을 조립하는 공개 예제 네 건이 실패한다. 아래 결과는 출력이 미리 준비된 조건에서 확인했다.

[프로젝트별 기여 순서와 세 사람의 역할](hf-contribution-strategy.md) · [수정안 목록과 재현 근거](hf-snapshot.md#직접-만든-커널과-공통-도구-개선의-기여-경로) · [순서와 파일 해시 검사](check_hf_patches.py) · [검사기의 실패 조건](test_hf_patches.py) · [BF16·FP32 검사](check_hf_bitwise.py) · [GB10 반올림 재현](f32x2.md) · [모델 통합 시 BF16 반올림과 검토용 질문](hf-fla.md)

**첫 제안은 [기준 함수 실행 전에 출력 보존하기](hf-benchmark-output.md)다.** 커널의 출력과 기준 함수의 버퍼가 겹치면 커널이 틀려도 검증을 통과할 수 있다. 기본 허용오차와 기존 설정을 유지하는 작은 변경으로 CPU와 GB10에서 이 오류를 검출했다. [huggingface/kernels#1124](https://github.com/huggingface/kernels/issues/1124)에 최소 재현과 비용을 보고했다. [영문 이슈 사본](hf-benchmark-issue.md)도 남겼다. 이 변경은 아래의 묶음과 별도로 시험했다.

**다음 후보는 [벤치마크의 선택적 비트 검사](hf-benchmark-bits.md)다.** GB10에서 같은 토큰을 생성해도 로짓 비트가 달라질 수 있다. 특히 BF16의 1.0과 1.0078125는 기본 허용오차로 같다고 판정된다. 검증을 요청한 작업만 원소별 비트를 비교하고 기존 작업의 기본값과 시간 측정 구간을 유지한다. Qwen 4에서 이 검사는 개발 및 사후 검증에 쓴다. 실제 생성 중에 토큰마다 원본을 다시 계산할 필요가 없다.

[정수 ID 비교](hf-benchmark-indices.md)에서는 128위 후보를 129위로 잘못 바꿔도 현재 허용 오차로 검증을 통과했다. 이 비교만 독립적으로 바꾼 안은 [4가지 입력으로 직접 재현](verify-indices/README.md)할 수 있다. 아래의 13개 조합에는 넣지 않았다.

[출력 크기 검사](verify-shape/README.md)도 따로 시험했다. 배치에서 반복된 한 행을 빼거나, 배치 차원을 없애거나, 빈 텐서를 반환해도 `torch.allclose`의 브로드캐스팅으로 검증이 통과하는 경우가 있었다. [수정안](benchmark-shape.diff)은 원소 비교 전에 크기가 같은지 확인한다. CPU와 GB10에서 두 버전을 수정 전후로 [48회 실행](../reports/qwen4-gb10/gb10-01/hf-shape.json)했다. 잘못 통과한 12건은 수정 후 전부 거부했고 올바른 비연속 텐서와 허용 오차 안의 결과는 통과시켰다. 수정한 CLI로 [네 패키지의 167개 작업](verify-shape/README.md#local-kernels-on-gb10)도 검증했다. [이슈 초안](verify-shape/issue.md)은 외부 커널을 받지 않고 CPU에서 실행할 수 있다.

[그래프 재생 결과까지 검사하는 별도 수정안](hf-benchmark-replay.md)에서는 일반 호출 때 정상인 BF16 값이 캡처된 연산에서만 달라지는 결함을 주입했다. 그래프 확인과 비트 비교를 모두 켜면 저장소를 공유하는 경우와 분리한 경우의 여섯 오류를 모두 거부했다. 아래의 11개·13개 묶음과 별도로 적용해 검사했다.

[실제 커널의 상위 128개 선택](hf-shortlist.md)에서는 가중치를 내려받지 않고 개발판, 정수 수정안, 13개 수정안을 비교했다. CLI 한 종류마다 22개 결과를 남겼다. 모델이 준비된 GB10에서의 처리량은 [전체 모델 실험](../reports/qwen4-gb10/draft-index.md)에 따로 담았다.

[DFlux의 W4·W8 투영](../reports/qwen4-gb10/dflux.md#hugging-face-벤치마크에서-dflux-출력-투영-검사하기)은 설치본과 개발판, 비트 비교 수정본에서 각각 24개 항목을 실행했다. 커널 패키지 안의 추가 검사는 입력을 바꾼 뒤 재생한 결과 393,216개도 같은 비트인지 확인한다.

[임베딩과 n-gram 조회 비교](hf-embeddings.md)는 개발판, 비트 검사 수정안, 그래프 재생 검사를 더한 수정안에 같은 패키지를 넣었다. 각 실행기의 80개 작업 중 10개가 새 조회 시험이다.

[부호 있는 0과 실제 QSA의 오류](hf-benchmark-bits.md#실제-희소-어텐션이-검증을-통과한-오류)도 [CPU 두 원소](verify-zero/README.md)로 재현할 수 있다. 0.19.1과 개발판이 놓친 90개 원소의 차이를 선택적 비트 비교 패치가 검출했다.

[DeltaNet의 상태 복원](../reports/qwen4-gb10/state-vector.md) 시험은 일반 호출과 CUDA 그래프 모두에서 처리한 모든 단계의 BF16 출력과 반환 시점의 FP32 상태를 비교한다. 19단계와 48단계에서 남은 갱신이 있는 경우와 없는 경우를 확인했다.

[32개 요청의 길이와 블록 배치](../reports/qwen4-gb10/group-qsa.md#같은-kv로-hugging-face-벤치마크에서-순서-효과-확인하기) 시험에서 어텐션 작업 79개를 설치본, 개발판, 비트 검사판에서 실행했다. 입력 해시와 캐시의 미래 위치를 검사하며 요청마다 두 헤드를 붙이는 효과와 길이 분류의 효과를 구분했다.

[493개 작업의 세 실행기 비교와 재현 절차](#gb10에서-같은-493개-작업을-세-실행기로-비교하기) · [QSA·DeltaNet·PLE 등 72개 속도 비교](../reports/qwen4-gb10/hf-graphs.md)

## 세 사람이 독립적으로 확인할 부분

같은 클래스에서도 [이름 안에 `benchmark_`가 한 번 더 나오면](verify-suffix/README.md) 8행을 기대한 작업이 1행으로 실행됐다. 두 작업이 같은 결과명으로 기록돼 여덟 번째 행에 넣은 오류도 놓쳤다. 작업명의 첫 접두사만 지우는 [독립 수정안](benchmark-suffix.diff)을 적용하자 0.19.1과 개발판 모두 오류를 검출했다. CPU에서 수정 전후와 이름을 바꾼 대조군까지 [16번 실행](../reports/qwen4-gb10/gb10-01/hf-suffix.json)했다. 같은 시점에 네 패키지에서 확인한 195개 이름 중 이 조건에 해당하는 것은 없었다. 이 검사는 GPU의 처리량을 측정하지 않는다.

세 사람이 각각 파일을 추가할 때는 **한 패키지 안에서 클래스명과 작업명의 조합을 고유하게** 둔다. [서로 다른 파일의 같은 이름을 시험](verify-names/README.md)하자 두 버전의 CLI가 모두 앞 파일의 결과와 검증 상태를 잃었다. 이름만 바꾸면 두 결과가 남는다. [별도 수정안](benchmark-names.diff)은 충돌 시 오류를 출력한다. 네 패키지의 [179개 작업](../reports/qwen4-gb10/gb10-01/hf-workloads.json)에서는 충돌이 없었다. [영문 이슈 초안](verify-names/issue.md)과 실제 CPU CLI를 사용하는 대조군을 함께 두었다.

| 담당 범위 | 가장 작은 검토 단위 | 한 가지 실패 사례 |
| --- | --- | --- |
| 모델과 수치 | [벤치마크 비교](benchmark-bitwise.diff)와 [재현](hf-benchmark-bits.md) | 부호가 다른 0이나 NaN의 다른 페이로드를 같은 출력으로 판정하는지 본다. |
| 설치와 호환성 | [CUDA 대상 검사](hf-cuda-target.md) 및 [관련 논의 #698](https://github.com/huggingface/kernels/issues/698) | GB10용으로 한정한 빌드를 다른 GPU에 미리 받을 때, 설치 불가능한 본문까지 받는지 확인한다. |
| 빌더와 배포 | [빌드 경계](hf-kernel-builder-batches.md)와 [옵션으로 정하는 파일 한도](hf-kernel-builder-file-limit.md) | 중단 후 불완전한 빌드가 남거나 최종 회차의 한도 초과를 첫 전송 뒤에 아는지 본다. |

[상위 프로젝트의 기여 절차](https://github.com/huggingface/kernels/blob/34d890fc3738c1c09389ac7e5efda1028fea4cb8/CONTRIBUTING.md)에 따라 각 문제의 기존 논의와 담당자를 확인하고, 재현 조건과 변경 범위를 유지보수자와 먼저 논의한다. AI로 작성한 초안에 관해 요청한 공개 방식과 기여자 승인 절차도 확인한다. 예를 들어 [SDK 명칭 #1068](https://github.com/huggingface/kernels/issues/1068)에는 다른 기여자의 제안이 있다. KREW가 추가로 제공할 근거는 점과 밑줄 표기 모두에서 실제 Nix 빌드 대상이 같은지 확인한 [48개 사례](hf-kernel-builder-variant.md)다. 외부 이슈, PR이나 Hub 저장소를 만들지 않았다.

## 버전별로 수정안을 함께 적용한 시험

| Hugging Face 소스 | 수정안 / 영향 파일 | 빌더 + TVM 통합 + 공통 Rust | 오프라인 Python | 공개 목록 조회 | GPU 전용 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [0.19.1](https://github.com/huggingface/kernels/tree/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f) | 11 / 22 | 70 + 1 + 131 | 1,448 | 1 | 1 |
| [668d09c](https://github.com/huggingface/kernels/tree/668d09cb75f62ddd58ee01199b2d058562ac8bd1) | 13 / 27 | 42 + 1 + 134 | 1,495 | 1 | 4 |
| [34d890f](https://github.com/huggingface/kernels/tree/34d890fc3738c1c09389ac7e5efda1028fea4cb8) | 13 / 27 | 42 + 1 + 134 | 1,495 | 1 | 4 |
| [9bdc15b](https://github.com/huggingface/kernels/tree/9bdc15b8d2241274351e3ee71bf079146cea993c) | 13 / 27 | 42 + 1 + 134 | 1,495 | 1 | 4 |
| [9f1bae5](https://github.com/huggingface/kernels/tree/9f1bae569e546733c50e822c883962b1c8e71ba3) | 13 / 27 | 42 + 1 + 134 | 1,498 | 1 | 4 |
| [0727dcb](https://github.com/huggingface/kernels/tree/0727dcb904951f6f736bb5aea66dc2dbdd69af29) | 13 / 27 | 42 + 1 + 134 | 1,498 | 1 | 4 |
| [4bba8ae](https://github.com/huggingface/kernels/tree/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01) | 13 / 27 | 42 + 1 + 134 | 1,498 | 1 | 4 |
| [8d5cd42](https://github.com/huggingface/kernels/tree/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b) | 13 / 27 | 42 + 1 + 134 | 1,498 | 1 | 4 |

표의 테스트 수는 각 환경에서 선택해 통과한 범위다. 앞의 두 개발판은 [CI 변경](https://github.com/huggingface/kernels/commit/34d890fc3738c1c09389ac7e5efda1028fea4cb8)을 사이에 두고 대상 27개 파일의 입력과 출력이 모두 같았다. [캐시 누락과 요청 제한을 처리하는 #1114](https://github.com/huggingface/kernels/pull/1114)가 반영된 9bdc15b에서도 대상 27개 파일은 동일했다. 이 버전에서는 수정안을 적용하지 않은 별도 빌드로 [Qwen 4 전체 모델의 복귀와 재시도](hf-offline-fallback.md)도 확인했다. 0.19.1에서는 개발판의 [Hub 벤치마크 읽기](hf-benchmark-reader.md)와 SDK 이름 변경을 빼고 기존 TVM 링크 템플릿에 맞춘 [별도 패치](kernel-builder-tvm-link-stable.diff)를 사용했다. 아키텍처 키는 두 철자를 모두 허용하는 [호환 별칭](torch-noarch-aliases.diff)을 선택했다. [문서만 수정하는 방법](torch-noarch-spelling.diff)은 이 조합에서 제외했다.

[XPU 마이너 버전 처리](https://github.com/huggingface/kernels/pull/1111)와 [Windows용 XPU 빌드 변경](https://github.com/huggingface/kernels/pull/1106)이 포함된 9f1bae5는 패키지 선택 코드와 TVM 빌드 템플릿이 달라졌다. 같은 13개 수정안을 그대로 적용하고, 달라진 원본과 적용 결과를 각각 별도 해시로 검증했다. 표는 GB10과 AArch64 Linux에서 실행한 테스트다. 실제 XPU와 Windows 실행은 이 범위에 포함되지 않는다.

[모듈별 로깅 변경](https://github.com/huggingface/kernels/pull/1117)이 들어간 0727dcb에서는 레이어, 잠금 및 변형 선택 코드와 레이어 테스트가 달라졌다. 수정안 13개가 다루는 27개 파일의 입력·결과 해시는 9f1bae5와 같았다. 양쪽 모두 원본과 출력 보존 패치만 적용한 별도 클라이언트로 [같은 버퍼를 다시 쓰는 경우](hf-benchmark-output.md#xpu-관련-변경이-추가된-개발판)를 비교했다.

[벤치마크 설치 안내](https://github.com/huggingface/kernels/commit/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01)가 반영된 4bba8ae에서는 카드가 달라졌다. 27개 파일에 대해 수정 전후의 해시는 0727dcb와 동일했다. KREW의 네 카드에도 테스트에 쓴 패키지 버전과 로컬 빌드 명령을 표시했다. 이 버전으로 [출력 버퍼를 공유하는 오답](hf-benchmark-output.md)도 재현했다.

[8d5cd42](https://github.com/huggingface/kernels/commit/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b)에서는 Nix가 참조하는 PyTorch 2.16.0 배포 파일과 XPU용 Triton 설정이 바뀌었다. 13개 수정안이 다루는 27개 파일은 4bba8ae와 수정 전후 해시가 같았다. 두 환경에서 [출력 보존 수정안](hf-benchmark-output.md)을 따로 적용해 같은 재현 코드가 오답 두 개를 거르고 정답 한 개를 받는지 확인했다. GB10 런타임은 기존 `2.14.1+cu130`을 유지했다. PyTorch 2.16.0에서의 생성 동등성이나 Nix 전체 빌드는 여기서 검증하지 않았다.

- [CPU와 GB10의 비트 검사](check_hf_bitwise.py)는 BF16의 가능한 65,536개 표현을 한 배열에 넣었다. 전치와 저장소 오프셋이 달라도 복사본이 같았고 31개 위치에서 16개 비트 중 하나만 뒤집은 496건은 모두 검출했다. 65,536개 전체에서 각 비트를 한꺼번에 뒤집은 16개 배열도 거부했다. 모양·자료형이 다른 입력과 부호가 다른 0을 검출했다.
- [설치 검사기](check_hf_target.py)에서 [네 개의 고정 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/eaeb59450b7e1a0546691f51b7f6f78942d91179/kernels)를 로컬 전송 계층에 둔 결과가 단독 패치 때와 일치했다. 대상 GPU의 계산 능력 12.1을 지정하면 본문 9,085,850바이트를 허용했다. 계산 능력 12.0으로 잠금 파일을 지정한 CLI는 첫 메타데이터 1,103바이트만 읽고 중단했다. RTX나 다른 GPU에서 실행한 수치로 해석할 수 없다.
- 각 빌더에서 [별칭 및 중복 검사](check_noarch.py) 10개와 [로컬 서버의 중단 시험](check_hf_interrupt.py)을 통과했다. 시험 한도 50,000개에 50,712개가 될 때 전송 전에 중단했고, 교체 결과가 정확히 50,000개인 사례는 허용했다. 파일 수 검사에는 페이지 누락과 기존 PR의 별도 파일 목록을 포함했다. 실제 Hub에는 쓰지 않았다.
- 각 클라이언트는 같은 GB10에서 [5cf317d 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/5cf317d37af7157a76ce191b64820ba4b094705d/kernels) 네 개를 로컬 스냅샷 110개 파일로 불러왔다. 각 패키지의 공개 함수와 모듈 출처를 확인했다. 이 단계의 목적은 배포 호환성이다. 전체 모델의 속도와 로짓 검증은 [모델 보고서](../reports/qwen4-gb10/stream.md)에서 다룬다.

## 원본 체크아웃을 유지하면서 재현하기

첫 두 명령에는 Python 표준 라이브러리만 필요하다. 마지막 명령에서 `HF_SRC`는 위 여덟 버전 중 하나를 가리키는 로컬 Git 체크아웃이다. `--checkout`을 여러 번 지정할 수 있다.

```bash
python3 -BES docs/check_hf_patches.py --show-order
python3 -BES docs/test_hf_patches.py
python3 -BES docs/check_hf_patches.py --checkout "$HF_SRC" --show-order
```

기본 검사는 패치 이름·순서·바이트의 SHA-256을 확인한다. 체크아웃을 주면 `HEAD`의 Git 객체에서 대상 파일만 읽어 임시 디렉터리에 복사한다. 각 수정안에 `git apply --check`를 실행한 뒤 그 복사본에 차례로 적용하고 전후 파일 해시도 비교한다. 작업 중인 파일과 인덱스를 수정하지 않는다. 모르는 커밋이면 중단한다. 이 명령은 아래 빌드와 테스트를 대신 실행하지 않는다.

실물 검증에는 위 순서로 수정안을 적용한 **별도 사본**과 그 소스로 다시 빌드한 Rust 확장 및 Python 클라이언트를 썼다. 다른 버전의 설치본을 가져오지 않도록 `kernels.__file__`과 `kernels._rust.__file__`을 확인한다. `KREW_REPO`는 이 저장소의 절대 경로다. `--offline`은 Cargo의 캐시가 있을 때 사용한다. 아래 명령은 사본의 루트에서 Bash로 실행한다.

```bash
cargo test --locked --offline -p hf-kernel-builder --bin kernel-builder --test tvm_ffi_dependencies
cargo test --locked --offline -p kernels-common --lib
python -B -c 'import kernels, kernels._rust; print(kernels.__file__, kernels._rust.__file__)'
cases=(kernels/tests/test_{archs,validate,cli_variants,variants,data_kernel_lock,data_config,data_metadata,data_version,data_digest,cli_benchmark}.py)
if test -f kernels/tests/test_cli_benchmark_hub.py; then
  cases+=(kernels/tests/test_cli_benchmark_hub.py)
fi
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" python -B -m pytest -q "${cases[@]}" -k 'not test_get_variants'
python -B "$KREW_REPO/docs/check_hf_bitwise.py"
python -B "$KREW_REPO/docs/check_hf_bitwise.py" --cuda
```

공개 `kernels-community/relu`를 읽는 항목과 GPU 전용 항목은 따로 실행했다. 로컬 캐시의 영향을 피하려면 새 `HF_HOME`과 `KERNELS_CACHE`를 지정한다. 시험 환경은 AArch64, Python 3.12, Torch 2.14.1+cu130, `datasets` 5.2.0이다.

```bash
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python -B -m pytest -q kernels/tests/test_variants.py::test_get_variants
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python -B -m pytest -q -m cuda_only kernels/tests/test_{archs,cli_benchmark}.py
```

## CUDA Rust 상태 갱신을 추가한 패키지로 재검증

[DeltaNet 스캔 3개를 포함한 22개 워크로드](../reports/qwen4-gb10/delta-scan.md#hugging-face-cli에서-검증한-22개-워크로드)를 0.19.1, 원본 개발판 4bba8ae, 같은 개발판에 제안한 13개 패치를 적용한 환경에서 각각 실행했습니다. 이 패키지는 원본 CLI에서도 동작합니다. [검증 기록](../reports/qwen4-gb10/gb10-01/hf-delta-scan.json)은 해당 실험 커밋에 고정되어 있습니다.

```bash
python -BES docs/check_hf_scan.py --git
python -BES docs/test_hf_scan.py
```

## 두 출력을 내는 잔차 커널의 검증

[잔차 합산과 정규화 실험](../reports/qwen4-gb10/fused-residual.md)에는 HF 패키지의 기존 80개 항목과 새 잔차 3개가 포함된다. CLI에 반환할 텐서가 하나라서 설정 단계에 잔차와 정규화 결과를 모두 원시 비트로 비교하는 검사를 넣었다. 검증용 PyTorch 실행과 측정 대상의 CUDA Rust 실행은 구분한다. [공통 검사기](hf_cli_suite.py)는 기존 어텐션 스캔과 이번 잔차 실험의 워크로드 목록, 파라미터, 소스, 검증 상태, 실행 방식, 시간 표본 및 중앙값을 확인한다.

```bash
python -BES docs/check_hf_residual.py --git
python -BES docs/test_hf_residual.py
```

## 부호가 다른 0을 포함하는 희소 어텐션

GB10에서 가중치와 네트워크 없이 [부호 오류를 고친 결과](../reports/qwen4-gb10/sparse-values.md#모델-가중치-없이-hugging-face-cli로-확인하기)를 확인한다. [벤치마크](../kernels/gb10-qwen4-attention/benchmarks/benchmark.py)의 준비 단계에서 원소별 비트를 직접 비교하므로 정식판에서도 이 오류를 검출할 수 있다. 세 커널에서 같은 입력과 기준을 사용했는지 저장한 해시를 비교한다.

```bash
# GPU 없이 저장된 결과를 검사한다.
python3 -BES docs/check_hf_sparse.py --git
python3 -BES docs/test_hf_sparse.py

# GB10에서 로컬 패키지를 빌드한 뒤 실행한다.
HF_HUB_OFFLINE=1 kernels benchmark ./kernels/gb10-qwen4-attention/build \
    --iterations 25 --warmup 5 --json
```

측정한 패키지 소스는 [98e0698](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/98e0698ac6a34c6ae87d826637a9ea2f69cfca6d/kernels/gb10-qwen4-attention)이다. 정식판은 일반 실행이고 두 개발판의 새 항목은 CUDA Graph를 사용한다. 실행 방식과 무관하게 준비 단계의 검사는 일반 호출 한 번을 비교한다. [재생 시에만 발생하는 오류](hf-benchmark-replay.md)의 별도 검사가 필요한 이유다.

## BF16의 모든 표현을 사용하는 복원 벤치마크

[DeltaNet의 BF16 복원 실험](../reports/qwen4-gb10/compact-delta.md#가중치-없이-bf16-복원을-검사하는-hf-벤치마크)은 로컬 [어텐션 패키지](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/dc585f06aeb370531094799ddd27a51317e12454/kernels/gb10-qwen4-attention)에서 합성한 입력을 쓴다. `Qwen4DeltaRestore`는 별도의 정수 뷰로 NaN과 음의 0까지 비교한다. 다른 프로젝트에서 준비한 모델 파일이나 인증이 필요 없다. 위 벤치마크 명령과 같은 방식으로 실행한다. [CPU 검사](check_hf_restore.py)는 원래 65,536개 비트 패턴과 반복 블록을 다시 만들어 결과 파일을 검사한다.

## 가중치 없이 전문가 공유와 임계값 비교

[W3Routes 12개 항목](../reports/qwen4-gb10/w3-routes.md#hugging-face-cli에서-재현한-w3-투영)을 저비트 패키지에 추가했다. 입력 8·32개, 상향·하향 투영, 같은 전문가를 선택한 요청 수를 기록한다. 독립적으로 복원한 BF16 행렬곱의 비트를 대조한 뒤 기존 커널과 후보를 각각 실행한다. 개발 버전과 비트 검사 패치는 CUDA 그래프의 GPU 시간과 벽시계 시간을, 0.19.1은 즉시 실행 시간을 제공한다. [95개 항목의 결과](../reports/qwen4-gb10/gb10-01/hf-w3-routes.json)에서 세 CLI의 검증 상태와 소스 버전을 [다시 확인](check_hf_w3_routes.py)할 수 있다. 이 벤치마크를 실행하는 데 업스트림 변경이나 모델 가중치는 필요하지 않다.

[MixedExperts 12개 작업](../reports/qwen4-gb10/expert-widths.md#hugging-face-cli로-혼합-전문가-시험하기)은 W3와 P4를 128개씩 섞은 실제 모양의 전문가를 사용한다. 두 형식의 압축 결과를 따로 복원하고 BF16 비트를 대조한다. [세 CLI 환경에서 저비트 패키지 107개씩](../reports/qwen4-gb10/gb10-01/hf-mixed.json) 확인했다. 전체 모델과 가중치를 배포하지 않아도 실행할 수 있다.

[NestedExperts 6개 작업](../reports/qwen4-gb10/progressive.md#hugging-face-cli에서-앞쪽-비트만-읽는-투영-검증)은 같은 계층형 코드에서 앞쪽 2·3·4비트만 사용해 게이트와 상향, 하향 투영을 비교한다. [저비트 패키지 139개 작업](../reports/qwen4-gb10/gb10-01/hf-prefix.json)이 세 환경에서 각각 통과했고 [CPU 검산](check_hf_prefix.py)은 표본, 실행 방식, 버전과 소스 지문을 확인한다.

[부호 있는 INT8 어텐션 12개](../reports/qwen4-gb10/paired-panel.md#hugging-face-cli에서-두-채널이-같은-입력을-읽을-때)에서 합성 행렬과 29·32행 입력의 SHA-256을 고정했다. 같은 반 워프가 출력 하나 또는 두 개를 계산하는 구현을 별도로 실행했다. 패키지별 검사는 총 151개로 늘었다.

[BF16 피연산자를 직접 쓰는 여섯 가지 투영](../reports/qwen4-gb10/paired-panel.md#hugging-face-cli에서-입력-비트와-투영-방식-비교)을 추가했다. 각 CLI에서 157개가 모두 통과했고, 세 가지 구현이 같은 입력을 썼는지 여섯 개 SHA-256으로 대조했다.

[실제 투영의 극소수 반례](underflow/README.md)도 따로 확인했다. 출력 비트를 인위적으로 바꾸지 않고 939개 원소가 달라진 기존 커널을 찾아냈다. CLI 실행 12건 중 선택적 비트 검사를 켠 로컬 수정안에서만 해당 커널의 검증에 실패했고, 고친 커널은 모두 통과했다.

## 여러 요청의 MTP 투영을 한 번에 실행하기

[벤치마크](../kernels/gb10-binary-draft/benchmarks/benchmark.py) · [측정값](../reports/qwen4-gb10/gb10-01/hf-cohort.json) · [검산기](check_hf_cohort.py) · [사용법](../kernels/gb10-binary-draft/README.md#한-위치씩-4개와-8개-요청을-함께-투영하기)

Qwen4 MTP의 한 위치를 4개 또는 8개 요청에서 각각 계산한다. 큰 이득은 모든 요청이 같은 가중치를 읽는 Q와 O에서 나온다. **8개 요청의 O 투영은 개발판에서 57.72 → 7.98µs로 7.23배** 빨라졌다. 같은 초안 투영을 합친 수치다. 실제 생성에는 별도 목표 모델의 검증, 라우팅, 캐시 갱신도 들어간다.

`DraftCohort`는 W8A8 Q와 O, W4A8 전문가를 사용한다. 전문가 번호를 모두 다르게 주거나 8개를 모든 요청에서 재사용한다. 4개와 8개 요청, 각기 호출하거나 한 번에 호출하는 두 방식을 포함하면 총 24개 작업이다. 무작위 BF16 가중치와 활성값에 0, 음의 0, 일정한 구간도 넣는다. 128개 값마다 배율을 구하고, 반올림과 부분합 순서를 독립적인 PyTorch 코드로 재현했다. 요청별 호출 시간에는 출력을 한 텐서로 연결하는 `torch.cat`이 포함된다.

| 투영 | 요청 | 서로 다른 전문가 | 개발판 GPU µs | 배수 | 비트 검사판 GPU µs | 배수 |
|---|---:|---:|---:|---:|---:|---:|
| Q | 4 | – | 51.36 → 19.40 | 2.65배 | 50.84 → 20.44 | 2.49배 |
| Q | 8 | – | 96.88 → 17.96 | 5.40배 | 98.75 → 19.07 | 5.18배 |
| O | 4 | – | 29.27 → 9.04 | 3.24배 | 29.01 → 9.04 | 3.21배 |
| O | 8 | – | 57.72 → 7.98 | 7.23배 | 54.97 → 8.24 | 6.67배 |
| 게이트·상향 | 4 | 32 | 164.14 → 161.14 | 1.02배 | 165.68 → 151.80 | 1.09배 |
| 게이트·상향 | 8 | 64 | 338.88 → 319.75 | 1.06배 | 340.09 → 320.66 | 1.06배 |
| 게이트·상향 | 4 | 8 | 29.42 → 21.97 | 1.34배 | 29.72 → 21.95 | 1.35배 |
| 게이트·상향 | 8 | 8 | 56.40 → 40.78 | 1.38배 | 56.19 → 40.61 | 1.38배 |
| 하향 | 4 | 32 | 24.50 → 12.76 | 1.92배 | 26.14 → 13.16 | 1.99배 |
| 하향 | 8 | 64 | 163.91 → 145.85 | 1.12배 | 180.68 → 153.50 | 1.18배 |
| 하향 | 4 | 8 | 20.73 → 12.62 | 1.64배 | 20.73 → 12.44 | 1.67배 |
| 하향 | 8 | 8 | 40.28 → 22.09 | 1.82배 | 40.09 → 22.17 | 1.81배 |

[개발판](https://github.com/huggingface/kernels/commit/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b)과 [비트 검사판](hf-benchmark-bits.md)은 CUDA 그래프로 실행한다. 각 작업은 예열 5회, 측정 25회의 장치 시간 중앙값이다. 두 실행기와 0.19.1에서 각각 전체 48개 작업이 통과했다. 0.19.1은 즉시 실행하므로 표에서 제외했다. 서로 다른 전문가가 32개일 때 게이트·상향의 이득은 개발판에서 1.02배로 작다. 이 합성 입력만으로 실서비스에서 선택되는 전문가 분포나 처리량을 추정하지 않는다.

```bash
python -BES docs/test_hf_cohort.py
python -BES docs/check_hf_cohort.py --git
```

## 필요한 비교만 지정하는 HF CLI 실험

[선택 실행 제안서](hf-focus.md)와 [패치](benchmark-focus.diff)는 `--workload 클래스.이름`을 여러 번 받아 선택한 조합만 실행한다. 개발 중 입력 준비에 오래 걸리는 다른 커널을 건너뛰면서 패키지의 원래 입력과 참조 연산을 그대로 쓸 수 있다. [검토한 개발판](https://github.com/huggingface/kernels/tree/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b)의 깨끗한 복사본에 적용한다. `verify-suffix`의 수정이 들어 있으므로 두 패치를 중복으로 붙이지 않는다. 모든 스크립트를 임포트하므로 신뢰하는 저장소에서만 쓴다. Jobs 전달은 모의 클라이언트로 검사했다.

**같은 출력 투영에서 채널을 네 개씩 묶으면 GPU 시간이 10.38% 줄었다.** [32행 네 번과 128행 한 번의 비교](../reports/qwen4-gb10/paired-panel.md#128행을-네-번으로-나눌-때와-한-번에-읽을-때)에서는 출력 투영만 이득이 없었다. 이번에는 양쪽 모두 128행 한 번으로 고정했다. 5개 DeltaNet 상태 갱신과 3개 투영은 네 차례 모두 빨라졌고, 작은 전문가의 가중치를 스트리밍으로 읽는 4개 경우는 매번 느려졌다.

| 한 번에 바꾼 조건 | 입력 | GPU 시간 µs | 변화 |
|---|---|---:|---:|
| DeltaNet 16→4워프 | 2요청 × 19단계 | 208.96→185.02 | −11.46% |
| 같은 조건 | 8 × 19 | 1,378.51→1,250.05 | −9.32% |
| 같은 조건 | 8 × 48 | 2,643.89→2,294.69 | −13.21% |
| 같은 조건 | 5 × 15 | 470.65→416.38 | −11.53% |
| 같은 조건 | 8 × 63 | 3,415.52→2,876.74 | −15.77% |
| INT8 교차 배치→채널 네 개 | QKV·Z | 460.98→393.76 | −14.58% |
| 같은 조건 | Q | 294.55→243.38 | −17.37% |
| 같은 조건 | O | 147.23→131.95 | −10.38% |
| 일반→스트리밍 읽기 | 2.5비트 gate·up | 34.79→97.91 | +181.42% |
| 같은 조건 | 2.5비트 down | 14.97→46.81 | +212.68% |
| 같은 조건 | 3.5비트 gate·up | 114.67→136.69 | +19.21% |
| 같은 조건 | 3.5비트 down | 15.19→66.77 | +339.45% |

[원자료 96건](../reports/qwen4-gb10/gb10-01/hf-focus.json)에서 선택 패치만 쓴 A와 [비트 검사](hf-benchmark-bits.md)도 켠 B를 ABBA 순으로 실행했다. 각 구현은 5회 예열 후 10회 호출을 묶은 CUDA 그래프를 25회 측정했다. 호출당 장치 시간 중앙값을 구하고 네 실행의 중앙값을 냈다. CLI별 오버헤드는 비교하지 않는다. 합성 입력을 사용했고 전후로 입력 해시와 실행 조건을 맞췄다. 패키지에서 참조와 결과 비트를 검사한다. 두 CLI 시험은 GPU 세 건을 포함해 각각 76건과 78건을 통과했다. 전체 검증에는 선택자를 빼야 한다.

```bash
python -BES docs/check_hf_focus.py --git
python -BES docs/test_hf_focus.py
```

## GB10에서 같은 493개 작업을 세 실행기로 비교하기

DGX Spark 한 대에서 [KREW 빌드 3359d0d](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/3359d0df25ebad1c7b413d5c1a8a96fd6821502c/kernels)의 네 패키지를 시험했다. [기록 1,479건](../reports/qwen4-gb10/gb10-01/hf-release.json)은 HF 실행기와 연산의 호환성을 확인한다. 처리 속도를 비교하려면 예열과 반복 수를 늘린 [별도 측정 72개](../reports/qwen4-gb10/hf-graphs.md)를 본다. 생성 결과는 [전체 모델과 같은 입력으로 따로 확인했다](../reports/qwen4-gb10/spark-1024.md).

| 패키지 | 클래스 | 작업 | 개발판의 그래프 재실행 | 개발판의 일반 호출 |
|---|---:|---:|---:|---:|
| RMSNorm과 게이트 | 1 | 2 | 0 | 2 |
| 초안 생성 | 4 | 48 | 44 | 4 |
| QSA와 DeltaNet | 13 | 129 | 126 | 3 |
| 저비트·BF16 추론 | 29 | 314 | 293 | 21 |
| 합계 | 47 | 493 | 463 | 30 |

| 실행기 | 검증 통과 | 실행기가 기준 함수와 비교한 결과 |
|---|---:|---|
| 배포판 0.19.1 | 493/493 | 일반 호출의 출력, 기본 허용오차 |
| [개발판 8d5cd42](https://github.com/huggingface/kernels/tree/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b) | 493/493 | 일반 호출의 출력, 기본 허용오차. 그래프에서 측정한 작업도 검증은 일반 호출 때 한다. |
| 개발판에 로컬 수정 적용 | 493/493 | 모든 작업의 일반 호출을 비트로 대조하고, 그래프 사용 작업 463개는 마지막 재실행의 출력도 비트로 대조했다. |

배포판은 전체가 일반 호출이다. 개발판 두 종류의 그래프 사용 여부가 미리 고정한 작업 목록과 일치했다. 개발판의 작업 인자도 두 실행에서 같았다. 모든 클래스가 비트 검사를 요청했다. 이 설정은 로컬 수정판에서만 동작한다. 비교 대상은 각 작업이 반환한 텐서다. 모든 내부 임시 버퍼나 연산 중간의 모든 재실행을 검사하는 범위까지 확대해 해석할 수 없다. 양자화한 작업은 같은 양자화 가중치로 만든 기준과 비교한다.

수정판은 [비트 비교](benchmark-bitwise.diff), [비교 전 출력 보존](benchmark-snapshot-exact.diff), [마지막 그래프 출력](benchmark-replay.diff), [두 비교 규칙 연결](benchmark-replay-exact.diff) 순으로만 적용했다. 기본 실행기의 [덮어쓰기 문제](hf-benchmark-output.md)는 [별도의 최소 수정](benchmark-snapshot.diff)으로 먼저 논의할 수 있다. 선택 실행이나 작업명 변경 패치는 이 비교에 들어가지 않는다. 상위 저장소와 Hub에 변경을 게시하지 않았다.

[BF16 전문가 한 층의 입력 분포 재현](../reports/qwen4-gb10/hf-prefill.md#17번-층의-전문가-분포만-재현한-hf-벤치마크)은 같은 계산에서도 일부 길이만 그래프를 쓸 수 있는 경우다. 여섯 작업은 `Qwen4PrefillExperts`, 일반 호출 네 작업은 `Qwen4ExtendedExperts`로 나눴다. 기존 구현이 호스트 메모리를 복사하는 길이에서는 양쪽을 일반 호출로 측정했다.

### 같은 실행을 다시 해도 커널 순위가 같을까

[처음 기록](../reports/qwen4-gb10/gb10-01/hf-release.json)과 [독립 재실행](../reports/qwen4-gb10/gb10-01/hf-release-repeat.json)에서 **각각 1,479건이 통과**했다. 두 번째는 [공개 재현 도구](replay_hf_release.py)로 새 작업 디렉터리에서 실행했다. 두 기록의 빌드, 실행기, 작업 목록, 검증 상태, 실행 모드와 개발판의 인자 지문이 일치했다. 배포판과 수정 전 개발판의 허용오차 검사는 그대로다.

| 실행기와 비교한 시간 | 두 번째 / 첫 번째 중앙값 | 가운데 50% | 첫 측정의 ±5% 안에 든 작업 |
|---|---:|---:|---:|
| 0.19.1, 호스트에서 잰 시간 | 1.0000 | 0.9831~1.0195 | 372/493 |
| 개발판, GPU 시간 | 1.0019 | 0.9910~1.0194 | 379/493 |
| 로컬 비트 검사판, GPU 시간 | 1.0003 | 0.9859~1.0148 | 391/493 |

각 작업을 한 번 예열하고 세 번 측정했다. **작업별 평균 시간의 비율**을 구한 뒤 493개 비율의 중앙값과 사분위수를 냈다. 각 행은 같은 실행기의 두 측정을 비교한다. 비트 검사판의 중앙값은 1에 가깝지만 102개 작업은 두 측정 사이에 5%를 넘게 움직였다.

[기존 72개 비교](hf_graph_results.py)의 연산 쌍을 이 빌드에 그대로 적용했다. GPU 평균 시간이 더 짧은 쪽이 바뀐 경우는 수정 전 개발판 7쌍, 로컬 비트 검사판 1쌍이었다. 후자의 단일 행 INT8 출력 투영은 기존 시간 ÷ 후보 시간이 **1.079 → 0.903**이었다. 두 번의 측정만으로 실행기 차이가 순위 변화의 원인이라고 결론 내리지는 않는다. 배포판에는 GPU 시간 열이 없어 순위 비교에서 제외했다.

저장된 두 기록의 작업별 일치 여부와 순위가 바뀐 쌍은 GPU 없이 확인할 수 있다.

```bash
python3 -BES docs/check_hf_release.py --git \
  --repeat reports/qwen4-gb10/gb10-01/hf-release-repeat.json
```

### 검증 중 발견한 두 가지 문제

- 저비트 패키지의 그래프 목록 테스트에서 새로 추가한 78개 작업이 빠져 있었다. [정적 목록과 실제 등록 집합을 비교하는 테스트](../kernels/gb10-qwen4-lowbit/tests/test_hf_replay.py)가 실패했다. 293개 전체의 등록과 마지막 출력을 검사하고, 입력을 바꾼 뒤 재생하는 시험도 수행했다. 해당 빌드의 저비트 패키지 테스트 340개와 어텐션 테스트 123개가 통과했다. 별도 복사본의 HF 벤치마크 테스트는 CPU 38개와 CUDA 5개가 통과했다. 이때 `cuda_only` 표식 등록에 관한 경고가 4개 있었다.
- 개발판을 따로 풀어 실행한 첫 시도에서는 설치된 배포판의 버전 `0.19.1`이 결과에 기록됐다. 이 수정판 실행은 제외했다. 소스와 같은 버전의 패키지 메타데이터를 넣어 다시 실행했다. 이제 [재현 도구](replay_hf_release.py)는 측정 전 버전과 개발판의 코드 경로·해시를 검사한다. [버전이 틀린 환경의 회귀 테스트](test_replay_hf_release.py)는 GPU 없이 실행된다.

### 모델을 내려받지 않고 재현하기

측정 기록만 검사할 때는 전체 Git 이력과 Python 3.12 표준 라이브러리면 된다. `--git`은 측정한 커밋의 네 벤치마크 스크립트를 비교한다. `--checkout "$HF_SRC"`를 더하면 독립된 임시 폴더에서 HF 소스와 수정안의 해시도 확인한다.

```bash
python3 -BES docs/check_hf_release.py --git
python3 -BES docs/test_hf_release.py
python3 -BES docs/test_replay_hf_release.py
```

실측은 NVIDIA GB10, PyTorch `2.14.1+cu130`, CUDA 13.0, `kernels[benchmark]==0.19.1` 환경에서 했다. 별도로 `HF_SRC`는 위 HF 커밋이 들어 있는 Git 저장소, `HF_DEV`는 그 커밋으로 빌드한 로컬 개발판의 `kernels/_rust.abi3.so`와 `kernels-0.20.0.dev0.dist-info/METADATA`를 포함하는 디렉터리다. [빌드 안내](../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)에 따라 KREW 코드도 위 커밋의 깨끗한 사본에서 빌드한다. `KREW_KERNELS`는 이 사본의 `kernels` 폴더다. 빌드 절차는 Docker·Nix 의존성을 받을 수 있다. 아래의 재현 명령은 준비한 로컬 파일만 사용한다. 벤치마크는 Python 코드를 실행하므로 검토한 소스와 확장만 사용한다.

```bash
args=(--checkout "$HF_SRC" --development "$HF_DEV" --packages "$KREW_KERNELS")
python3 -BES docs/replay_hf_release.py "${args[@]}" --output ./preflight
python3 -BES docs/replay_hf_release.py "${args[@]}" --output ./gpu-run --execute
python3 -BES docs/check_hf_release.py --git --output ./gpu-run/release.json
```

첫 명령은 새로운 폴더에 작업 목록만 만든다. 두 번째도 새 폴더를 지정한다. `--package gb10-qwen4-attention`처럼 패키지를 하나 지정할 수 있다. 이 경우 네 패키지의 입력을 검사하고 해당 패키지만 GPU에서 실행하므로 전체 요약은 생성하지 않는다. 전체 실행에서는 각 작업을 1회 예열하고 3회 측정한다. 개발판의 표준 출력과 JSON Lines가 같은지 확인하고 결과 파일에서 검증 실패·누락·중복·그래프 해제·인자 변경을 검사한다. 각 실행기는 새 프로세스에서 로컬 사본을 읽는다.

### 72개 비교를 25회씩 재측정한 결과

**네 번 모두 같은 구현이 앞선 쌍은 72개 중 63개였다.** 후보 4승이 51개, 기존 구현 4승이 12개였다. 9개는 어느 한쪽을 고정해서 추천하기 어렵다. [첫 실험의 72개 비교](../reports/qwen4-gb10/hf-graphs.md)와 같은 연산 쌍을 [동일한 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/3359d0df25ebad1c7b413d5c1a8a96fd6821502c/kernels)에서 다시 실행했다.

[측정 기록](../reports/qwen4-gb10/gb10-01/hf-consistency.json) · [작업 목록과 짝 검사](check_hf_consistency.py) · [회귀 검사](test_hf_consistency.py)

어텐션 45개, 저비트 86개를 매번 같은 순서로 실행했다. 이 중 59쌍은 서로 다른 두 작업을 비교하고 13쌍은 같은 작업의 기준 함수와 비교한다. [작업 선택 패치](hf-focus.md)만 적용한 일반 비교와 [비트 비교](hf-benchmark-bits.md)를 추가한 실행기를 일반 A → 비트 A → 비트 B → 일반 B 순서로 썼다. 524건 모두 검증에 통과했고 262건은 비트 단위로 검사했다. CUDA 그래프 한 번에 연산 10회를 담았고 예열 5회 뒤 GPU 시간 표본을 각 25개씩 얻었다.

표의 배율은 기존 GPU 시간 ÷ 후보 GPU 시간이다. 1보다 크면 후보가 앞선다. 실행별로 25개의 산술평균을 낸다. 종합 배율의 분자와 분모는 각각 네 평균의 중앙값이다. 우세 횟수는 반올림하기 전의 시간을 비교했다. 두 번째 표는 3회씩 측정한 두 기록에서 순위가 뒤집힌 8쌍과, 이번 네 실행에서 우열이 일정하지 않았던 쌍을 합친 목록이다.

| 연산군 | 비교 쌍 | 후보 4승 | 기존 4승 | 그 밖의 결과 |
|---|---:|---:|---:|---:|
| WindowCommit | 4 | 4 | 0 | 0 |
| PromptMixer | 8 | 8 | 0 | 0 |
| DeltaDecay | 5 | 5 | 0 | 0 |
| PairedQSA | 8 | 5 | 3 | 0 |
| LinkedBF16 | 4 | 4 | 0 | 0 |
| SharedExpert | 6 | 6 | 0 | 0 |
| LeafDelta | 8 | 8 | 0 | 0 |
| NarrowINT8 | 24 | 6 | 9 | 9 |
| PLEPanel | 5 | 5 | 0 | 0 |
| 합계 | 72 | 51 | 12 | 9 |

| 후보 작업 | 짧은 측정에서 역전 | 일반 A | 비트 A | 비트 B | 일반 B | 종합 배율 | 후보 우세 |
|---|:---:|---:|---:|---:|---:|---:|---:|
| `NarrowINT8.joint1_narrow` | 있음 | 1.072 | 0.943 | 1.178 | 1.456 | 1.123 | 3/4 |
| `NarrowINT8.joint2_narrow` | 없음 | 0.769 | 0.978 | 1.035 | 1.025 | 0.920 | 2/4 |
| `NarrowINT8.joint3_narrow` | 있음 | 0.918 | 0.981 | 1.225 | 0.942 | 1.004 | 1/4 |
| `NarrowINT8.joint4_narrow` | 있음 | 1.151 | 0.960 | 1.156 | 0.993 | 1.135 | 2/4 |
| `NarrowINT8.joint5_narrow` | 있음 | 0.917 | 1.015 | 1.050 | 1.057 | 1.021 | 3/4 |
| `NarrowINT8.joint6_narrow` | 없음 | 1.001 | 0.910 | 1.074 | 0.988 | 0.979 | 2/4 |
| `NarrowINT8.joint7_narrow` | 있음 | 0.836 | 1.094 | 1.053 | 1.053 | 1.032 | 3/4 |
| `NarrowINT8.joint8_narrow` | 있음 | 0.886 | 1.026 | 1.142 | 1.092 | 1.043 | 3/4 |
| `NarrowINT8.output1_narrow` | 있음 | 0.905 | 1.060 | 0.833 | 0.812 | 0.836 | 1/4 |
| `PairedQSA.pair6144` | 있음 | 1.046 | 1.074 | 1.031 | 1.073 | 1.052 | 4/4 |

짧은 측정에서 뒤집힌 8쌍 중 1쌍만 이번 네 번의 승자가 같았다. 활성 키 6,144개의 쿼리 묶음은 193.45 → 183.89 µs로 네 번 모두 빨랐다. 반면 8,192개에서는 222.92 → 254.08 µs로 네 번 모두 느렸다. 순위가 바뀐 9쌍은 모두 짧은 INT8 행렬 곱에 몰렸다. 결합 투영 1~8행과 출력 투영 1행이다. 이 중 결합 투영 3행은 종합 배율이 1.004였지만 실제 우세는 1회뿐이다. 단일 행 출력 투영은 9.27 → 11.09 µs로 후보 쪽이 더 오래 걸렸다.

처리 순서, 캐시와 전력 상태가 결과에 미치는 영향을 따로 분리하지 않았다. 네 번의 측정은 통계적 유의성 검사로 볼 수 없고 비트 검사를 켰다는 사실만으로 순위가 바뀐 원인을 설명할 수도 없다. 3회씩 측정한 기록과 25회씩 측정한 기록은 실행기 구성과 전체 작업 수가 달라 분산을 직접 비교하지 않았다.

위 표는 모델을 실행하지 않고도 원시 표본에서 다시 만들 수 있다. 저장된 표를 검산하려면 `--table` 대신 `--check-doc`을 준다. 실제 CLI를 다시 돌릴 때는 [선택 실행 안내](hf-focus.md)를 따라 `--selectors attention` 또는 `--selectors lowbit`의 출력 한 줄마다 `--workload`를 붙인다. 작업마다 이미 검증한 매개변수와 벤치마크 소스 해시를 유지해야 한다.

```bash
python3 -BES docs/check_hf_consistency.py --git --table
python3 -BES docs/check_hf_consistency.py --selectors attention
python3 -BES docs/check_hf_consistency.py --selectors lowbit
python3 -BES docs/test_hf_consistency.py
```

## 기준 함수는 한 번만 확인하고 후보만 측정하기

**어텐션 8개를 네 번씩 재는 시간이 60분 17초에서 18분 21초로 줄었다.** [기준 실행 결과](../reports/qwen4-gb10/gb10-01/hf-grouped-prefill.json)와 [후속 실행](../reports/qwen4-gb10/gb10-01/hf-clock.json)에서 후보 커널의 기기 시간 중앙값은 비슷했다. 이득은 32개 측정의 소요 시간 **69.6% 절감**이다. 추론 속도 향상으로 집계하지 않았다.

[이슈 제안서와 실행법](verify-clock/README.md) · [독립 패치](benchmark-clock.diff) · [패치 조합 재현](check_hf_proposals.py) · [원자료 검산](verify-clock/check.py) · [오류 주입](verify-clock/test_checks.py)

`kernels benchmark`의 기본 동작은 `verify_…`가 반환하는 기준값과 비교한 뒤 해당 함수의 속도도 잰다. [로컬 패치](benchmark-clock.diff)의 `--no-reference-timing`을 쓸 때만 검증 한 번을 남기고 기준 함수의 캡처, 예열, 벽시계·장치 측정을 생략한다. 기준 시간과 속도 배수는 모두 `null`이다. 기준이 없는 행의 `verified`도 `null`로 남는다. 후보가 틀리면 실패하고 파일을 쓰지 않는다. 기존 `--baseline` 비교는 쓸 수 있다.

| Qwen4GroupedPrefill, 8개씩 | A 정순 | B 정순 | B 재실행 | A 재실행 | 합계 |
|---|---:|---:|---:|---:|---:|
| 기준 함수도 측정(초) | 907 | 903 | 904 | 903 | 3,617 |
| 후보만 측정(초) | 275 | 275 | 275 | 276 | 1,101 |

[동일한 빌드의 네 길이](../reports/qwen4-gb10/grouped-query.md#같은-마스크를-쓰는-한-층의-hf-벤치마크)에 `sparse`와 `grouped`를 썼다. A는 작업 선택, B는 비트 비교까지 활성화했다. ABBA를 먼저 기준 방식으로 한 뒤 다른 시간에 같은 순서로 후보만 측정했다. 각 묶음은 시작부터 다음 시작 또는 마지막 검산 완료까지의 UTC 초 단위 로그 차이다. 패키지 실행과 행 검산도 포함한다. 한 번에 10회씩 호출하는 CUDA 그래프를 예열 5회, 측정 25회 실행했다. 같은 위치의 두 실행을 짝지어 후보의 GPU 시간 중앙값끼리 나눴다. 32개 비율의 중앙값은 1.00387, 범위는 0.98198~1.01821이다. 신뢰구간이나 개별 추론 시간으로 쓸 수 없다.

### 기준 함수 때문에 후보까지 그래프 실행을 못 하는 경우

[전문가 작업 목록](verify-clock/benchmark.py)을 고정한 후 같은 후보를 CPU와 동기화하는 기준 함수로 검증했다. 기본 설정에서는 페이지 고정이 안 된 호스트 메모리와 CUDA 사이 복사가 그래프 캡처 중에 발생해 두 경로가 모두 즉시 실행으로 돌아갔다. 새 옵션을 주면 원래처럼 검증한 뒤 후보만 그래프로 측정할 수 있었다.

| 패치 조합 | 실행 방식 | 검증 함수 호출/작업 | 8,195토큰(기기 ms) | 16,676토큰(기기 ms) |
|---|---|---:|---:|---:|
| 시간 옵션만 | 기준도 측정 · 즉시 실행 | 16 | 11.355 | 18.595 |
| 시간 옵션만 | 후보만 측정 · CUDA 그래프 | 1 | 11.037 | 18.555 |
| 비트 검사 포함 | 기준도 측정 · 즉시 실행 | 16 | 11.384 | 18.517 |
| 비트 검사 포함 | 후보만 측정 · CUDA 그래프 | 1 | 11.165 | 18.606 |

실행 횟수는 `verify_…`의 파이썬 진입 횟수다. 입력 생성, 벤치마크 자체의 준비 단계 검증, 그래프 내부의 반복은 포함하지 않았다. GPU 5회 측정은 실행 모드의 재현을 위한 자료다. 표의 조건끼리 커널 속도의 우열을 판단하지 않는다. 개발판 소스에 배포 메타데이터가 없어 기존 설치 버전으로 표시된 전문가 실행은 제외했다. 소스와 개발판 메타데이터를 모두 맞춰 다시 실행한 기록만 사용했다.

[CPU 재현](verify-clock/probe.py)은 원본 1회와 수정 조합 4개에서 각각 3회씩 총 13개 CLI 프로세스다. 예열 1회, 측정 2회 기준으로 검증 호출은 4회에서 1회로 줄었다. 같은 조건의 오답도 1회 검사 후 실패했다. Jobs 전송 인자는 대역으로 검사했다. 실제 원격 작업은 요청하지 않았다.

```bash
python3 -BES docs/check_hf_proposals.py "$HF_KERNELS"
python3 -BES docs/verify-clock/check.py --git
python3 -BES docs/verify-clock/test_checks.py
```

## 시퀀스와 최종 상태를 함께 검사하기

DeltaNet은 이번에 내보낼 BF16 시퀀스와 다음 호출이 이어받을 FP32 상태를 반환한다. [원본 CLI](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/kernels/src/kernels/_internals/cli/benchmark.py#L509-L521)에 시퀀스만 내보내면 상태가 틀려도 통과한다. 두 텐서를 튜플로 내보내면 올바른 결과에도 타입 오류가 난다. **GB10에서 실제 스캔을 실행한 뒤 마지막 상태 원소만 바꿔 두 문제를 재현했다.**

| 반환 또는 결함 | 원본 CLI | 튜플과 허용오차 | 튜플과 비트 비교 |
|---|---|---|---|
| 상태에 1을 더하고 시퀀스만 노출 | 통과 | 통과 | 통과 |
| 두 출력 모두 정상, 1,025토큰 | 타입 오류 | 통과 | 통과 |
| 두 출력 모두 정상, 32,257토큰 | 미실행 | 통과 | 통과 |
| 상태에 1을 더함 | 미실행 | 검출 | 검출 |
| 기준 함수가 틀린 버퍼를 덮어씀 | 미실행 | 검출 | 검출 |
| 기준 함수가 상태를 생략함 | 미실행 | 검출 | 검출 |
| FP32 상태의 최하위 비트만 반전 | 미실행 | 통과 | 검출 |

[독립 패치](benchmark-tuple.diff)는 비어 있지 않은 1단계 튜플을 받아 순서대로 모양, 자료형, 장치, 값을 비교한다. [비트 비교용 변형](benchmark-tuple-exact.diff)은 [비트 검사 패치](benchmark-bitwise.diff) 위에 적용한다. 검증할 출력을 명시하는 것은 벤치마크 작성자의 몫이다. 두 버전 모두 기준 함수를 부르기 전에 후보 버퍼를 복제한다. 복제는 측정 밖에서 하며 32,257토큰 사례에서는 약 254MiB의 추가 공간을 쓴다. 매 추론마다 기준 계산을 추가하지 않는다.

[CPU 14건·GB10 16건의 CLI 결과](../reports/qwen4-gb10/gb10-01/hf-tuples.json)와 [영문 제안 및 실행 순서](verify-tuple/README.md)를 함께 제공한다. CPU에서는 음의 0을 정상적인 양의 0과 구별하는지도 확인했다. 개발판 테스트는 패치 조합별로 GB10에서 75·78·91·94개를 통과했다. 이들은 서로 겹치는 검사다. 외부 이슈나 PR은 게시하지 않았다.

## 검증할 위치 사이에 전문가가 겹치는 경우

**16개 위치가 같은 전문가 여덟 개를 고르면, 84개 표를 쓰는 CUDA Rust 구현은 투영과 활성화에 걸린 시간이 326.10 → 52.08µs로 줄었다.** 위치당 8개씩 모두 다른 전문가를 고르면 717.69 → 671.78µs였다. 31비트 경로에서는 겹침이 없는 2개 위치를 묶었을 때 오히려 67.35 → 94.03µs로 늘었다. 모든 폭에서 일괄적으로 묶을 근거는 없다.

[합성 입력을 만드는 코드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/224ac9add723f298bc13c59afe83866d692cbbf2/kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py)의 `Qwen4SignedVerifier`는 토큰마다 순서가 다른 전문가 8개를 지정한다. 인접 위치의 전문가가 8·4·0개 겹치도록 조절했다. 같은 전문가가 선택된 위치를 최대 8개까지 한 번에 처리한다. 작업 수는 전문가별로 선택 횟수를 8로 나눠 올림한 뒤 합한 값이다. 같은 전문가 8개를 16개 위치에서 쓰면 128개 슬롯을 16번에 나누어 처리한다.

| 위치 수 | 인접 위치와 겹친 수 | 묶은 작업 수 | 31비트 개별 → 묶음 µs | 배율 | 더 빠른 실행 | 표 84개 개별 → 묶음 µs | 배율 | 더 빠른 실행 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8 | 8 | 53.01 → 51.51 | 1.029× | 3/4 | 51.47 → 34.96 | 1.472× | 4/4 |
| 2 | 4 | 12 | 53.95 → 72.48 | 0.744× | 0/4 | 51.35 → 46.61 | 1.102× | 4/4 |
| 2 | 0 | 16 | 67.35 → 94.03 | 0.716× | 0/4 | 55.33 → 66.16 | 0.836× | 0/4 |
| 8 | 8 | 8 | 172.45 → 51.54 | 3.346× | 4/4 | 170.61 → 35.04 | 4.869× | 4/4 |
| 8 | 4 | 36 | 277.22 → 198.66 | 1.395× | 4/4 | 246.39 → 132.35 | 1.862× | 4/4 |
| 8 | 0 | 64 | 469.03 → 417.83 | 1.123× | 4/4 | 370.99 → 273.48 | 1.357× | 4/4 |
| 16 | 8 | 16 | 332.10 → 57.91 | 5.735× | 4/4 | 326.10 → 52.08 | 6.261× | 4/4 |
| 16 | 4 | 68 | 515.26 → 457.65 | 1.126× | 4/4 | 443.35 → 306.35 | 1.447× | 4/4 |
| 16 | 0 | 128 | 929.74 → 937.30 | 0.992× | 0/4 | 717.69 → 671.78 | 1.068× | 4/4 |

개별 경로와 묶음 경로는 같은 기호·표 번호·활성값·전문가 순서를 사용한다. 입력 재배치, 게이트·상향 투영, SiLU 곱, 하향 투영을 포함한다. 두 구현은 라우터 가중치를 곱해 합치기 전의 `위치 수 × 8 × 2,048` BF16 값을 슬롯 순서로 돌려준다. [31비트 패리티와 84개 표](../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/signed_tables.py)는 서로 다른 양자화 모델이므로 각자 독립적으로 검증했다. 기준은 표에서 가중치를 복원하고 PyTorch `bmm`과 `silu`로 계산한다. 모델 파일을 내려받지 않아도 된다.

[원자료 144건](../reports/qwen4-gb10/gb10-01/hf-signed-verifier.json)의 18쌍 모두에서 입력과 기준 출력의 지문을 맞췄다. 설정 단계에서 두 구현의 전체 출력을 독립 기준과 비트 단위로 대조했다. [작업 선택](hf-focus.md)만 적용한 CLI와 [비트 검사](hf-benchmark-bits.md)도 적용한 CLI를 A·B·B·A 순으로 돌렸다. 각 실행에서 예열 5회, 한 번에 10회 호출을 담은 CUDA 그래프 25회로 호출당 GPU 시간의 **평균**을 구했다. 표는 네 평균의 중앙값이다. 배율은 개별과 묶음 열의 중앙값 비율이고, 더 빠른 실행은 같은 프로세스 안에서 묶음이 앞선 횟수다. 기준값 대조는 후보 시간 밖에서 한다. 이 수치에는 전체 모델의 입력 처리나 토큰 생성 시간이 들어가지 않는다.

```bash
python -BES docs/check_hf_signed_verifier.py --git
python -BES docs/test_hf_signed_verifier.py
```

작업을 재실행하려면 위의 로컬 CLI 패치를 적용하고 [해당 커널 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/224ac9add723f298bc13c59afe83866d692cbbf2/kernels/gb10-qwen4-lowbit)를 준비한 후 다음과 같이 실행한다.

```bash
filters=()
for job in Qwen4SignedVerifier.{sign31,walsh84}_n{2,8,16}_s{0,4,8}_{separate,group}; do
  filters+=(--workload "$job")
done
kernels benchmark ./kernels/gb10-qwen4-lowbit/build \
  --warmup 5 --iterations 25 --json "${filters[@]}"
```

## 128개 위치에서 전체 어휘를 계산하는 비용

**출력층을 한 번 복원해 970MiB를 더 유지할 수 있다면 W4의 GPU 시간은 25.81%, 무손실 BF16은 17.69% 줄었다.** 두 입력은 서로 다른 가중치다. 한 행 안에서만 압축된 출력층과 미리 복원한 출력층의 결과 비트를 비교했다. W4는 출력층의 저장 형식이다. W3 전문가와 함께 쓸 수 있다.

| 출력층 | 매번 압축 해제 ms | 미리 복원 ms | 시간 비율 (전 / 후) | 네 실행의 시간 비율 |
|---|---:|---:|---:|---|
| W4 | 9.9564 | 7.3869 | 1.348× | 1.365 · 1.346 · 1.348 · 1.346 |
| 무손실 BF16 | 8.9709 | 7.3837 | 1.215× | 1.201 · 1.214 · 1.216 · 1.217 |

[측정 코드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/21517e33100dcafdff125e501de0bc39569875b1/kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py)의 `Qwen4VocabPanel`은 시드 741로 합성한 128 × 2,048 입력과 248,320 × 2,048 가중치를 사용한다. W4의 정수 코드·배율·편향과 무손실 BF16의 원본 행을 따로 만든다. 입력에 양과 음의 0, 크기가 다른 값들을 넣었다. 무손실 경로는 압축으로 보존하기 힘든 지수 조합을 넣어 원본 행을 따로 읽는 경우도 검사한다.

각 설정을 준비할 때 PyTorch `F.linear`를 한 행씩 128회 호출한다. 두 구현은 어휘 전체에 걸쳐 **31,784,960개 BF16 출력**을 만든다. 호출 결과의 비트를 독립 기준 및 다른 배치 방식과 대조했다. 두 후보를 같은 프로세스에서 바꿔 실행할 수 있도록 양쪽 모두 복원 가중치를 보유한다. 미리 복원한 경우에는 실제로 이 버퍼를 읽으며 입력을 16개씩 나누고 다시 합치는 시간도 포함한다. 970MiB는 가중치 508,559,360개를 BF16으로 저장하는 데 드는 양이다. 초기 복원과 기준 계산은 후보 시간에 포함되지 않는다.

[원자료 16건](../reports/qwen4-gb10/gb10-01/hf-vocab-panel.json)의 통계량은 앞의 전문가 비교와 동일하게 25개 장치 시간 평균을 실행별로 구한 뒤 네 번의 중앙값을 냈다. 각 후보는 다섯 번 예열했고 CUDA 그래프당 열 번 호출했다. 모델의 라우팅, 어휘 중 다음 토큰을 고르는 과정, 프롬프트 처리와 캐시 갱신은 측정하지 않았다. 따라서 이 표의 개선율만으로 실제 대화의 속도 개선율을 추정하기 어렵다.

```bash
python -BES docs/check_hf_vocab_panel.py --git
python -BES docs/test_hf_vocab_panel.py
```

위의 로컬 CLI 패치와 [측정한 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/21517e33100dcafdff125e501de0bc39569875b1/kernels/gb10-qwen4-lowbit)로 네 가지 작업만 실행한다.

```bash
filters=()
for job in Qwen4VocabPanel.{w4,lossless}_{packed,prepared}; do
  filters+=(--workload "$job")
done
kernels benchmark ./kernels/gb10-qwen4-lowbit/build \
  --warmup 5 --iterations 25 --json "${filters[@]}"
```

## 128행 단위 배율이 있을 때 전문가를 묶을 조건

**두 위치의 전문가가 절반만 겹치면 개별 실행이 36.00µs, 묶음 실행이 47.63µs였다.** 같은 절반 겹침에서도 8개 위치를 모으면 227.28 → 131.09µs로 역전됐다. 16개 위치가 똑같은 전문가 8개를 선택했을 때는 묶음 실행이 4.28배 빨랐다.

[`Qwen4SignedVerifier.stripe84` 입력 생성](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/c305ea2f5a3f542de8294c9ce1b2285ee7922158/kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py) · [GPU 시간 72건](../reports/qwen4-gb10/gb10-01/hf-stripe-verifier.json) · [검산 코드](check_hf_stripe_verifier.py) · [전체 40층 검사](../reports/qwen4-gb10/radix84.md#40층의-모든-전문가-투영-검사)

| 위치 수 | 인접 위치와 겹친 전문가 수 | 묶은 작업 수 | 개별 µs | 묶음 µs | 처리량 배율 | 묶음이 빠른 횟수 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8 | 8 | 35.58 | 34.20 | 1.040× | 4/4 |
| 2 | 4 | 12 | 36.00 | 47.63 | 0.756× | 0/4 |
| 2 | 0 | 16 | 35.93 | 69.91 | 0.514× | 0/4 |
| 8 | 8 | 8 | 111.98 | 34.64 | 3.233× | 4/4 |
| 8 | 4 | 36 | 227.28 | 131.09 | 1.734× | 4/4 |
| 8 | 0 | 64 | 347.66 | 261.33 | 1.330× | 4/4 |
| 16 | 8 | 16 | 211.52 | 49.42 | 4.280× | 4/4 |
| 16 | 4 | 68 | 423.03 | 308.42 | 1.372× | 4/4 |
| 16 | 0 | 128 | 713.71 | 656.24 | 1.088× | 4/4 |

기존 `walsh84`의 합성 입력, 기호와 전문가 순서를 그대로 사용했다. 상향·하향 표의 128행마다 배율을 추가했다. 두 투영에서 각각 `i`를 0부터 시작해 `(131 × i + 19741 + 행 수 / 128) mod 256`으로 모든 배율을 검사했다. [검산기](check_hf_stripe_verifier.py)는 기존 입력 지문에 이 바이트열의 SHA-256을 더해 새 지문을 검증한다. 기호를 같게 해도 가중치 값이 달라지므로 기존 `walsh84`와 새 표의 답을 직접 비교하지 않는다.

각 구현의 기준값은 압축 기호를 복원한 뒤 FP32로 배율을 곱하고 BF16으로 반올림해 만들었다. PyTorch `bmm`, SiLU와 곱셈, 하향 투영까지 거친 `위치 수 × 8 × 2048`개 BF16 원소를 슬롯 순서로 모두 대조했다. 두 경로 모두 기준과 비트가 일치했고, 준비 단계에서 호출한 커널 목록도 검사했다. 묶음 실행에는 전문가별 작업을 구성하고 입력을 모으는 GPU 연산이 포함된다. 두 경로 모두 라우터의 전문가 선택과 최종 가중합은 제외했다.

[작업 선택](hf-focus.md)을 적용한 CLI와 여기에 [비트 검사](hf-benchmark-bits.md)를 추가한 CLI를 A·B·B·A 순서로 실행했다. 실행마다 예열 5회 후 10회 호출을 묶은 CUDA 그래프를 25회 측정했다. 표는 네 실행의 호출당 GPU 평균 시간의 중앙값이다. 처리량 배율은 개별 시간의 중앙값을 묶음 시간의 중앙값으로 나눴다. 이 수치는 라우팅을 미리 아는 합성 입력에 대한 결과다. 실제 생성에서 겹침에 따라 경로를 자동으로 바꾸려면 매 단계에서 겹침을 판별하는 비용도 측정해야 한다.

```bash
python -BES docs/check_hf_stripe_verifier.py --git
python -BES docs/test_hf_stripe_verifier.py

# 위 리비전의 빌드와 로컬 패치를 적용한 CLI에서 재측정
filters=()
for job in Qwen4SignedVerifier.stripe84_n{2,8,16}_s{0,4,8}_{separate,group}; do
  filters+=(--workload "$job")
done
kernels benchmark ./kernels/gb10-qwen4-lowbit/build \
  --warmup 5 --iterations 25 --json "${filters[@]}"
```

## 앞뒤 두 표를 쓰는 전문가의 개별 실행과 묶음 실행

**16개 위치가 같은 8개 전문가를 쓰면 묶음 실행이 233.76→52.25µs로 4.47배 빨랐다.** 한 묶음이 처리할 수 있는 위치는 최대 8개라 이 경우 작업이 16개 생긴다. 반대로 두 위치에서 전문가가 겹치지 않으면 39.89→67.64µs로 느려졌다. 16개 위치가 전혀 겹치지 않을 때는 4회 중 한 번은 개별 실행이 빠르고 전체 배율도 1.019배에 그쳤다. 실시간으로 겹침을 검사해 경로를 고르는 비용은 포함하지 않았다.

[`Qwen4SignedVerifier.dual84` 입력 생성](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/0c0dcd493a4a6bf9a608f6079e85e2d6fd38694a/kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py) · [HF CLI 결과 72건](../reports/qwen4-gb10/gb10-01/hf-dual-verifier.json) · [검산 코드](check_hf_dual_verifier.py) · [40층의 두 복원표](../reports/qwen4-gb10/radix84.md#두-복원표로-40층의-모든-전문가를-검사한-결과)

| 위치 수 | 인접 위치와 겹친 전문가 수 | 묶은 작업 수 | 개별 µs | 묶음 µs | 처리량 배율 | 묶음이 빠른 횟수 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8 | 8 | 39.09 | 34.56 | 1.131× | 4/4 |
| 2 | 4 | 12 | 39.48 | 47.80 | 0.826× | 0/4 |
| 2 | 0 | 16 | 39.89 | 67.64 | 0.590× | 0/4 |
| 8 | 8 | 8 | 123.04 | 35.51 | 3.465× | 4/4 |
| 8 | 4 | 36 | 208.90 | 131.39 | 1.590× | 4/4 |
| 8 | 0 | 64 | 356.47 | 271.54 | 1.313× | 4/4 |
| 16 | 8 | 16 | 233.76 | 52.25 | 4.474× | 4/4 |
| 16 | 4 | 68 | 386.01 | 306.94 | 1.258× | 4/4 |
| 16 | 0 | 128 | 684.51 | 671.93 | 1.019× | 3/4 |

[직전 실험](#128행-단위-배율이-있을-때-전문가를-묶을-조건)과 활성값, 전문가 번호, 기호와 배율을 고정했다. 첫 표는 기존 왈시 복원값을 그대로 쓰고, 뒤쪽 네 자리에는 다음 번호 쌍의 값을 썼다. 이 입력은 원본 가중치 없이 양쪽 표를 모두 실행하는 용도다. 실제 모델에서 학습한 표와 구별한다.

처음에는 128행으로 채운 표 전체를 회전시켜 42번째 쌍에서 패딩을 읽었다. [입력 생성 검사](../kernels/gb10-qwen4-lowbit/tests/test_hf_replay.py) 18개가 실패했다. 유효한 84행만 회전시키고 패딩은 제자리에 뒀다. 수정 후 관련 테스트 60개가 통과했다. [검산기](check_hf_dual_verifier.py)는 별도로 읽은 42쌍을 한 칸 순환시키고, 원본 입력·배율·두 복원표의 지문으로 측정 당시의 입력 지문을 다시 만든다.

BF16으로 직접 복원하는 기준 함수는 뒤쪽 네 자리의 기호에 4를 더해 두 번째 표를 선택한다. GPU의 `PRMT`나 타일 재배치를 거치지 않는다. 9개 입력마다 개별·묶음 두 방식의 최종 BF16 결과가 기준과 비트 단위로 일치했다. 위와 같이 [작업 선택](hf-focus.md) → [비트 비교 추가](hf-benchmark-bits.md) → 비트 비교 추가 → 작업 선택 순으로 측정했다. 5회 예열하고 10회 재생한 시간을 25번 쟀다. 표에는 네 프로세스의 호출당 평균 GPU 시간에서 중앙값을 취했다. 두 방식의 배율은 두 중앙값의 비다. GPU에서 전문가별로 작업을 구성하는 시간은 묶음 실행에 포함했다. 라우터와 마지막 가중합, 전체 모델의 생성 시간은 제외했다.

```bash
python -BES docs/check_hf_dual_verifier.py --git
python -BES docs/test_hf_dual_verifier.py

# 위 리비전의 빌드와 로컬 패치를 적용한 CLI에서 재측정
filters=()
for job in Qwen4SignedVerifier.dual84_n{2,8,16}_s{0,4,8}_{separate,group}; do
  filters+=(--workload "$job")
done
kernels benchmark ./kernels/gb10-qwen4-lowbit/build \
  --warmup 5 --iterations 25 --json "${filters[@]}"
```

## 같은 전문가를 계속 쓸 때의 인덱스 계산

**같은 8개 전문가만 반복하면 인덱스를 따로 쓰는 방식이 기존 `quint84`보다 13.80% 빨랐다.** 서로 다른 전문가를 한 번씩 쓰면서 256개 전부를 순회하면 같은 변경으로 처리량이 7.15% 낮아졌다. 앞의 [실제 40개 층 실험](../reports/qwen4-gb10/radix84.md#84로-나누는-계산을-줄이면)에서는 매 4회 또는 매회 다른 전문가 집합으로 넘어갔다. 계속 같은 8개만 반복하는 조건의 결과를 전체 모델에 적용하지 않았다.

[벤치마크 코드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/5aa8815be0d89388412197d15a84a1977196f806/kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py) · [측정 32건](../reports/qwen4-gb10/gb10-01/hf-quint-digits.json) · [검산](check_hf_quint_digits.py)

| 그래프에서 한 번에 재생하는 작업 | dual84 | quint84 | 직접 인덱스 | 직접 인덱스와 곱셈 |
|---|---:|---:|---:|---:|
| 1회, 같은 전문가 8개 반복 | 39.07 | 39.22 | 34.46 | 35.70 |
| 32회, 8개씩 교체해 총 256개 | 68.46 | 56.75 | 61.12 | 64.31 |

단위는 위치 하나당 µs다. 합성 BF16 입력에서 상향 투영, 활성화, 하향 투영을 실행했다. 32회 조건에는 결과를 한 텐서로 이어 붙이는 시간도 포함된다. 행 사이의 시간 차이는 순전히 캐시 효과로 분리할 수 없다. 각 행에서 네 구현이 같은 가중치, 입력, 전문가 ID와 기준 출력을 썼는지 확인했다. HF CLI에서 연속한 8개 출력 벡터의 모든 BF16 비트를 검사했다. 실제 라우팅과 전체 모델의 시간은 제외했다.

- 개별 작업 선택 패치와 비트 검증 패치를 적용한 두 로컬 CLI를 순서를 뒤집어 4회 실행했다. 각 프로세스에서 5회 예열 뒤 그래프를 10회 재생한 시간을 25번 쟀다. 그래프당 위치 수로 나눠 프로세스별 평균을 구하고 네 평균의 중앙값을 표에 썼다.
- 직접 인덱스는 첫 조건 4/4회, 둘째 조건 0/4회에서 기존 `quint84`를 앞섰다. 여기에 곱셈 치환만 추가하면 직접 인덱스 대비 각각 −3.48%, −4.96%였고 8회 모두 느렸다.
- 256개를 순회했을 때 기존 `quint84`는 `dual84`보다 20.65% 빨랐다. 같은 전문가 8개를 반복하는 1회 조건에서는 −0.39%였다. 이번 결과만으로 매 호출마다 두 경로를 바꾸는 정책을 권장하지 않는다.

```bash
python3 -BES docs/check_hf_quint_digits.py --git
python3 -BES docs/test_hf_quint_digits.py

# 위 커밋의 빌드와 패치를 적용한 로컬 CLI를 사용한다.
filters=()
for n in 1 32; do
  filters+=(--workload "Qwen4SignedVerifier.dual84_n${n}_s8_token")
  for mode in token digits mul; do
    filters+=(--workload "Qwen4SignedVerifier.quint84_n${n}_s8_${mode}")
  done
done
kernels benchmark ./kernels/gb10-qwen4-lowbit/build \
  --warmup 5 --iterations 25 --json "${filters[@]}"
```

## 길이가 다른 요청에서 첫 상태의 곱셈 줄이기

**한국어·공개 질문을 섞은 8건과 같은 길이에서, 요청별 계산이 2,468.57µs, 묶음 계산이 1,178.60µs, 첫 상태의 두 투영까지 생략한 경우가 1,137.93µs였다.** 첫 상태를 이용한 추가 개선은 3.57%다. 아래는 한 층에서 합성곱을 마친 이후의 합성 입력을 사용한 CUDA 그래프 측정이다. [전체 모델 측정](../reports/qwen4-gb10/community.md#길이가-다른-8개-요청의-입력-처리)에는 이 마지막 생략을 적용하지 않았다.

[벤치마크](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/abdf64f1bb30d0483162b1b70f89a85d7a5788dd/kernels/gb10-qwen4-attention/benchmarks/benchmark.py) · [유한성 검사와 예외 값](../kernels/gb10-qwen4-attention/PREFILL.md#처음에-상태가-0인-경우) · [원자료 60건](../reports/qwen4-gb10/gb10-01/hf-ragged-delta.json) · [재계산](check_hf_ragged_delta.py)

| 입력 구성 | 요청별 µs | 묶음 µs | 묶음과 첫 상태 최적화 µs | 묶음 대비 처리량 | 요청별 대비 처리량 |
|---|---:|---:|---:|---:|---:|
| 앞 4건 | 1,434.04 | 635.80 | 613.23 | +3.68% | 2.34배 |
| 혼합 8건 | 2,468.57 | 1,178.60 | 1,137.93 | +3.57% | 2.17배 |
| 한 조각씩 8건 | 1,761.73 | 872.42 | 841.51 | +3.67% | 2.09배 |
| 두 조각씩 8건 | 3,294.64 | 1,544.90 | 1,500.24 | +2.98% | 2.20배 |
| 혼합 16건 | 5,063.01 | 2,576.89 | 2,515.46 | +2.44% | 2.01배 |

각 입력에서 원본과 기준 출력의 SHA-256을 고정했다. 기준은 요청마다 `_chunk`를 독립적으로 실행한 결과다. 패딩을 제외한 BF16 출력을 FP32로 펼쳐 요청마다 32×128×128개의 최종 FP32 상태와 이어 붙이는 시간까지 포함했다. 혼합 8건은 한 번에 6,180,864개 값을 비교한다. 커널 시험에서도 출력과 상태를 각각 원래 형식으로 대조했다. 메모리·초기화·동기화·경쟁 상태 검사는 혼합 사례 1개에서 오류가 없었다.

패치한 두 CLI로 `focus-a → bits-a → bits-b → focus-b` 순서의 새 프로세스 네 개를 사용했다. 5회 예열한 다음 10회 호출을 담은 그래프를 25회 측정했다. 표는 호출당 시간의 프로세스별 평균 네 개의 중앙값이다. 묶음 처리와 첫 상태 최적화는 각각 5가지 입력 구성과 4회 실행의 20쌍 모두에서 그 직전 방식보다 빨랐다. 그래프 안의 작업 순서는 고정돼 있다. 16건은 커널 시험용이며 공개 생성 도구의 8슬롯을 확장하지 않는다.

```bash
python3 -BES docs/check_hf_ragged_delta.py --git
python3 -BES docs/test_hf_ragged_delta.py

# 같은 커밋의 빌드와 이 문서의 로컬 CLI 패치를 사용한다.
filters=()
for shape in front4 mixed8 one8 two8 mixed16; do
  for mode in serial rows start; do
    filters+=(--workload "Qwen4RaggedDelta.${mode}_${shape}")
  done
done
kernels benchmark ./kernels/gb10-qwen4-attention/build \
  --warmup 5 --iterations 25 --json "${filters[@]}"
```
