# GB10용 CUDA Rust 초안 검색

[실행 계약](CARD.md) · [Rust 소스](src/device.rs) · [Python 호출부](torch-ext/gb10_binary_draft/dispatch.py) · [독립 검사](tests/oracle.py) · [빌더 설정 재현](../../docs/hf-kernel-builder-archs.md)

Qwen 4의 출력층은 248,320행 × 2,048열이다. 다음 단어를 예측할 때 읽을 데이터를 줄이기 위해 초안의 어휘 검색에만 **가중치 한 개당 부호 1비트**를 쓴다. 모든 행을 읽고 후보를 좁힌 뒤 목표 모델이 제안한 각 토큰을 검증한다. 이 점수 자체로 정답을 확정하거나 원본 로짓으로 노출하면 안 된다.

## 저장 형식과 계산 순서

- 128개 또는 256개 열마다 가중치 절댓값의 평균을 FP32로 보관한다. 음수는 0, 나머지는 1로 부호를 표시한다. 보정 입력과 학습 데이터는 필요 없다. 그룹이 256일 때 부호는 63,569,920바이트, 크기는 7,946,240바이트로 합계 71,516,160바이트다. 이때 평균은 **1.125비트**다. 그룹 128은 1.25비트다. 초안과 목표 모델 전체의 비트 수는 별도로 계산한다.
- 입력을 그룹마다 최대 절댓값에 따라 부호 있는 8비트 정수로 반올림한다. 스케일의 최솟값은 `1e-12`다. 정확히 중간이면 0에서 먼 쪽으로 반올림한다. 이 작업과 그룹별 합은 한 워프에서 처리한다.
- 스케일은 FP32로 반올림한 `1/127`을 최대 절댓값에 곱해 만든다. CUDA의 PyTorch에서 텐서를 파이썬 상수 127로 나누는 기준식과 순서를 맞췄다. 최대값 9와 입력 4.5에서 직접 나누면 정수 코드 63, 이 방식으로 계산하면 64가 된다. [회귀 테스트](tests/test_rank.py)는 양쪽 부호와 두 그룹 폭을 모두 검사한다.
- 각 레인은 한 번 읽은 32비트 단어에서 두 번의 정수 텐서 코어 연산에 쓸 피연산자를 꺼낸다. 정수 입력 `a`와 부호 비트 `b`의 내적은 `2 Σ(ab) − Σa`로 계산한다. 두 번째 합은 모든 출력 행이 공유한다. 그룹의 정수합 절댓값은 최대 32,512다. 두 FP32 스케일을 먼저 곱하고 정수합을 곱한 뒤 열 순서대로 그룹 결과를 더한다. 마지막에 BF16으로 반올림한다.
- 이 커널의 비트 비교 기준은 **같은 W1A8 계산**이다. 원본 BF16 프로젝션과의 차이는 초안 품질에 영향을 줄 수 있다. 전체 모델에서는 초안을 수락하거나 기각하는 검증기가 별도로 정답을 정한다.

## 빌드

Linux aarch64, NVIDIA GB10(SM 12.1), CUDA 13.0, PyTorch 2.14.1+cu130, `cuda-bindings` 13.5.1, `kernels` 0.19.1에서 확인한다. [Rust의 NVPTX 대상](https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html)으로 디바이스 코드를 직접 컴파일한다. Rust 호스트 라이브러리나 C++ 확장을 빌드할 필요가 없다. Rust 도구 설치에는 네트워크가 필요하며 HF 패키지 구성에는 Docker를 사용한다. 다음 명령은 이 디렉터리에서 실행한다.

```bash
rustup toolchain install nightly-2026-12-15 --profile minimal \
    --component rust-src --component llvm-tools --component llvm-bitcode-linker
export RUSTUP_TOOLCHAIN=nightly-2026-12-15
bash build.sh
git diff --exit-code -- torch-ext/gb10_binary_draft/device.ptx
kernels describe-api ./build/torch-cuda --json
python -m pytest -q tests
kernels benchmark ./build --iterations 25 --warmup 5
```

`compile.sh`는 rustc 리비전을 확인하고 `core`까지 `sm_121` 대상으로 다시 빌드한다. 패키지에 포함하는 PTX 9.0은 텍스트 형식이다. 컴파일러 출력과 대조할 수 있도록 같은 버전의 PTX를 저장한다. `ptxas`로 조립이 가능한지 검사한 뒤 Hugging Face `kernel-builder`가 PTX와 Python 코드를 패키지에 담고 해시를 기록한다. 실제 실행 시 CUDA 드라이버가 PTX를 로드한다. 첫 로드, 가중치 변환과 CUDA 그래프 캡처는 한 번만 수행한다. 측정 시간을 비교할 때에는 이 비용을 분리한다.

## 패키지에서 함수를 찾는 방법

[`kernels describe-api`](https://github.com/huggingface/kernels/blob/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f/docs/source/cli-describe-api.md)는 빌드 때 만든 `symbols.json`에서 공개 함수와 `layers` 모듈에 등록한 클래스를 조회한다. 출력층의 가중치를 미리 준비해야 하므로 기존 레이어에 `forward`를 덮어씌우는 방식으로 사용하지 않는다. 준비 함수 `prepare_binary_draft(weight, *, group=256)`를 한 번 호출하고 반환한 검색기를 재사용한다. 기존 `BinaryDraft` 생성자도 유지한다. [API 검사](tests/test_api.py)는 빌드 결과에 실제 사용법과 인자가 있는지 확인한다.

## 개별 사용

```python
from pathlib import Path

import torch
from kernels import get_local_kernel

api = get_local_kernel(Path("build"))
with torch.inference_mode():
    w = torch.randn(248320, 2048, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, 2048, device=w.device, dtype=w.dtype)
    search = api.prepare_binary_draft(w, group=256)
    proposed = search.project(x).topk(128).indices
```

입력은 마지막 차원이 2,048인 연속 BF16 텐서로 1~8행까지 지원한다. 출력은 `[입력 행 수, 어휘 수]`다. 유한한 가중치와 활성값을 사용하고 가중치 절댓값은 65,536 이하, 입력 절댓값은 2³² 이하로 한정한다. 가중치는 준비할 때 검사한다. 입력 범위는 호출자가 지킨다. 투영마다 동기화를 유발하는 검사나 PyTorch 기준값 계산은 하지 않는다. 준비한 부호와 스케일, 디바이스와 CUDA 컨텍스트를 변경하면 안 된다. 그래프 캡처 전에 검색기를 만들고 사용 중인 그래프와 입력·출력을 함께 유지한다.

HF의 개별 벤치마크는 32,768행에서 같은 W1A8 수식을 풀어 계산한 검사기와 비교한다. 그 배율로 원본 모델의 추론 속도를 추정할 수 없다.
