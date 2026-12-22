# GB10용 CUDA Rust 초안 검색과 MTP·DFlash2·DFlux 투영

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

[`kernels describe-api`](https://github.com/huggingface/kernels/blob/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f/docs/source/cli-describe-api.md)는 빌드 때 만든 `symbols.json`에서 공개 함수와 `layers` 모듈에 등록한 클래스를 조회한다. 출력층의 가중치를 미리 준비해야 하므로 기존 레이어에 `forward`를 덮어씌우는 방식으로 사용하지 않는다. 준비 함수 `prepare_binary_draft(weight, *, group=256, single_row=False)`를 한 번 호출하고 반환한 검색기를 재사용한다. 기존 `BinaryDraft` 생성자도 유지한다. [API 검사](tests/test_api.py)는 빌드 결과에 실제 사용법과 인자가 있는지 확인한다.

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

### Qwen 4 단일 행에서 상위 128개를 고르기

그룹 256에서 어휘가 15,296·23,488·39,840·72,480·248,320행 중 하나라면 `single_row=True`로 단일 입력 전용 배치를 선택할 수 있다. 출력은 같은 W1A8 점수다. 이 배치로 여러 행을 한 번에 투영할 수 없다. `select128`은 정렬하지 않은 128개 인덱스를 정해진 순서로 돌려준다. 일반적인 점수순 상위 128개가 필요하면 기본 `topk`를 쓴다.

```python
# 위 예제의 api, w, x 사용
with torch.inference_mode():
    one = api.prepare_binary_draft(w, group=256, single_row=True)
    scores = one.project(x)
    ids = one.select128(scores)
    # 설치 시 한 번 검사한다. 생성 루프에서는 기준값을 계산하지 않는다.
    assert torch.equal(ids, scores.topk(128, -1, sorted=False).indices)
```

선택은 [PyTorch 2.14.1+cu130의 특정 커밋](https://github.com/pytorch/pytorch/tree/5c4886908584029761b579af026dcfb627c84070)과 같은 모양의 연속 BF16 점수 1행에서만 지원한다. 동점 순서를 포함한 [전체 모델 결과와 지원 조건](../../reports/qwen4-gb10/draft-index.md)을 확인한다.

HF의 개별 벤치마크는 32,768행에서 같은 W1A8 수식을 풀어 계산한 검사기와 비교한다. [단일 행 검색용 18개 조건](../../docs/hf-shortlist.md)은 실제 크기의 합성 입력으로 점수, 선택, 두 연산의 조합과 동점 경계를 비교한다. 그 배율로 원본 모델의 추론 속도를 추정할 수 없다.

## DFlash2의 여덟 위치를 한 번에 투영하기

[장치 연산](src/block.rs) · [저장 배치와 호출](torch-ext/gb10_binary_draft/block.py) · [독립 검사](tests/test_block.py) · [전체 모델 비교 계획](../../reports/qwen4-gb10/proposal-plan.md)

`prepare_block_linear`는 동일한 8개 위치를 읽는 초안용 행렬 곱이다. 가중치와 입력은 연속된 CUDA BF16 텐서여야 한다. 가중치 모양은 `[M, K]`이며, `M`은 16~65,536 사이의 16의 배수, `K`는 2,048·4,096·6,144 중 하나다. [Qwen 4 DFlux](../../reports/qwen4-gb10/dflux.md)의 출력 투영은 `[2048, 4096]` 행렬을 여덟 위치에 적용한다. 입력은 끝 차원 `K`를 제외한 원소 수가 8이어야 한다. 출력은 입력의 마지막 차원만 `M`으로 바꾼 모양이다. 입력과 가중치의 유한 범위와 실행 제약은 위의 검색기와 같다.

```python
from pathlib import Path

import torch
from kernels import get_local_kernel

api = get_local_kernel(Path("build"))
with torch.inference_mode():
    w = torch.randn(12288, 2048, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(1, 8, 2048, device=w.device, dtype=w.dtype)
    op = api.prepare_block_linear(w, bits=4)
    gate, up = op(x).chunk(2, dim=-1)
    assert gate.shape == up.shape == (1, 8, 6144)
    assert op.nbytes == 13_369_344
```

1. 독립된 128개 열마다 절댓값의 최댓값을 기준으로 스케일을 정한다. 가중치는 `bits=4`에서 −7~7, `bits=8`에서 −127~127, 입력은 −127~127을 쓴다. 입력 스케일은 검색기와 같은 Rust 함수가 계산한다. 새 입력에 대해 다시 구하며 보정용 데이터셋을 읽지 않는다.
2. W4의 부호 있는 두 정수를 한 바이트로 합친다. 각 4비트를 8비트 정수의 상위 절반으로 옮기면 원래 정수의 16배가 된다. 미리 저장하는 FP32 스케일에 1/16을 곱해 보상한다. 스케일을 포함한 비용은 W4에서 4.25비트, W8에서 8.25비트다.
3. 한 블록에서 출력 채널 16개와 초안 위치 8개를 처리한다. 열 32개씩 네 번 `mma.sync`로 누적한다. 128개 정수곱 부분합의 절댓값은 `128 × 127²` 이하이므로 INT32에서 넘치지 않고 FP32로 정확히 변환된다. 두 FP32 스케일을 먼저 곱하고 정수 부분합에 곱한다. K가 2,048이고 M이 8,192 이상이면 4워프, 나머지는 8워프를 쓴다. 각 워프가 맡은 그룹을 열 순서대로 합친 다음, 워프 번호 순으로 더해 BF16으로 반올림한다.
4. DFlash2에서는 다섯 층 각각 Q와 출력 투영, 게이트와 업 투영을 합친 행렬, 다운 투영에 적용한다. 가변 길이의 이전 문맥을 읽는 K·V 투영은 BF16을 유지한다. 이 투영과 부호 1비트 어휘 검색은 독립적으로 켜고 끌 수 있다.

HF 벤치마크의 `w4_gate_up`과 `w8_down`은 각각 펼쳐 둔 정수 코드와 스케일을 사용하는 PyTorch 계산과 비교한다. 속도 측정 때마다 목표 모델을 다시 계산하는 구조는 없다. 각 커널의 출력은 같은 그룹 양자화 수식과 비트 단위로 비교하며 초안 모델 자체에는 손실이 있다.

[`DFluxOutput.w4`와 `DFluxOutput.w8`의 HF 벤치마크](../../reports/qwen4-gb10/dflux.md#hugging-face-벤치마크에서-dflux-출력-투영-검사하기)는 여덟 위치의 4,096열 입력을 2,048열로 투영한다. 그룹별 정수곱 기준 계산, 지연 시간 표본과 재생 시 입력을 바꾸는 시험을 함께 제공한다.

## MTP 한 위치에서 필요한 출력만 계산하기

[단일 위치용 CUDA Rust 코드](src/vector.rs)는 `mma.sync.m16n8k32`의 입력 열을 레지스터 안에서 반복합니다. 메모리에 8행을 만들지 않아도 1개 위치를 계산할 수 있습니다. 128열마다 새로운 입력 스케일을 구하며, 그룹의 정수 합을 FP32로 변환해 두 스케일을 적용한 후 정해진 워프 순서로 더합니다. Q와 출력 투영에는 라우터가 없습니다. 전문가 투영은 같은 순서로 선택한 행 8개만 처리합니다.

| BF16 가중치 모양 | 입력과 추가 인자 | 결과 | 워프 |
| --- | --- | --- | ---: |
| `[8192, 2048]` Q | 1 × 2048 | 1 × 8192 | 4 |
| `[2048, 4096]` 출력 | 1 × 4096 | 1 × 2048 | 8 |
| `[256, 1024, 2048]` 게이트와 업 | 1 × 2048, 전문가 ID 8개 | 8 × 1024 | 4 |
| `[256, 2048, 512]` 다운 | 8 × 512, 위와 같은 ID | 8 × 2048 | 2 |

`op = api.prepare_mtp_projection(w, bits=4)` 또는 `bits=8`로 준비합니다. `op(x)`와 `op(x, ids)`는 추론 전용입니다. 가중치의 절댓값은 65,536 이하, 입력은 2³² 이하의 유한값으로 제한합니다. 연속된 BF16 텐서와 0~255 범위의 연속된 CUDA int64 ID가 필요합니다. 장치 동기화 없이 하위 8비트만 사용하므로 범위를 벗어난 ID의 결과는 유효하지 않습니다. [테스트](tests/test_vector.py)는 독립적으로 계산한 그룹별 정수곱과 비트를 대조하고, 그래프가 다시 실행될 때 입력과 라우팅이 달라지는 경우를 검사합니다. HF 벤치마크의 `mtp_q`는 Q 한 위치만 측정합니다.

[Qwen 4 실행 예시](../gb10-qwen4-lowbit/CUDA-RUST.md#전문가-가중치를-무손실로-줄이고-초안-생성만-정수화하기)처럼 원본 모델이 각 제안을 검증해야 합니다. 초안과 무관하게 원본 BF16 로짓을 요청할 수 있습니다.

## 한 위치씩 4개와 8개 요청을 함께 투영하기

`prepare_mtp_projection`으로 가중치를 한 번 준비한다. Q와 O의 `project_batch`는 4개나 8개 요청에서 한 위치씩 가져온다. Q 입력은 `[N, 2048]`, O 입력은 `[N, 4096]`이며 가운데 길이 1의 축을 넣어도 된다. 네 행이면 여덟 행을 쓰는 CUDA Rust 연산을 위해 한 번 더 복사한 후 앞의 네 결과만 쓴다. 입력마다 128열 단위의 INT8 배율을 따로 구한다.

게이트·상향과 하향의 `project_routes(x, ids)`는 요청마다 순서가 있는 8개의 전문가 번호를 받는다. `ids`는 `[N, 8]` 연속 CUDA int64이며, 0부터 255까지의 유효한 값만 넣어야 한다. 주소에 하위 바이트만 쓰므로 범위를 자동으로 검사하지 않는다. 게이트·상향 입력은 `[N, 2048]`이고 출력은 `[8*N, 1024]`다. 같은 순서로 활성화를 계산한 뒤 `[8*N, 512]`를 하향에 넘기면 `[8*N, 2048]`을 돌려준다. 라우팅 가중치와 합산은 호출자가 처리한다.

[24개 HF 벤치마크](../../docs/hf-patches.md#여러-요청의-mtp-투영을-한-번에-실행하기)는 각 요청을 따로 계산하고 연결한 결과와 비교한다. 비트 검증의 기준은 같은 양자화 방식이다. 실제 생성에서는 별도 목표 모델이 제안을 검증하고 일치한 토큰만 채택한다.
