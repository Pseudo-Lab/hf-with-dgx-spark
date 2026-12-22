# GB10에서 Qwen 4 희소 어텐션의 그룹을 고르는 방법

[사용법](README.md) · [FP32 내적](src/score.rs) · [그룹 선택](src/device.rs) · [호출 조건](torch-ext/gb10_qwen4_attention/integration.py) · [CPU 검증기](../gb10-qwen4-lowbit/qsa_check.py)

## 먼저 관찰 가능한 출력을 구분합니다

Qwen 4의 인덱서는 4토큰씩 묶은 그룹에서 최대 512개를 골라 최대 2,048토큰과 아직 그룹을 채우지 못한 꼬리 0~3개를 반환합니다. 인덱서를 직접 호출하면 순위가 관찰되므로 토큰 인덱스 2,051개의 순서, 패딩과 -1을 유지합니다. 변환 전후 인덱스를 직접 비교합니다.

전체 어텐션 층 안에서 SDPA에 필요한 정보는 각 쿼리가 어느 키를 볼 수 있는지입니다. 이때만 그룹당 한 비트를 저장합니다. 그러면 32,768토큰에서 2,051개씩 저장하던 INT32 인덱스 256.375MiB를 32MiB로 줄일 수 있습니다. 이는 **선택 결과 자체의 크기**입니다. 점수, 시퀀스별 마스크와 작업 공간을 포함한 피크 메모리는 별도로 측정합니다.

| 경로 | FP32 점수 | 전달 형식 |
|---|---|---|
| `native` | PyTorch의 4개 헤드와 ReLU 합 | Transformers가 정렬한 인덱스 |
| `ordered` | PyTorch의 4개 헤드와 전용 합산·선택 | 위와 같은 순서의 인덱스 |
| `membership` | PyTorch의 4개 헤드와 Rust의 합산·선택 | 그룹 비트 |
| `triangle` | Rust의 인과적 점수 타일과 합산·선택 | 그룹 비트 |

`triangle`은 순서가 공개되지 않는 단일 초기 프리필, 패딩 없는 2,049~32,768토큰에 사용합니다. 기존 캐시 뒤에 덧붙이는 입력, 패딩, 압축 위치의 불연속, 후크, 다른 입출력 규약은 조건을 벗어납니다. [디코드](torch-ext/gb10_qwen4_attention/ranking.py)는 별도입니다. 4,096·8,192·16,384·32,768위치의 고정 공간과 1~8개 검증 행에서 그룹당 4바이트를 써서 바로 불리언 뷰를 만듭니다. 모델의 첫 2,048위치에서는 유효한 그룹을 모두 볼 수 있습니다.

## 덧셈 순서를 어떻게 확인했나

BF16 입력을 FP32로 바꾼 다음 `[1, N, 4, 128] @ [1, 1, 128, ceil(N/4)]`을 계산하는 원본을 사용했습니다. 같은 원소를 2차원 행렬곱으로 바꾸면 덧셈 순서가 달라질 수 있습니다. 먼저 128개 자리에서 세 개를 골라 각각 `1`과 부호가 반대인 두 개의 `2^35`를 넣고 나머지는 0으로 만듭니다. 키는 모두 1입니다. 큰 수 둘을 먼저 더하면 결과가 1이고, 단위 항을 먼저 더하면 0입니다. 단위 항의 위치를 세 번 옮기면 세 자리 중 가장 늦게 더해지는 자리를 알 수 있습니다.

- [실험](../gb10-qwen4-lowbit/qsa_bench.py)은 N=2,049에서 341,376개 조합 × 3개 배치, 총 1,024,128개 내적 패턴을 0·256·512열에서 검사합니다. 세 열의 생존 위치가 같아야 합니다.
- [독립 계산](../gb10-qwen4-lowbit/qsa_check.py)은 같은 나머지 `r`에 대해 `r, r+16, …, r+112` 순서로 8개 항을 누적하고, 16개 부분합을 `r=0…15` 순서로 합칩니다. 세 자리 중 두 개가 같은 그룹이면 나머지 그룹의 항이 늦게 더해집니다. 세 개가 모두 같은 그룹이면 마지막 항이, 모두 다르면 가장 큰 나머지의 항이 남습니다.
- [실행 커널](src/score.rs)은 32행 × 32열 타일을 128스레드로 처리합니다. 스레드마다 4개 헤드와 키 8개에 대해 `fma.rn.f32`로 누적합니다. 초기 2,048행과 미래에만 해당하는 타일은 건너뜁니다. 선택 결과가 우연히 같더라도 내적 합산 오류를 놓치지 않도록 순위에 사용되는 FP32 점수의 비트를 전부 비교합니다.
- [입력 검사](torch-ext/gb10_qwen4_attention/triangle.py)는 BF16의 부호를 제외한 비트로 0 또는 절댓값이 `[2^-48, 2^48]` 안에 있는 수만 허용합니다. 이 범위에서 각 곱은 FP32로 정확히 표현되고 최소 양의 양자는 `2^-110`입니다. 128개 곱의 합도 FP32 범위에 들어옵니다. TF32 허용, cuBLAS 버전 변경, 지원하지 않는 값이나 형태에서는 이 내적을 쓰지 않습니다.

## 경계 동점과 인과 마스크

4개 ReLU 합을 스케일한 값은 음수가 될 수 없습니다. 부호 있는 0을 하나로 보고 NaN을 양의 무한대보다 위에 둔 뒤, 256개 공유 메모리 칸에서 높은 바이트부터 512번째 점수가 들어간 구간을 좁힙니다. 구간 전체가 채택되면 즉시 종료합니다. 동점의 일부만 채택해야 할 때에는 그룹 번호가 작은 쪽부터 남깁니다. 마지막 미완성 그룹을 추가하고 개별 키를 펼칠 때 미래 위치를 다시 막습니다.

이 동점 처리 방식은 [해당 PyTorch 커밋의 CUDA 구현](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cuda/TensorTopK.cu)과 이 환경에서의 대조 결과에 의존합니다. [torch.topk API](https://docs.pytorch.org/docs/stable/generated/torch.topk.html)는 동점 인덱스의 안정성을 보장하지 않습니다. [초기 검사](torch-ext/gb10_qwen4_attention/checks.py)는 합성 입력과 특정 장치의 결과를 한 번 비교합니다. 매 요청에 PyTorch 정답을 추가로 계산하지 않습니다. 다른 cuBLAS 알고리즘이나 모든 가능한 입력에 대한 수학적 증명까지 제공하지는 않습니다.

SDPA는 [1,024개 쿼리씩](torch-ext/gb10_qwen4_attention/passage.py) 마스크를 만듭니다. 마지막 유효 키 타일이 중간 타일로 계산되던 경우를 보존하도록 가능한 한 128개 키를 더 남깁니다. 타일 경계에서 바로 자르는 방식은 [반례 실험](../gb10-qwen4-lowbit/tile_bench.py)에서만 사용합니다.

## 32K 캐시에서 여러 질의를 검증할 때

8,192개 그룹을 예약한 상태에서 네 질의의 16개 행을 합치면 GB10의 FP32 행렬곱이 다른 순서로 더합니다. [마지막 그룹이 바뀌는 반례와 검사 기록](../../reports/qwen4-gb10/index-order.md)에 따라 이 형상의 내적은 최대 세 질의씩 나눕니다. 이 조건은 실제로 채운 길이와 별개입니다.

## 빌드와 재현

일반 설치는 포함된 PTX를 사용합니다. 구현은 Rust의 [NVPTX 대상](https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html)과 [PTX 명령](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)을 사용합니다. CUDA 13의 `ptxas`와 아래 고정한 도구로 같은 PTX를 다시 만들 수 있습니다. 아래 명령은 이 폴더에서 실행합니다.

```bash
rustup toolchain install nightly-2026-12-15 --profile minimal \
    --component rust-src --component llvm-tools --component llvm-bitcode-linker
export RUSTUP_TOOLCHAIN=nightly-2026-12-15
bash compile.sh
git diff --exit-code -- torch-ext/gb10_qwen4_attention/device.ptx
bash build.sh
python -m pytest -q tests/test_triangle.py tests/test_membership.py
```

여기서 PTX를 다시 컴파일할 때는 CUDA 13.0의 [libdevice](https://docs.nvidia.com/cuda/archive/13.0.1/libdevice-users-guide/basic-usage.html)도 사용합니다. `compile.sh`가 `nvvm/libdevice/libdevice.10.bc`의 SHA-256을 확인합니다. `ptxas`와 설치 디렉터리가 다르면 `CUDA_HOME`을 지정하세요. 배포된 PTX에는 지수 함수가 들어 있어 사용자가 별도로 연결하지 않습니다.

`fused_delta_prepare(inline_decay=True)`는 256~32,768토큰의 지원되는 단일 요청에서 64개씩 누적한 FP32 값을 읽습니다. 각 스레드가 소비할 감쇠 인자를 계산합니다. 지원 여부 검사와 첫 호출 검증에 실패하면 기존 프리필 경로를 사용합니다. `tests/test_fused_prepare.py`에서 `test_exp_non_nan`을 지정하면 해당 기기와 PyTorch 조합에서 NaN 이외의 모든 FP32 입력에 대해 지수 함수의 출력 비트를 대조합니다.

비교에는 동일한 커밋에서 빌드한 커널, [기존 전체 모델의 환경 기록](../../reports/qwen4-gb10/gb10-01/lowbit/reference.json)과 같은 Python 환경이 필요합니다. 비교 코드와 생성하는 기록은 전체 모델 검사와 같은 폴더에 둡니다. `RUN`은 비어 있는 새 실험 디렉터리입니다.

```bash
cd ../gb10-qwen4-lowbit
python qsa_bench.py "$RUN/selector/selector.json"
python -BES qsa_check.py "$RUN/selector" --git --write
python -BES qsa_check.py "$RUN/selector" --git
```

프리필의 두 시간은 Q·K 텐서에서 시작해 각각 선택 완료와 마스크 전개 완료에서 멈춥니다. 네 경로를 회전하고 순서를 뒤집어 각각 8회 잽니다. 디코드는 동일한 12개 입력을 CUDA 그래프로 재생한 시간을 입력 수로 나누고 12회 반복합니다. 모두 연산 구간의 시간입니다. 모델 적재, 전체 첫 토큰 시간과 생성 속도는 따로 비교합니다.

[선택 이후의 어텐션과 Gated DeltaNet](PREFILL.md)은 다른 실험에서 다룹니다. 이 문서의 그룹 선택 시간에는 해당 연산이 들어가지 않습니다.
