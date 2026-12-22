# GB10용 Qwen 4 CUDA Rust 커널 사용법

[반복 필드를 256행까지 검증하는 두 명령과 실행 조건](../../reports/qwen4-gb10/cycle-width.md#직접-확인하기)에서 `--spark bf16`과 `--spark w3`의 사용법을 안내합니다. 기존 상한은 128행입니다.

[전체 실행](README.md) · [4비트 예산의 H16 전문가](H16.md) · [동시 요청과 문맥 길이](REQUESTS.md) · [원본 출력층 검사](SCREENING.md) · [희소 어텐션](../gb10-qwen4-attention/SELECTOR.md) · [초안 검색](../gb10-binary-draft/README.md) · [HF 빌더에서 확인한 설정](../../docs/hf-kernel-builder-archs.md)

대상은 NVIDIA GB10 한 대에서 실행하는 `Qwen/Qwen4-35B-A3B`의 텍스트 생성입니다. GPU가 실행하는 코드를 Rust로 작성하고 `rustc`의 [NVPTX 대상](https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html)으로 컴파일합니다. [PTX 명령](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)을 직접 지정한 곳은 누적과 반올림 순서, 워프 안에서의 교환, 행렬 곱셈의 단위를 보존하기 위해서입니다. Python 패키지는 Hugging Face `kernels`를 통해 로드합니다. 모델 파일과 토크나이저, 외부 초안 모델은 포함하지 않습니다.

[MTP 후보를 최대 15개까지 신경망으로 계산한 실험](../../reports/qwen4-gb10/draft-horizon.md)에서는 검증 횟수가 줄어도 추가 예측 비용이 컸습니다. `--rust-mtp7`의 기본 상한은 7개로 유지했습니다.

[초안의 모든 채택 길이와 강제 오류 검사](../../reports/qwen4-gb10/rollback.md)에서 W4 출력 선별과 전체 어휘 검증을 대조합니다.

> **이전 버전의 `--mapped-pack`과 `--mapped-grams`를 사용하지 마세요.** [전문가 행렬을 검사한 결과](../../reports/qwen4-gb10/mapped-pack.md) 일부 실행에서 생성 ID가 같아도 로짓과 캐시가 달랐습니다. 해당 경로로 만든 가중치를 재사용하지 말고 원본을 다시 로드하세요. 일반 실행은 두 옵션을 생략하면 됩니다.

[BF16 투영 탐색과 재현 절차](../../reports/qwen4-gb10/projection-search.md)에서 112개 어텐션 함수, 20개 전문가 구성과 기준 코드의 소요 시간을 비교했습니다. 탐색용 소스는 [projection_sweeps](projection_sweeps) 아래에 있으며 별도로 빌드합니다.

**어텐션 투영의 기준은 16바이트 정렬 BF16 한 행입니다.** [주소에 따른 차이와 이전 빌드의 극소수 반례](../../reports/qwen4-gb10/projection-search.md#같은-bf16-값인데-메모리-시작-위치에-따라-기준값이-바뀐다)를 확인하세요. 최신 소스로 빌드하면 한 행 반올림 수정이 항상 적용됩니다. 짧은 초안을 검증할 때는 [폭별 투영 예제](narrow_dense_run.py)처럼 CUDA 그래프를 만들기 전에 `with qkv.narrow(device):`를 적용할 수 있습니다. [두 입력의 전체 처리량](../../reports/qwen4-gb10/projection-search.md#여섯-전용-커널을-qwen-4-전체-모델에-적용하면)은 기존 그래프보다 0.42% 높았습니다. 기본 설정에서는 이 선택을 끕니다.

## 로컬에서 실행하기

[기본 실습](README.md#첫-실행)에 따라 환경을 준비하고 `CKPT`를 지정합니다. 아래 명령은 `kernels/gb10-qwen4-lowbit` 폴더를 기준으로 합니다. 기본 경로는 저장소에 포함된 PTX로 동작합니다. 같은 커밋의 어텐션 및 게이트 정규화 패키지를 함께 빌드합니다.

```bash
bash ../gb10-rmsnorm-gated/build.sh
bash ../gb10-qwen4-attention/build.sh
bash build.sh
python -BES check_ptx.py --only gb10-qwen4-lowbit --build
python -BES check_ptx.py --only gb10-qwen4-attention --build
python generate.py "$CKPT" --mtp-auto --screen-head --jsonl \
    '수열의 첫 항이 3이고 공차가 4일 때 20번째 항은?'
```

`--mtp-auto`는 현 단계의 확신도에 따라 1~5개 토큰을 제안할 수 있습니다. `--screen-head`는 이길 가능성이 남은 행의 점수를 원래 순서로 다시 계산합니다. 로짓 전체가 필요한 검사는 모든 행을 계산합니다. `--retain-prefill`을 선택하면 272개 투영을 BF16으로 보관하여 프롬프트 처리에 쓰며 약 3.20GB를 더 사용합니다.

네 패키지를 모두 빌드한 뒤에는 `--rust-mtp7` 하나로 [W8A8·W4A8 초안과 W4 출력 후보를 조합한 실행](README.md#네-패키지의-cuda-rust-조합으로-확인하기)을 재현할 수 있습니다. 기본 프로필 `lossless-plus`에서 `--mtp-wide --rust-draft --mtp-bits 8 4 --rust-experts --rust-qkv --rust-gate-kv --screen-bits 4 --retain-prefill`을 함께 지정한 것과 같습니다. 기본값, `--thinking` 여부, 입력 길이와 생성 한도는 바꾸지 않습니다.

### QKV와 Z를 한 번에 계산하려면

`--rust-attn-proj`는 `lossless-plus`의 스트림 디코더에서 선택합니다. `--rust-qkv`도 함께 활성화합니다. `--rust-mtp7`만 지정하면 비교를 위해 기존 조합이 유지됩니다. 선형 어텐션의 QKV와 Z는 하나의 CUDA Rust 커널로, 선형 출력과 희소 어텐션의 쿼리·출력은 각 행렬 크기에 맞는 커널로 계산합니다. 프리필은 기존 연산 순서로 처리합니다. [80개 행렬의 저장 형식과 비트 검증](../../reports/qwen4-gb10/attn-proj-plan.md)과 [층별 시간](../../reports/qwen4-gb10/rust.md#선형-어텐션의-qkv와-z를-함께-계산하면)을 확인할 수 있습니다.

네 패키지를 빌드한 후 [기본 실행 예제](README.md#네-패키지의-cuda-rust-조합으로-확인하기)의 두 입력으로 확인합니다. 아래 검사는 두 출력 모두 추가 투영을 사용했다는 표시가 있고, 시간과 해당 표시를 제외한 응답 및 실행 정보가 원래 예제와 같아야 통과합니다.

```bash
out=$(mktemp)
python generate.py "$CKPT" --rust-mtp7 --rust-attn-proj --max-new-tokens 64 --jsonl \
    '행렬의 전치 연산을 두 문장으로 설명해 줘.' \
    'Show a Python function that sums all even numbers from 1 to n.' > "$out"
python -BES verify_example.py "$out" --chat --rust-attn-proj
```

### 부호 1비트로 MTP 후보를 검색하려면

`--mapped-grams`를 선택한 경우에는 [CPU 복사 경로](../../reports/qwen4-gb10/mapped-grams.md)가 동작합니다. 이 경로에 C11 `cc`가 필요합니다. CUDA Rust의 `zero_copy_grams`는 GPU 메모리 주소 계산 테스트에만 남아 있습니다. 파일 매핑 주소를 전달하지 마세요.

초안 검색을 실험하려면 `gb10-binary-draft`도 빌드합니다. 이 패키지의 빌드 스크립트는 GPU 코드를 직접 컴파일합니다. Rust 도구 설치와 CUDA 13의 `ptxas`가 필요합니다. 동일한 도구로 세 패키지를 모두 새로 컴파일해 비교할 수 있습니다.

```bash
rustup toolchain install nightly-2026-12-15 --profile minimal \
    --component rust-src --component llvm-tools --component llvm-bitcode-linker
export RUSTUP_TOOLCHAIN=nightly-2026-12-15
bash ../gb10-binary-draft/build.sh
python -BES check_ptx.py --build --recompile
python generate.py "$CKPT" --mtp-auto --rust-draft --screen-head --jsonl \
    '수열의 첫 항이 3이고 공차가 4일 때 20번째 항은?'
```

이때 목표 모델의 저장 형식은 계속 무손실입니다. `--rust-draft`만 생략하면 MTP의 후보 검색에 기존 2비트 투영을 씁니다. 어느 경우든 제안된 토큰은 목표 모델의 그리디 결과와 일치하는 동안만 채택하고, 처음으로 어긋나면 목표 모델이 고른 토큰을 내보냅니다. 유효한 캐시도 같은 길이까지만 갱신합니다. 거절률과 검증할 행 수, 준비 비용이 달라져 속도가 오를 수도 내려갈 수도 있습니다. DFlash2에는 이 옵션을 적용하지 않습니다.

### 전문가 가중치를 무손실로 줄이고 초안 생성만 정수화하기

`--rust-paired-experts`를 선택하면 `--rust-experts`도 켜집니다. 기존 두 스레드가 가중치 128개에서 32비트 예외 공간 하나를 나눠 씁니다. 11.25비트에 공유할 수 없는 쌍의 정보와 기존 지수 표가 추가됩니다. [저장 용량 계산과 전체 모델 비교](../../reports/qwen4-gb10/paired-experts-plan.md)에서 범위를 확인할 수 있습니다. `--rust-mtp7`만 지정했을 때는 기존 형식이 유지됩니다.

`--rust-experts`는 `lossless-plus`의 전문가 40층에서 부호와 가수 8비트를 보존합니다. 지수 필드가 117~123이면 3비트로 직접 저장하고 다른 지수는 코드 7로 표시합니다. 64개마다 별도 32비트에 예외 8개까지 담습니다. 표현할 수 없는 지수와 표식 충돌이 있는 묶음은 64개 지수를 모두 보관합니다. **11.5비트는 예외 표를 제외한 값**입니다. [Rust의 인코더와 계산 경로](src/exponent.rs)는 1행 프리필, 그룹별 프리필, 토큰 검증에 맞춰 곱과 합의 순서를 다르게 유지합니다.

`--mtp-bits 8 4`는 초안의 Q·출력 투영에 W8A8, 상위 8개 전문가에 W4A8을 적용합니다. 두 숫자는 각각 4 또는 8입니다. `--mtp-auto`, `--mtp-wide`, `--mtp 1`~`3` 중 하나와 `--rust-draft`가 필요합니다. [위의 네 패키지](#부호-1비트로-mtp-후보를-검색하려면)를 같은 커밋에서 빌드합니다.

```bash
python generate.py "$CKPT" --rust-experts --mtp-auto --rust-draft \
    --mtp-bits 8 4 --screen-head --jsonl \
    '가중치의 부호와 가수를 보존하면 어떤 장점이 있어?'
```

두 옵션은 독립적으로 끌 수 있습니다. `--rust-experts`는 로드할 때 한 번 원본과 대조한 다음 원래 전문가 버퍼를 교체합니다. `--mtp-bits`는 초안을 바꿀 수 있어 최종 ID를 정할 권한이 없습니다. 토큰 선택과 캐시 확정은 계속 목표 모델이 수행합니다. 이 설정과 4비트 **목표 모델**은 평가 기준이 다릅니다. [교차 측정 절차](../../reports/qwen4-gb10/experts-plan.md)에서 저장 형식과 초안 정밀도의 효과를 따로 검사합니다.

### MTP 후보를 일곱 개까지 검증하려면

`--mtp-wide`를 `--mtp-auto` 대신 선택할 수 있습니다. `lossless-plus`의 경우 아래 설정은 40층 목표 모델에서 BF16을 유지하고, 후보를 제안하는 MTP에만 W8A8과 W4A8을 적용합니다. `--retain-prefill` 없이도 동작합니다.

```bash
python generate.py "$CKPT" --profile lossless-plus --mtp-wide --rust-draft \
    --mtp-bits 8 4 --rust-experts --screen-head --retain-prefill --jsonl \
    '데이터를 압축해도 원래 수를 잃지 않는 예를 들어 줘.'
```

| 옵션 | 최대 후보 | 마지막 후보를 검증에 포함할 기준 | 다음 제안까지 시도할 기준 |
| --- | ---: | ---: | ---: |
| `--mtp-auto` | 5 | 0.35 | 0.80 |
| `--mtp-wide` | 7 | 0.45 | 0.75 |

각 단계에서 검색으로 고른 128개 토큰의 점수를 다시 구합니다. 그중 최댓값의 소프트맥스 확률을 지금까지의 값과 곱해 두 기준에 적용합니다. 이 값은 의사 결정에 쓰는 근사치이며 실제 채택률을 보장하지 않습니다. 최소 한 후보는 검증하며 출력 한도까지 한 자리만 남으면 초안을 건너뜁니다. 첫 불일치까지의 원본 선택과 그 위치의 캐시만 확정합니다.

후보를 늘리면 목표 모델 호출 수를 줄일 수 있는 반면, 처음에 틀리면 검증한 뒷부분을 모두 버립니다. 너비 7·8의 검증 그래프와 되돌리기 그래프를 추가하므로 준비 시간과 메모리도 늘어납니다. `--jsonl`의 `proposal_depth`, `proposals`, `verified_proposals`, `matches`를 함께 확인하세요.

제안용 검색과 별개로 목표 모델의 그리디 1순위를 찾을 때 [4비트 색인](SCREENING.md#보정-문장-없이-4비트-후보-색인-사용하기)을 쓸 수 있습니다. `--screen-head` 자리에 `--screen-bits 4`를 넣습니다. 4비트 내적은 후보를 제외하는 데만 사용합니다. 상한이 충분히 낮지 않은 행은 모두 무손실 점수를 계산합니다.

`--rust-screen`은 같은 색인을 16개 또는 32개 위치의 점수에 재사용합니다. [배치 실행 예제](REQUESTS.md#출력층-가중치도-함께-읽으려면) 또는 아래의 `--rust-mtp7 --rust-attn-proj --wide-suffix` 조합에 추가합니다. [출력층 비교](../../reports/qwen4-gb10/panels.md)에서 4비트 후보 구간과 무손실 재채점을 구분했습니다. 전체 로짓을 저장하는 검증과 그리디 ID만 생성하는 실행은 별개입니다.

### 현재 답변의 반복 구간으로 후보를 늘리려면

`--rust-mtp7 --rust-attn-proj`에 `--reuse-suffix`를 추가하면 이미 확정한 출력의 반복을 찾아 4~7개를 제안합니다. `--wide-suffix`를 선택하면 조건이 맞을 때 15개까지 제안합니다. 이때 배치 1, 캐시 2,048칸을 사용합니다. 두 옵션 모두 입력 프롬프트나 이전 사용자의 답을 검색하지 않습니다.

```bash
python generate.py "$CKPT" --rust-mtp7 --rust-attn-proj --wide-suffix \
    --max-new-tokens 400 --jsonl \
    '각각 이름이 다른 덧셈 함수 20개를 파이썬으로 작성해 줘.'
```

첫 후보는 원래 MTP가 계산합니다. 반복 패턴과 일치하고 점수가 충분히 높으면 나머지를 과거 구간에서 가져오거나 규칙에 따라 연장합니다. 검증은 전부 목표 모델이 맡습니다. `wide_blocks`는 15개를 제안한 횟수입니다. `copied_proposals`와 `copied_matches`는 첫 후보를 제외하고 제안한 토큰 수와 실제로 맞힌 수입니다. 호출을 시작하기 전에 큰 검증 그래프를 따로 준비합니다.

[반복을 유도한 공개 코드 입력](../../reports/qwen4-gb10/wide-suffix.md)에서는 효과가 컸지만 산문에는 15개를 제안할 구간이 없었습니다. [450개 일반 문제](../../reports/qwen4-gb10/suffix-plan.md#일반-문제-450개에서-가능한-재사용-상한)에서 짧은 재사용이 맞힐 수 있는 토큰의 상한도 낮습니다. 두 설정 모두 직접 켜야 합니다.

수열이나 행 번호가 반복되면 `--wide-suffix` 대신 `--series-suffix`를 쓸 수 있습니다. 숫자 한 자리의 토큰 경계와 자리 올림을 고려해 15개를 제안합니다. `series_blocks`는 이 규칙이 실제로 쓰인 횟수입니다. [한국어 표에서는 35.16%, 반복 코드에서는 4.85% 빨라졌고 산문에서는 0.58% 느려졌습니다](../../reports/qwen4-gb10/wide-suffix.md#숫자-규칙이-빨라진-경우와-느려진-경우).

이전 15개 제안을 다 맞힌 뒤에는 `--double-suffix`로 31개까지 제안할 수 있습니다. 앞 명령의 `--wide-suffix`를 바꾸면 됩니다. 그래프가 커지고 준비할 때 32가지 확정 길이 모두를 검사합니다. `--jsonl`의 `double_blocks`는 31개를 제안한 횟수입니다. [네 입력에서 확인한 결과](../../reports/qwen4-gb10/double-suffix.md#두-구간을-연결한-결과)에서는 코드와 표가 10% 넘게 빨라졌고 산문에는 효과가 없었습니다.

같은 조건에서 `--quad-suffix`는 직전에 31개를 모두 맞혔을 때 63개까지 제안합니다. `--jsonl`의 `quad_blocks`는 63개를 제안한 횟수입니다. 여기에 `--expert-tile 32`를 붙이면 [32개 또는 64개 위치의 검증에서 같은 전문가가 처리할 최대 위치 수를 늘립니다](../../reports/qwen4-gb10/suffix-tiles.md#전문가-가중치를-최대-32개-위치가-공유한-결과). 이 옵션은 `--rust-paired-experts`, `--rust-vector-experts`와 함께 쓰지 않습니다. 반복되기 쉬운 코드와 표에서는 도움이 됐고 산문에서는 사용되지 않았습니다.

충분히 긴 수열에 `--suffix-127`을 쓰면 최대 여덟 구간을 연결합니다. 같은 답변에서 직전 31개 이상을 모두 맞히고 출력 예산과 캐시에 128칸 이상 남았을 때에만 127개까지 시도합니다. [네 문항 측정 결과](../../reports/qwen4-gb10/octet-suffix.md#여덟-구간을-연결한-결과)에서 코드 두 번과 한국어 표 한 번의 127개 제안을 모두 채택했습니다. 산문과 한국어 설명에서는 이 긴 제안을 쓰지 않았습니다.

단일 요청의 `--double-suffix`, `--quad-suffix` 또는 `--suffix-127`에서 `--rust-attn-proj --attn-tile 32`를 추가하면 인접한 두 구간의 입력 투영이 가중치를 함께 읽습니다. 캐시는 원래 순서대로 반영합니다. `--rust-vector-attn`은 끕니다. [같은 제안 이력으로 비교한 결과](../../reports/qwen4-gb10/linked-attention.md#단일-요청에서-어텐션-입력을-공유한-결과)에서 코드의 디코딩은 265.12에서 272.00토큰/초로 올랐습니다. 산문에서는 긴 검증을 쓰지 않았습니다.

준비 중에는 검증 블록마다 가능한 모든 확정 길이를 단독 실행과 대조합니다. 한 길이가 통과해야 다음 단독 스텝으로 넘어갑니다. [세 폭의 검사를 합친 시간](../../reports/qwen4-gb10/preflight.md#112가지-확정-길이와-두-입력의-결과)은 91.81초에서 21.77초로 줄었습니다. 요청당 측정에는 그래프 준비 시간이 들어가지 않습니다.

### 문서의 일부만 바꾸고 전체를 다시 출력하기

`--prompt-lookup`은 `--rust-mtp7`과 함께 쓰며 `--suffix-127`을 자동으로 적용합니다. 단일 요청 안에서만 입력을 검색합니다. 마지막으로 확정한 여섯 토큰 이상이 원문과 일치하고 첫 MTP 제안까지 맞으면 최대 127개 후보를 목표 모델에서 검증합니다. [네 가지 편집과 대조군](../../reports/qwen4-gb10/prompt-lookup.md)에서 입력 재사용 효과와 전체 로짓, 종료 캐시를 확인했습니다.

```bash
prompt="$(python -BES -c 'import lookup_tasks as t; print(t.cases()["korean"].prompt)')"
python -Bu generate.py "$CKPT" --rust-mtp7 --rust-attn-proj --prompt-lookup \
    --capacity 4096 --expert-tile 32 --rust-screen --attn-tile 32 --rust-mixer \
    --max-new-tokens 384 --jsonl "$prompt"
```

원문을 그대로 유지하는 구간이 긴 편집은 `--prompt-lookup` 자리에 `--prompt-lookup-127`을 쓸 수 있습니다. 네 토큰만 일치해도 최대 127개를 검증합니다. 수정 위치가 가깝거나 요약처럼 원문과 달라질 때 시간을 더 쓸 수 있습니다. [12개 요청의 속도와 거절된 제안](../../reports/qwen4-gb10/prompt-lookup-127.md)을 참고하세요.

### 2,048칸보다 긴 캐시에서 127개까지 제안하기

`--capacity`는 이미 읽은 문맥과 출력을 함께 담는 크기입니다. 단일 요청에서 4,096·8,192·16,384·32,768칸도 선택할 수 있습니다. 입력 길이에 생성 상한을 더하고 1을 뺀 수가 용량 이하여야 합니다. 아래는 [같은 표를 요청한 실험](../../reports/qwen4-gb10/ranked-suffix.md)의 4,093토큰 입력입니다.

```bash
prompt="$(python -BES -c 'import ranked_inputs as r; print(r.prompt(8192, "table"))')"
python -Bu generate.py "$CKPT" --rust-mtp7 --rust-attn-proj --suffix-127 \
    --capacity 8192 --expert-tile 32 --attn-tile 32 --rust-screen --rust-mixer \
    --max-new-tokens 512 --jsonl "$prompt"
```

위 명령은 그래프를 준비하고 한 요청을 실행합니다. 일반 설명문에는 127개를 연달아 제안할 구간이 드뭅니다. 큰 그래프의 추가 준비 비용을 피하려면 `--rust-mtp7 --rust-attn-proj`와 용량만 유지하고 `--suffix-127`, 두 타일 옵션, `--rust-screen`, `--rust-mixer`를 뺄 수 있습니다. 어텐션 그룹을 정할 때 필요한 [32K 캐시의 내적 순서](../../reports/qwen4-gb10/index-order.md)를 고정했습니다.

### 원본 BF16 어휘 전체로 JSON 필드 검증하기

긴 JSON 배열처럼 번호와 필드가 반복되는 단일 요청에서 사용합니다. [Basalt 재현 절](../../reports/qwen4-gb10/basalt-speed.md#재현)의 `FIX`에 원본 ID 네 파일을 준비하고 고정한 체크포인트로 실행합니다. 아래 조합의 `--mapped-grams`는 n-gram 행을 CPU에서 복사하는 수정된 빌드를 사용합니다. [기존 파일 매핑 주의사항](../../reports/qwen4-gb10/mapped-pack.md)을 먼저 확인하세요.

```bash
python -BES basalt_fixtures.py "$FIX"
python -Bu generate.py "$CKPT" --profile lossless-plus --engine stream \
    --jsonl --prompt-ids --reserve-gib 20 --rust-pack --mapped-grams \
    --rust-attn-proj --rust-ple --rust-delta --rust-mtp7 --rust-shortlist \
    --window-limit 16 --periodic-fields --linked-bf16 --linked-state \
    --linked-vocab128 --linked-qsa --expert-tile 32 --attn-tile 32 --rust-mixer \
    --max-new-tokens 8192 --capacity 32768 "$(cat "$FIX/struct.ids")"
```

- `--prompt-ids`는 이미 대화 템플릿이 적용된 정수 목록을 쉼표로 구분해서 읽습니다. 0~248,319만 받으며 `--thinking`을 함께 지정할 수 없습니다. 일반 문장은 `--prompt-ids`를 빼고 마지막 인자에 텍스트를 넣습니다.
- `--rust-shortlist`는 MTP 초안에만 씁니다. `--linked-vocab128`은 32행 처리도 켜고 목표 모델의 후보 선별을 끕니다. 128개 위치를 한 번에 검증할 때 248,320개 어휘의 BF16 점수를 하나의 CUDA Rust 커널로 계산합니다. `--linked-bf16`은 어텐션의 QKV·Z, Q, O 투영에도 같은 폭을 적용합니다.
- `--linked-state`로 각 16행의 DeltaNet 상태를 보존합니다. `--linked-qsa`는 현재 길이에 검증 폭을 더해 6,144 이하면 두 쿼리가 K와 V를 함께 읽습니다. 그보다 길면 기존 방식으로 돌아갑니다. 별도 그래프를 준비하기 때문에 모델 로드와 준비 시간이 늘어납니다.
- [같은 명령의 출력과 사용 옵션 검사](linked_dense_cli.py)와 [속도 측정](../../reports/qwen4-gb10/basalt-speed.md#bf16-원본과-같은-json을-128행씩-검증하기)을 구분했습니다. 검증 시점에만 저장한 기준과 비교하며, 평소 생성에는 PyTorch 기준 모델이 필요하지 않습니다.

### 긴 문맥의 키를 읽는 순서대로 저장하려면

`--rust-striped-k`는 용량이 2,048을 넘는 단일 스트림에서만 사용합니다. [디코더](torch-ext/gb10_qwen4_lowbit/decoder.py)가 희소 어텐션의 K를 [CUDA Rust 읽기 순서](../gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/suffix.py)로 저장합니다. BF16 값은 그대로이고 주소 배치만 달라집니다. 같은 리비전의 어텐션 패키지로 빌드하고, 사용 중인 그래프에서 배치를 바꾸지 마세요. 옵션을 빼면 기존 배치를 사용합니다.

```bash
python generate.py "$CKPT" --rust-mtp7 --rust-attn-proj --capacity 4096 \
    --rust-striped-k --jsonl '긴 문서를 읽고 요지를 정리하는 순서를 설명해 줘.'
```

### 선형 어텐션의 두 계수를 함께 계산하려면

스트림 엔진에서 `--rust-delta`를 켜면 Gated DeltaNet 30개 층의 A·B 투영을 한 커널에서 실행합니다. 가중치 사본 7.5 MiB를 준비한 뒤 각 위치의 FP32 연산 순서를 지킵니다. [측정한 네 입력](../../reports/qwen4-gb10/delta.md)에서 디코딩 변화는 +0.35~2.09%였습니다.

```bash
python generate.py "$CKPT" --rust-mtp7 --rust-attn-proj --rust-ple --rust-delta \
    --suffix-127 --expert-tile 32 --rust-screen --attn-tile 32 --rust-mixer \
    --jsonl '소장 도서 목록을 번호와 제목 순으로 정리하는 방법을 알려 줘.'
```

### 단일 요청에서 PLE 계산을 묶으려면

`--rust-ple`는 검증 중인 최대 16개 위치에 대해 한 번에 어휘 조합을 찾고 시간 방향의 합성곱을 실행합니다. `--suffix-127`처럼 더 긴 제안은 16개 위치씩 차례로 진행합니다. 이전 토큰 두 개와 합성곱 상태 아홉 개는 매 위치까지의 복구 지점을 따로 보관합니다. [계산 순서와 속도](../../reports/qwen4-gb10/ple.md)를 확인할 수 있습니다.

```bash
python generate.py "$CKPT" --rust-mtp7 --rust-attn-proj --rust-ple \
    --suffix-127 --expert-tile 32 --rust-screen --attn-tile 32 --rust-mixer \
    --jsonl '도서관의 대출 기록 예시를 열별로 정리해 줘.'
```

스트림 엔진에서 한 요청만 지원합니다. 출력층의 선별은 ID만 요구하는 실행에서 사용합니다. 모든 로짓을 받는 검사는 별도로 실행합니다.

### 선형 어텐션의 QKV를 더 작게 저장하려면

`--rust-qkv`는 30개 선형 어텐션 층의 `in_proj_qkv`만 [CUDA Rust](src/qkv.rs)로 바꿉니다. 각 행을 계산할 때 한 스레드가 읽는 열은 16칸씩 전진합니다. 지수를 원래대로 복원하고 기존의 덧셈 순서와 BF16 반올림을 지킵니다. 같은 입력을 읽는 Z 투영과 크기가 다른 출력 투영은 기존 경로로 둡니다. 이 옵션은 `--rust-experts`와 별도로 켤 수 있습니다.

```bash
python generate.py "$CKPT" --profile lossless-plus --mtp-wide --rust-draft \
    --mtp-bits 8 4 --rust-experts --rust-qkv --screen-bits 4 --retain-prefill --jsonl \
    '정수 1부터 100까지 더하는 방법을 설명해 줘.'
```

[검증 절차](../../reports/qwen4-gb10/head-qkv-plan.md)에서 출력층의 4비트 후보 선별과 QKV 변경을 각각 측정합니다. 이 경로도 원본 BF16 모델과 같은 결과를 목표로 합니다. 저장할 때는 런타임 전용 구조로 바꾸기 전의 원본을 유지하세요. `--retain-prefill`을 켜면 프롬프트용 BF16 사본을 디코더가 닫힐 때까지 따로 유지합니다.

9~16개 위치는 [8개씩 입력을 읽는 벡터 경로](../../reports/qwen4-gb10/rust.md#qkv가-8개-위치를-넘을-때의-개선)를 자동으로 씁니다. 다음 명령에서 첫 줄은 공개 기록만 검사합니다. 새로 시간을 재려면 이전 PTX를 불러올 수 있게 전체 Git 이력과 빌드, 모델을 준비하고 `RUN`에 새 결과 폴더 경로를 지정하세요.

```bash
python -BES qkv_check.py ../../reports/qwen4-gb10/gb10-01/qkv/vector
mkdir -p "$RUN"
python qkv_bench.py "$CKPT" "$RUN"
python -BES qkv_check.py "$RUN" --write --git
```

### 공유 게이트와 희소 어텐션을 한 워프에서 계산하기

`--rust-gate-kv`를 켜면 40개 층의 공유 전문가 게이트·업과 라우터, 10개 희소 어텐션 층의 키·값과 인덱스 투영에 같은 CUDA Rust 커널을 씁니다. 원래 프롬프트 가중치를 그대로 두고 디코더에 별도 무손실 타일 50개를 만듭니다. `gate_kv_bytes`에 추가 용량을 바이트로 표시합니다. 단일 요청, 초안 검증, 여러 요청에 사용할 수 있습니다. [비교 방법](../../reports/qwen4-gb10/gate-kv-plan.md)에서 출력이 같은지 확인하는 방법과 측정 범위를 설명합니다.

```bash
python generate.py "$CKPT" --profile lossless-plus --mtp-wide --rust-draft \
    --mtp-bits 8 4 --rust-experts --rust-qkv --rust-gate-kv \
    --screen-bits 4 --retain-prefill --jsonl \
    '해시 테이블에서 충돌이 생기는 이유를 쉽게 설명해 줘.'
```

### DFlash2 초안층을 4비트나 8비트로 계산하기

[로컬 DFlash2 가중치](README.md)와 `gb10-binary-draft`가 필요합니다. `--dflash-bits 4`는 초안의 Q·출력 투영과 MLP를 W4A8로 바꿉니다. `--dflash-bits 8`은 W8A8입니다. 가변 길이의 문맥을 처리하는 K·V와 두 코드북은 BF16으로 둡니다. `--rust-draft`는 어휘 검색을 W1A8로 바꾸며 두 기능은 각자 쓸 수 있습니다. 두 옵션 모두 목표 모델의 가중치는 그대로 유지합니다.

```bash
python generate.py "$CKPT" --dflash "$DRAFT" --adaptive --dflash-bits 4 \
    --rust-draft --screen-head --jsonl '반복문과 재귀로 각각 팩토리얼을 구현해 줘.'
```

[비교 계획](../../reports/qwen4-gb10/proposal-plan.md)의 다섯 구성을 한 프로세스에서 교대로 실행할 수 있습니다. [전체 모델과 공개 입력](STREAM.md#같은-질문으로-원본과-목표-모델-실행)을 준비합니다. 아래 명령은 각 경로의 기존 `plain.json`과 개인 캐시를 사용합니다. 결과 폴더 `RUN`은 새로 준비합니다.

```bash
mkdir -p "$RUN/draft-blocks"
for p in lossless-plus compact-fast channel-4; do
    python block_run.py "$CKPT" "$p" "$raw" "$private" "$audit/accelerated" \
        "$DRAFT" "$suite" "$RUN/draft-blocks"
done
python -BES block_check.py "$RUN/draft-blocks" --records "$raw" \
    --prior "$audit/accelerated" --git --write
```

32,768칸을 예약하고 여러 토큰을 검증한다면 [그룹 선택기의 반올림 수정](../../reports/qwen4-gb10/index-order.md)을 포함한 어텐션 패키지를 함께 빌드하세요. 유효 길이가 2,052인 입력에서도 마지막 그룹이 바뀔 수 있습니다.

### 같은 W3 가중치로 전문가 커널 바꾸기

[프리필과 디코딩을 포함한 450문항 비교](../../reports/qwen4-gb10/w3-mma.md)에서 기존 Triton 경로가 더 빨랐습니다. 아래의 `--rust-w3`을 빼면 같은 W3 파일로 기존 경로를 실행합니다. 두 경로는 [양자화한 가중치](../../reports/qwen4-gb10/parity-model.md)를 기준으로 대조했습니다.

```bash
python -Bu generate.py "$CKPT" --cached "$PRIVATE/ring-mid.safetensors" \
    --rust-w3 --mtp-wide --rust-draft --mtp-bits 8 4 --retain-prefill \
    --capacity 2048 --max-new-tokens 128 --jsonl "무지개는 왜 생기나요?"
```

### 전체 어휘에서 다음 토큰을 고르는 CUDA Rust 커널

`--rust-choice`는 한 요청의 Rust MTP7 검증 블록에서만 적용한다. 기존 설정은 그대로 둔다.
전체 어휘를 사용하는 `--spark-1024 bf16` 또는 `--spark-1024 w3`에 붙여 실험할 수 있다.
화면에 표시하는 JSONL의 `choice_calls`는 해당 요청에서 실제로 재생한 횟수다.
`choice_bytes`는 등록된 모든 블록의 타일 결과와 ID 버퍼를 합한 크기다. CUDA 그래프 자체나
모델의 메모리 사용량은 포함하지 않는다.

`[1..1024, 1, 248320]` 모양의 연속 BF16 점수를 읽는다. 원본 점수는 바꾸지 않는다.
각 워프가 256개 중 한 개를 고른 뒤 다른 워프가 970개 타일에서 첫 최댓값의 ID를 복원한다.
부호를 반영한 정수 순위로 음수와 양수를 비교하고 두 0은 동순위로 둔다. 모든 NaN의 순위를
양의 무한대보다 높게 두고 동점은 더 작은 ID로 결정한다. BF16에서 FP32로 정확히 표현되는
유한값의 순서를 유지하면서 타일 내부와 외부의 동점 처리를 두 개의 32비트 비교로 분리한다.

- 준비할 때 특수값을 한 번 검사한다. 매번 실행할 때 참조 ID를 다시 계산하지 않는다.
- 미등록 버퍼, 첫 토큰, EOS 마스킹과 강제 재생에는 기존 경로를 사용한다. 선별 어휘는 지원하지 않는다.
- 전용 그래프는 한 스레드와 한 스트림에서만 재생한다. 저장소가 바뀌면 중단한다.
  직접 `select`를 부르면 독립된 ID를 반환한다. 내부 `lookup` 결과는 다음 재생 전까지 유효하다.

빌드한 패키지로 다음 순서로 확인할 수 있다.

```bash
CHECK_DIR="$(mktemp -d)"
rustc --edition 2021 --test -O src/choice.rs -o "$CHECK_DIR/qwen4-choice-tests"
"$CHECK_DIR/qwen4-choice-tests"
python -m pytest -q tests/test_choice.py
python choice_cost.py choice-cost.json
```

`choice_cost.py`는 폭 1~8, 16, 32, 64, 128, 256, 512, 1024에서 동일한 입력으로
기존 FP32 변환 후 argmax, PyTorch BF16 직접 argmax, CUDA Rust를 비교한다.
각 폭에서 세 경로의 여섯 순열을 전부 사용한다. CUDA 이벤트는 세 구현 모두 그래프 재생으로
측정한다. 별도 호스트 시간에는 실제 호출 경로와 마지막 동기화를 포함한다. 같은 입력을 여러 번
읽으므로 캐시에 들어가는 크기는 특히 유리할 수 있다. 이 마이크로벤치마크로 전체 생성 속도를
추정하지 않는다.

### INT8 어텐션 투영

[같은 W3 모델의 INT8 투영을 16바이트씩 읽는 실험](../../reports/qwen4-gb10/signed.md)에서 검증한 조합입니다. 부호가 있는 8비트 가중치를 가진 100개 어텐션 행렬의 별도 배열을 보관하므로 1,056.25MiB가 더 필요합니다.

```bash
python -Bu generate.py "$CKPT" --cached "$PRIVATE/ring-mid.safetensors" \
    --rust-int8 --rust-w3 --mtp-wide --rust-draft --mtp-bits 8 4 \
    --retain-prefill --capacity 2048 --max-new-tokens 128 --jsonl "무지개는 왜 생기나요?"
```

## 어떤 계산이 바뀌나

| 코드 | 적용 조건과 작업 |
| --- | --- |
| [프리필 복사와 합산](src/device.rs) | 한 요청에 13~32,768개 입력을 넣을 때 전문가별로 토큰을 복사하고, 역순열을 통해 각 토큰의 전문가 출력을 본래의 순서로 합칩니다. |
| [전문가 곱](src/experts.rs) | 8,192개 이하에서 무손실 가중치와 지원하는 32·64행 타일을 쓰는 일부 곱에 적용합니다. 복원한 BF16을 곧바로 `mma.sync`로 전달합니다. 더 긴 입력은 원래의 그룹 행렬 곱을 사용합니다. |
| [행 투영](src/rows.rs) | 다른 요청이나 검증 위치 사이에서 가중치 읽기를 공유합니다. 각 행의 합산은 독립적입니다. `K=2048`은 6행, `K=4096`은 4행부터 사용하며 4비트는 둘 다 6행부터 사용합니다. |
| [동시 요청의 전문가 배정](src/routes.rs) | 같은 전문가의 첫 요청이 최대 8개 위치를 기록하고, 아홉 번째 요청에서 새 묶음을 엽니다. 16개 요청까지는 `gather_jobs`, [17~128개 요청](REQUESTS.md#무손실-전문가로-17128개-묶기)은 무손실 전문가에 `gather_many`를 사용합니다. 17~64개에서 [종료된 행의 전문가 연산을 건너뛰면](REQUESTS.md#종료된-요청의-전문가-연산-건너뛰기) `gather_live`가 진행 중인 요청에만 작업을 배정합니다. |
| [희소 어텐션](../gb10-qwen4-attention/SELECTOR.md) | 긴 첫 입력에서 필요한 FP32 점수만 계산하고 그룹당 1비트로 마스크를 전달합니다. 직접 인덱스를 조회할 때의 순위와 패딩은 보존합니다. |
| [여러 위치의 검증](../gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/suffix.py) | 길이가 다른 각 행에서 읽을 수 있는 키를 따로 고릅니다. Rust로 점수와 최댓값, 확률과 값 행렬 곱을 각각 함께 계산합니다. |
| [긴 입력의 어텐션과 FP32 삼각행렬 풀이](../gb10-qwen4-attention/PREFILL.md) | 한 블록이 32개 쿼리의 그룹 비트를 직접 처리합니다. Gated DeltaNet은 두 64×64 행렬을 함께 만들고 8행 단위의 같은 누적 순서로 풉니다. |
| [MTP 초안](../gb10-binary-draft/src/device.rs) | 256개 가중치의 부호와 FP32 크기 하나로 검색합니다. 테이블은 가중치당 1.125비트입니다. 동적 INT8 입력과 정수 누적을 씁니다. |

[행 투영 선택 코드](torch-ext/gb10_qwen4_lowbit/pairs.py)는 원래의 16개 부분합을 유지합니다. 열을 16칸씩 건너뛰며 FP32로 누적하고 XOR 거리를 8, 4, 2, 1 순서로 줄입니다. 홀수 행을 처리할 때는 투영 내부에서만 빈 칸을 추가하고 결과에서 버립니다. 캐시, 로터리 위치와 생성 개수에는 영향을 주지 않습니다. 넓이가 맞지 않으면 기존 경로를 사용합니다. 12비트 저장 방식의 예외값에는 별도 공간이 필요합니다. 8비트 및 4비트 투영을 쓰는 손실 압축에서는 **같은 압축 가중치를 독립적으로 복원한 모델**을 기준으로 비교합니다.

4비트의 경우 16개 스레드가 여러 출력 채널을 처리하는 [여섯 특수화](src/rows.rs)가 있습니다. `K=2048`에서 7~10행은 2채널, 11~16행은 4채널로 묶습니다. 6행은 QKV에서만 4채널을 씁니다. `K=4096`에서는 7~8행에만 2채널을 씁니다. 같은 K와 출력행 너비에서 입력값을 재사용해도 한 채널의 16개 부분합과 결합 순서는 유지합니다. 행 수에 따라 개선 폭이 다르며 [실측표](../../reports/qwen4-gb10/rust.md#w4에서-한-번에-여러-출력-채널을-계산한-효과)에 느려진 경우도 있습니다.

장치와 소프트웨어 버전, 자료형, 모양과 메모리 배치를 검사합니다. [첫 사용 검사](torch-ext/gb10_qwen4_lowbit/front.py)는 합성 입력에서 비트를 대조해 해당 장치와 CUDA 컨텍스트에서의 사용 가능 여부를 확인합니다. 실제 요청마다 참조 모델을 재실행할 필요가 없습니다. 다른 툴체인이나 하드웨어 및 임의의 입력 전체에 대한 수학적 보증은 제공하지 않습니다.

## 빌드와 결과를 검사하는 순서

1. `python -BES check_ptx.py`로 PTX 버전, SM, 공개 함수의 이름과 인자를 검사합니다. `--build`는 Python과 PTX를 원본 및 Hugging Face 해시 목록과 대조하고, 목록 밖의 파일과 오래된 벤치마크 및 패키지 카드를 검사합니다. `--only`를 생략하면 Triton으로 작성한 RMSNormGated도 검사합니다. `kernels describe-api`에서 찾을 수 있는 주요 함수와 서명도 확인합니다. `--recompile`은 임시 폴더에서 Rust 소스를 다시 컴파일한 바이트와 비교합니다. 목록의 해시는 출처 인증 기능이 없습니다.
2. `python -m pytest -q tests`를 네 패키지에서 각각 실행합니다. [장치 검사](device_check.sh)는 `compute-sanitizer`의 메모리 접근, 초기화, 경합, 동기화 검사를 차례로 수행합니다. CUDA 바인딩이 선택 사항인 드라이버 함수를 탐색하는 동안 생기는 API 반환값 보고만 memcheck에서 끕니다. 경합과 동기화는 축소된 입력을 사용합니다.
3. 다음 실행에 필요한 로컬 파일과 캐시는 [실험 준비](README.md#전체-실험-재현)에서 만듭니다. `RUN`은 결과를 저장할 새 디렉터리, `raw`는 동일한 기준 모델 및 환경 기록을 담은 디렉터리입니다. 측정할 때 다른 GPU 작업을 중단합니다.

```bash
bash device_check.sh
python lane_bench.py "$CKPT" "$RUN/channels" --records "$raw"
python -BES lane_check.py "$RUN/channels" --records "$raw" --git --write
python front_bench.py "$CKPT" "$RUN/front/front.json" --records "$raw"
python -BES front_check.py "$RUN/front" --records "$raw" --git --write
python qsa_bench.py "$RUN/selector/selector.json" --records "$raw"
python -BES qsa_check.py "$RUN/selector" --records "$raw" --git --write
python tile_bench.py "$RUN/prefill" --records "$raw"
python -BES tile_check.py "$RUN/prefill" --records "$raw" --git --write
python prompt_bench.py "$CKPT" "$RUN/prompt/prompt.json" --records "$raw"
python -BES prompt_check.py "$RUN/prompt" --records "$raw" --git --write
```

- [행 투영 실험](lane_bench.py)은 실제 8개 층의 QKV·Z·출력 투영과 합성 활성값을 사용합니다. 3개 저장 형식 × 3개 투영 × 16개 행 수를 시험합니다. 참조는 독립 복원 가중치에 행 하나씩 적용한 BF16 선형 연산입니다. 현재 스크립트는 `prior`(이전 GEMV), `single`(16개 스레드당 1채널), `candidate`(조건부 2 또는 4채널)의 가능한 여섯 순서를 두 번씩 순환합니다. 같은 경로를 호출하는 작은 행 수도 표에 남깁니다.
- [프리필 실험](front_bench.py)은 실제 라우팅과 가중치로 전문가 경로를 검사합니다. [그룹 선택 실험](qsa_bench.py)은 점수, 마스크와 캐시 계층을 분리합니다. [어텐션과 연립방정식 실험](prompt_bench.py)은 같은 본문으로 실행한 실제 첫 층과 마지막 층의 입력을 대조합니다. CUDA 그래프를 재생한 연산 지연 시간과 전체 요청의 처리량은 별도로 비교합니다.
- 전체 모델은 [MTP 제안 검색 실험](../../reports/qwen4-gb10/rust-plan.md)과 [서로 다른 문맥 길이 및 동시 요청 실험](../../reports/qwen4-gb10/concurrency-plan.md)을 따릅니다. 검증 단계에서만 로짓과 캐시를 수집하며, 속도 측정에서는 생성 ID의 일치 여부를 다시 확인합니다.

### 모델을 받지 않고 HF 패키지 확인하기

[빌드한 네 패키지](#부호-1비트로-mtp-후보를-검색하려면)를 같은 디렉터리 구조에 둡니다. GB10에서 아래 명령을 실행하면 합성 입력으로 실제 배포 파일을 실행합니다. 각 준비 함수는 측정을 시작하기 전에 커널과 독립 계산의 BF16 비트 또는 마스크 전체를 대조합니다. 기준값을 계산하는 `verify_*` 함수 안에 비교나 호스트 동기화를 넣으면 기준 시간에 그 비용이 더해집니다. 비교는 준비 단계에서 끝냅니다.

```bash
python -BES check_ptx.py --build
for pkg in gb10-rmsnorm-gated gb10-qwen4-attention gb10-qwen4-lowbit gb10-binary-draft
do
    (cd "../$pkg" && HF_HUB_OFFLINE=1 kernels benchmark ./build --iterations 25 --warmup 5) || exit 1
done
```

| 패키지 | 비교하는 연산 | 기준 |
| --- | --- | --- |
| [RMSNormGated](../gb10-rmsnorm-gated/benchmarks/benchmark.py) | 32행과 8,192행에서 단일 실행 커널 | 정규화와 가중치 적용 직후 각각 BF16 반올림 |
| [어텐션](../gb10-qwen4-attention/benchmarks/benchmark.py) | 길이 49·4,096의 단일 쿼리, 길이 4,097의 그룹 선택 | PyTorch SDPA, 네 헤드의 FP32 점수로 완성된 그룹을 최대 512개 선택하고 마지막 미완성 그룹까지 넣은 인과 마스크 |
| [전문가](benchmarks/benchmark.py) | 한 위치의 무손실 두 종류와 W3·W4 게이트 및 업 투영 | 미리 선택한 전문가 8개의 BF16 가중치로 계산한 `torch.bmm`. W3·W4는 해당 형식으로 양자화했다가 복원한 가중치 |
| [질의와 출력 투영](benchmarks/benchmark.py) | QKV와 Z 결합 3·7·16개, 질의 3개, 입력 차원 4,096의 출력 1·8개 위치 | 한 위치씩 실행한 투영의 BF16 원시 비트 |
| [선형 어텐션과 공유 투영](benchmarks/benchmark.py) | QKV 3·16개 위치, 공유 게이트·라우터 3개 위치, KV와 인덱스 8개 위치 | 한 위치씩 실행한 투영의 BF16 원시 비트 |
| [W4 출력 색인](benchmarks/benchmark.py) | 전체 어휘에서 동점 두 개와 난수 입력 한 개 | 종료 토큰 허용·금지 시점의 첫 최댓값 ID와 남긴 점수의 비트 |
| [초안](../gb10-binary-draft/benchmarks/benchmark.py) | W1A8 검색, W4A8 게이트·업, W8A8 다운과 MTP 쿼리 | 가중치의 부호·정수와 스케일을 준비 단계에서 계산하고 활성값은 호출할 때마다 양자화하는 PyTorch 구현 |

전문가의 `rust_exponents`는 전체 256개가 들어갈 크기의 텐서를 만들고 8개를 선택합니다. 다른 세 조건은 가중치 8개만 만듭니다. 반복 시 선택과 입력이 고정되므로 캐시 효과가 있습니다. 형식끼리의 비교에는 [레이어를 바꿔 가며 측정한 결과](../../reports/qwen4-gb10/rust.md#같은-활성값과-전문가를-사용했을-때)를 사용합니다. 위 13개 항목의 CLI 배율로 전체 모델의 개선폭을 추정하면 안 됩니다.

기본 CLI와 두 리비전의 수정안을 대조한 [결과와 재현 절차](../../docs/hf-benchmark-bits.md)를 확인할 수 있습니다.

## 초안 검색과 전체 모델 분리 측정

[공개 입력과 원본 디코더 준비](STREAM.md#같은-질문으로-원본과-목표-모델-실행)에 따라 `audit`, `raw`, `private`, `suite`를 지정합니다. `lossless-plus` 캐시와 `public-reference.json`이 필요합니다. 네 패키지를 같은 커밋에서 빌드합니다. `--git`은 측정한 스크립트와 빌드 커밋을 대조합니다. 원본 은닉 상태를 이미 수집했다면 `head_inputs.py`는 생략합니다.

```bash
umask 077
head_dir="$RUN/head"
mkdir -p "$head_dir" "$RUN/search"
python head_inputs.py "$CKPT" "$private/native-head.safetensors" --records "$raw"
python retrieval_bench.py "$CKPT" "$private/native-head.safetensors" \
  "$head_dir/retrieval.json" --records "$raw"
python -BES retrieval_check.py "$head_dir" --records "$raw" --git --write
python search_run.py "$CKPT" "$raw" "$private" "$audit/public-reference.json" \
  "$suite" "$RUN/search/alternating.json"
python -BES search_check.py "$RUN/search" --public-control "$audit/public-reference.json" \
  --records "$raw" --git --write
```

[실제 은닉 상태를 쓴 표](../../reports/qwen4-gb10/rust.md)는 한 묶음의 어휘 점수 계산만 잽니다. [전체 생성](search_run.py)은 한 프로세스에서 목표 모델을 유지하고 W2와 W1A8을 A B B A B A A B 순으로 바꿉니다. 두 조건에서 모두 `--mtp-auto --screen-head`를 사용합니다. 제안이 바뀌면 검증 폭과 목표 모델 호출 횟수도 바뀔 수 있습니다. 네 회차의 모든 응답을 각각 원본과 비교합니다. 속도 비교에는 로드와 그래프 준비를 포함하지 않습니다.

초기 W1A8의 반올림 오류는 [과거 두 PTX를 고정한 재현 실험](../../reports/qwen4-gb10/rust.md#실제-입력에서-드러난-반올림-차이)에서 다룹니다. 해당 실험을 다시 실행하려면 [검사기 추가 시점](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/aaac9d22cf41af7e977468a35e574ab631b49cbd)의 소스와 패키지를 사용합니다. 최신 커밋에서는 `python -BES rounding_check.py --git`로 공개 기록을 검사할 수 있습니다.
