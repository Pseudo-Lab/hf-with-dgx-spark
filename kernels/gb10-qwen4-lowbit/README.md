# GB10에서 Qwen 4를 압축해 실행하기

[CUDA Rust 빌드와 검사](CUDA-RUST.md) · [8·32슬롯 W3 전문가 커널](../../reports/qwen4-gb10/w3-routes.md) · [W3 H16 실행과 대조](H16.md) · [평균 4비트 이하 W3·P4 혼합 모델](../../reports/qwen4-gb10/blend4.md#gb10에서-사용하기) · [P4 전체 모델 최초 압축 시간 3.88배 단축](../../reports/qwen4-gb10/packing.md) · [가중치 32개를 16바이트에 담는 CUDA Rust 전문가](../../reports/qwen4-gb10/microscale.md) · [동시 요청과 32K 문맥](REQUESTS.md) · [출력층 선별](SCREENING.md) · [무손실 속도와 정확성](../../reports/qwen4-gb10/stream.md) · [다중 토큰 검증 재현](STREAM.md) · [전체 모델 실험](../../reports/qwen4-gb10/lowbit.md) · [채널별 비트 배분](../../reports/qwen4-gb10/quantization.md) · [압축 부위별 민감도](../../reports/qwen4-gb10/sensitivity.md) · [측정 기록](../../reports/qwen4-gb10/gb10-01/lowbit) · [커널 카드](CARD.md) · [동적 길이 어텐션](../gb10-qwen4-attention/README.md)

**원본 출력이 중요하면 기본값을 사용하세요.** [실행기](generate.py)는 Qwen4-35B-A3B의 40개 텍스트 디코더 층에서 원래 BF16 비트를 복원하는 `lossless-plus`를 선택합니다. 저비트 실험은 프로필이나 변환 파일을 직접 지정해야 실행됩니다. 양자화된 모델은 같은 가중치를 BF16으로 따로 복원해 검증합니다. 원본과 답이 달라질 수 있습니다.

**이전 버전의 `--mapped-pack`과 `--mapped-grams`를 사용하지 마세요.** [전문가 행렬을 검사한 결과](../../reports/qwen4-gb10/mapped-pack.md) 일부 실행에서 생성 ID가 같아도 로짓과 캐시가 달랐습니다. 해당 경로로 만든 가중치를 재사용하지 말고 원본을 다시 로드하세요. 일반 실행은 두 옵션을 모두 생략하면 됩니다. 새 빌드는 전문가와 n-gram 모두 CPU가 파일에서 읽은 뒤 GPU에 전달합니다.

## 첫 실행

테스트 환경은 Linux aarch64의 NVIDIA GB10 한 대, 드라이버 580.196.07, Python 3.12.14, PyTorch 2.14.1+cu130, Triton 3.8.0, cuBLAS 13.1.1.3, Transformers 5.27.1입니다. 기본 SDPA 및 자동 전문가 디스패치를 사용합니다. FLA와 causal-conv1d 확장은 설치하지 않습니다. 다른 연산 순서가 사용될 수 있는 환경에서는 전용 경로가 실행을 거부할 수 있습니다.

저장소 루트에서 시작합니다. Git, GCC, Docker와 uv가 필요합니다. 같은 가상환경이 이미 있으면 생성 단계를 건너뛰세요. 아래 빌드는 고정한 Hugging Face kernel-builder 0.19.1을 사용하고 패키지를 로컬에 둡니다. Hub의 KREW 저장소에 게시하지 않습니다.

```bash
uv venv --managed-python --python 3.12.14 .venv
source .venv/bin/activate
uv pip install -r kernels/gb10-rmsnorm-gated/requirements.txt \
  'nvidia-cublas==13.1.1.3' 'pyarrow==22.0.0'
cd kernels/gb10-qwen4-lowbit
../gb10-rmsnorm-gated/build.sh
../gb10-qwen4-attention/build.sh
./build.sh
python -m pytest -q tests
kernels benchmark ./build --iterations 100 --warmup 30
```

원본 가중치 33개 샤드와 설정, 호환 토크나이저를 한 번 받습니다. 아래 경로는 기본 Hub 캐시를 가정합니다. 캐시 위치를 바꿨다면 `hf download`의 마지막 출력 경로를 `CKPT`로 사용하세요.

```bash
rev=c93e56b88723044caa5fb44d752795e41f7a0cc8
hf download Qwen/Qwen4-35B-A3B --revision "$rev" \
  --include '*.safetensors' --include 'model.safetensors.index.json' \
  --include 'config.json' --include 'generation_config.json' \
  --include 'tokenizer-compat/*' --max-workers 5
export CKPT="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}/models--Qwen--Qwen4-35B-A3B/snapshots/$rev"
python generate.py "$CKPT" '프리필과 디코딩의 차이를 두 문장으로 설명해 줘.' \
  '두 단계의 속도는 어떻게 재면 좋을까?' --max-new-tokens 128
```

한 프로세스에서 입력마다 새 상태를 만들고 그래프는 재사용합니다. 프롬프트를 생략하면 표준 입력 전체를 한 질문으로 읽습니다. `--jsonl`을 붙이면 토큰 ID, EOS 여부, 디코딩한 답변과 각 요청의 실행 초를 기록합니다. 첫 실행에는 모델을 불러오고 압축하는 시간과 커널 검사 및 그래프 준비 시간이 추가됩니다.

### DGX Spark 한 대에서 바로 실행하기

같은 한 건의 질문에 [두 가지 설정](spark_profile.py)을 쓸 수 있습니다. 이 문서의 빌드와 체크포인트가 필요합니다. [실제 CLI 검증 기록](../../reports/qwen4-gb10/basalt-speed.md#두-명령으로-재현하기)도 함께 보세요.

```bash
python generate.py "$CKPT" --spark bf16 'DGX Spark에서 추론 처리량을 어떻게 잴까?'
python generate.py "$CKPT" --spark w3 'DGX Spark에서 추론 처리량을 어떻게 잴까?'
```

- **`bf16`**은 원본 가중치를 무손실로 저장하고 사용 시점에 복원합니다. n-gram 표는 CPU가 읽어 GPU에 복사합니다. 이 구현으로 다시 빌드한 뒤 실행하세요.
- **`w3`**은 전문가를 3비트로 양자화한 `ring-mid`를 만듭니다. 별도의 보정 데이터가 필요 없습니다. [BF16과 답이 달라질 수 있습니다.](../../reports/qwen4-gb10/basalt-speed.md) 재사용하려면 첫 실행 때 새 파일 이름을 `--save-cache /경로/ring-mid.safetensors`로 지정하고 이후에 같은 파일을 `--cached`로 읽습니다. 입력 가중치와 같은 리비전에서 만든 `ring-mid` 파일을 쓰세요.
- 두 설정 모두 한 요청씩, 문맥 용량 32,768개, 기본 출력 상한 128개입니다. 길게 생성하려면 `--max-new-tokens`를 늘립니다. CUDA 그래프 생성과 합성 입력 검사는 모델을 준비할 때 실행합니다. 생성 중에는 전체 어휘에서 답을 확인하며 같은 토큰을 PyTorch로 따로 계산해 대조하지 않습니다. 기본적으로 시스템용 20GiB를 남기도록 할당량을 제한합니다. 실행 전 다른 모델을 종료하고 여유 메모리를 확인하세요.
- [긴 입력을 한 옵션으로 실행](../../reports/qwen4-gb10/value-panels.md#긴-입력을-한-옵션으로-실행하기)하려면 `--spark-long bf16` 또는 `--spark-long w3`를 사용하세요. 8키 단위의 어텐션, 32행 혼합층 투영, DeltaNet 패널 처리가 함께 켜집니다. W3는 원본과 다른 답을 낼 수 있습니다. `python generate.py "$CKPT" --spark-long bf16 --max-new-tokens 512 < "$PROMPT"`처럼 긴 UTF-8 입력 파일을 넘길 수 있습니다.
- `--spark-1024 bf16 --bf16-prefill staged` 또는 `--spark-1024 w3`에 `--grouped-query-prefill --prompt-heads --delta-panels`를 추가하면 [긴 입력을 위한 세 커널](../../reports/qwen4-gb10/grouped-query.md)을 쓸 수 있습니다. 첫 옵션은 2,048토큰을 넘을 때 키와 값을 쿼리 8개가 공유합니다. 두 번째는 6,145~32,768토큰에서 길이마다 첫 호출로 누적 순서를 검증합니다. 세 번째는 DeltaNet의 작은 행렬을 나눠 풀며 `--inline-decay`를 포함합니다. 38토큰 대화에서는 기존 조합이 더 빨랐습니다.
- `--spark-1024 bf16 --bf16-prefill staged`로 긴 입력의 혼합층과 전문가 연산을 함께 가속합니다. [한국어 요청 6개](../../reports/qwen4-gb10/hf-prefill.md)에서 생성 ID와 로짓, 캐시가 원본과 같았고 전체 처리량은 +22.40%였습니다. 38토큰 대화의 첫 토큰 처리량은 -4.00%입니다. `fused`로 지정하면 기존 전문가 경로를 유지합니다.
- `--spark-1024`에 `--short-residual both`를 더하면 1~8행의 잔차 연결과 혼합층에 CUDA Rust 커널을 적용합니다. [두 설정을 번갈아 측정한 결과](../../reports/qwen4-gb10/short-residual.md)에서 W3 대화 +1.04%, 설명문 +1.01%, JSON -0.17%였습니다. `norm`이나 `mixer`로 한 변경만 선택할 수 있습니다.
- `--spark-1024 bf16` 또는 `--spark-1024 w3`는 [반복되는 구조를 최대 1,024개 위치로 확인](../../reports/qwen4-gb10/spark-1024.md)합니다. `--spark` 대신 하나를 선택하세요. 두 설정 모두 첫 실행 비용과 메모리가 늘어납니다. 반복 JSON을 처리할 때는 [처리 건수별 시간](../../reports/qwen4-gb10/spark-start.html)을 확인하세요. W3에는 같은 `--cached` 파일을 쓸 수 있습니다.
- [새 CLI 프로세스에서 코드 작업 세 건](../../reports/qwen4-gb10/product-launch.md)을 처리할 때는 검증 폭 1,024 → 128행으로 BF16의 마지막 응답 도착 시간이 두 회차 합계 295.223 → 191.895초, W3는 169.069 → 96.616초로 줄었습니다. 두 경로 모두 기준 출력·로짓·캐시가 일치했지만 128행에서 초안 제안 이력은 세 요청 중 두 건이 달랐습니다. [전체 옵션](../../experiments/qwen4-products/launch_plan.py)은 `--spark`와 `--cycle-width 128`을 사용합니다. 오래 실행하는 서버의 기본 폭을 이 세 요청만으로 바꾸지는 않습니다.
- `--spark-1024`에서 [전문가 작업 순서와 묶음 크기](../../reports/qwen4-gb10/spark-1024.md#같은-토큰을-전문가별로-묶어-검증하기)를 바꿀 수 있습니다. BF16과 W3 모두 `--ranked-jobs`는 기존 작업 순서를 유지하고, `--expert-major`는 전문가 번호순으로 32행씩, `--expert-64`는 번호순으로 최대 64행씩 처리합니다. 세 옵션 중 하나만 고르세요. `--bf16-tile-vectors`는 BF16의 32행 순번 계산에 활성값 벡터 읽기를 더합니다. 전문가 번호순 모드와 함께 쓸 수 없습니다.
- 반복 JSON에 [함께 적용해 검증한 명령 옵션](../../reports/qwen4-gb10/spark-1024.md#전문가-배치와-어텐션어휘-준비를-함께-바꾼-결과)은 BF16에서는 `--spark-1024 bf16 --expert-64 --bf16-panel prepared --prepare-vocab`, W3에서는 `--spark-1024 w3 --fast-preflight --expert-64 --prepare-int8 --prepare-vocab`입니다. 준비 후 각각 931.21토큰/초, 1,282.53토큰/초를 기록했습니다. 두 모델 모두 자기 기준과 생성 ID, 전체 로짓, 캐시가 같습니다. [시작 비용과 메모리](../../reports/qwen4-gb10/spark-start.html#plans)도 함께 확인하세요.
- 두 모델에서 `--prepare-vocab`으로 출력층 970MiB를 미리 복원합니다. W3는 `--prepare-int8`으로 어텐션 투영을 추가로 준비합니다. [어텐션과 어휘를 합쳐 3,370MiB를 더 유지한 실험](../../reports/qwen4-gb10/spark-1024.md#어텐션과-어휘-가중치를-미리-펼치면-얼마나-빨라지나)에서 JSON 처리량은 BF16 +7.59%, W3 +4.47%였습니다. `--expert-64`와의 조합은 이 수치에 포함되지 않습니다.
- BF16에서는 `--bf16-panel compact`로 128개 위치의 어텐션 투영에 기존 압축 타일을 쓸 수 있습니다. `--bf16-panel prepared`는 미리 배치한 BF16 사본을 2,400MiB 더 유지합니다. 두 형식 모두 워프 하나가 출력 8채널의 입력값을 공유합니다. `--fast-preflight`는 `--spark-1024`에서 시작 검사 결과를 모아 읽습니다. 첫 호출부터 계산한 시간과 이후 처리량을 따로 비교하세요.
- `--spark w3 --linked-shared`는 [공유 전문가의 여러 행을 함께 계산](../../reports/qwen4-gb10/basalt-speed.md#공유-전문가까지-묶은-w3-명령)합니다. JSON 200항목을 생성한 W3 결과를 재현하려면 두 옵션을 함께 씁니다.
- 두 설정 모두 `--reuse-preflight`로 [시작 검사의 중복 실행](../../reports/qwen4-gb10/basalt-speed.md#시작-검사에서-중복-계산-줄이기)을 줄일 수 있습니다. 모든 수락 길이를 검사하면서 검증 연산을 반복하는 횟수는 줄입니다. 일회성 실행에서 측정한 이득입니다.
- `--spark bf16`의 [페이지 미리 읽기와 별도 스트림](../../reports/qwen4-gb10/mapped-grams.md#첫-레이어를-계산하는-동안-n-gram을-준비하면)은 `--graph-grams recent --ahead-grams`로 함께 켭니다. 대화·JSON·산문 9,736토큰의 첫 실행 시간은 기본, 미리 읽기, 별도 스트림 순으로 57.786 → 44.908 → 44.146초였습니다. 보조 스트림은 입력의 마지막 두 토큰과 이번 후보만 읽습니다. 작업 중 체크포인트를 교체하지 마세요.
- `--device-preflight`는 [검증 그래프의 기준 계산을 공유하고 CUDA Rust로 비트를 비교](../../reports/qwen4-gb10/preflight.md#12개-검증-그래프가-같은-기준-계산을-공유하면)합니다. `--share-preflight`는 같은 기준을 공유하고 기존 비교 방식을 씁니다. 각 그래프의 중간 버퍼를 유지하므로 시작할 때 여유 메모리가 필요합니다. 두 옵션 모두 `--reuse-preflight`를 포함합니다.
- `--linked-rows rope`는 한 번에 여러 위치의 회전 위치 임베딩(RoPE)을 계산합니다. `--linked-rows fused`는 같은 위치 계산에 잔차 덧셈과 RMSNorm을 묶은 CUDA Rust 커널을 추가합니다.
- `--qsa-bands`는 32K 캐시에서 128개 위치를 검증할 때, 현재 길이와 검증 폭의 합에 따라 동시에 처리하는 쿼리를 16개, 8개, 4개, 2개로 조절합니다. 구간 상한은 2,560, 5,632, 9,216입니다. 순위에 따라 읽을 키와 값은 그대로 유지합니다. 두 중간 구간의 그래프를 추가로 준비하므로 시작 시간과 메모리가 늘 수 있습니다.

### 비교 전 입력 파일 확인

[검사기](check_checkpoint.py)는 같은 [원본 파일 목록](fixtures/velo.json)을 사용해 실행에 필요한 41개 파일을 확인합니다. 33개 샤드와 설정·인덱스·호환 토크나이저 8개입니다. 절대 경로나 캐시 폴더 이름에 의존하지 않고 CPU에서 동작합니다. 새로 내려받거나 다른 사람의 장비에서 재현할 때 전체 검사를 한 번 실행할 수 있습니다.

```bash
# kernels/gb10-qwen4-lowbit 에서 실행
python3 -BES check_checkpoint.py "$CKPT"
```

- 전체 검사는 113,670,774,138바이트를 읽어 개별 파일의 SHA-256 또는 Git 블롭 ID를 대조합니다. 원본을 바꾸지 않고 네트워크를 쓰지 않습니다. GPU 시간 측정과 분리하세요.
- 빠른 검사에는 `--headers-only`를 붙입니다. 작은 파일과 샤드별 크기, 헤더의 해시, 인덱스와 텐서 이름, 저장 구간을 확인합니다. BF16 텐서 1,463개와 I64 3개, 데이터 113,646,523,896바이트가 예상값입니다. 같은 크기인 가중치의 비트 한 개가 달라져도 이 검사는 통과할 수 있습니다.
- 파일 내용이 같아도 하드웨어, 정밀도 설정이나 PyTorch 버전에 따라 결과가 달라질 수 있습니다. [커널 연결과 로짓 대조](../../docs/hf-snapshot.md)도 함께 확인하세요.

### 네 패키지의 CUDA Rust 조합으로 확인하기

기본 빌드 세 개에 이진 초안 검색 패키지를 더합니다. `--rust-mtp7`은 한 번에 요청 하나를 처리합니다. 여러 질문을 넘기면 각각 새 문맥에서 순서대로 답합니다.

```bash
bash ../gb10-binary-draft/build.sh
python -BES check_ptx.py --build
export HF_HUB_OFFLINE=1
out=$(mktemp)
python generate.py "$CKPT" --rust-mtp7 --max-new-tokens 64 --jsonl \
  '행렬의 전치 연산을 두 문장으로 설명해 줘.' \
  'Show a Python function that sums all even numbers from 1 to n.' > "$out"
python -BES verify_example.py --chat "$out"
```

두 요청의 출력 파일 경로는 `$out`입니다. `--chat`은 기록한 토큰 ID, 답변, 종료, 후보 수와 실행 설정을 확인합니다. 요청 시간 세 항목은 건너뜁니다. 질문이나 생성 길이를 바꾼 결과에는 이 검사를 적용할 수 없습니다. 다른 질문은 `python generate.py "$CKPT" --rust-mtp7 '질문'`으로 실행하세요.

[모델 카드](CARD.md#sharing-projections-across-verification-positions)의 합성 입력도 독립적으로 확인할 수 있습니다. 첫 명령은 로컬 패키지만 로드해 ID 전용과 전체 로짓 경로를 검사합니다. 둘째 명령은 원본 모델만 로드해 같은 지문을 검사합니다. 두 명령 모두 가중치가 필요합니다.

```bash
python verify_example.py "$CKPT"
python verify_example.py "$CKPT" --reference
```

`--rust-attn-proj`를 추가하면 [같은 두 질문의 응답에 변화가 있는지](CUDA-RUST.md#qkv와-z를-한-번에-계산하려면) 확인할 수 있습니다.

`--rust-mtp7`은 [개별 옵션 여덟 개](CUDA-RUST.md#공유-게이트와-희소-어텐션을-한-워프에서-계산하기)를 함께 켭니다. 목표 가중치를 무손실로 보존하고 체크포인트에 포함된 MTP 초안, 출력 후보 선별과 프리필 사본을 사용합니다. 그래프와 사본을 위한 추가 메모리가 필요합니다. 실제 채택 수와 속도는 질문에 따라 달라집니다.

긴 문서의 끝부분을 여러 번 수정한다면 `with runner.reuse_expert_rows() as counts:` 안에서 요청을 순서대로 실행할 수 있습니다. 첫 입력의 전문가 행을 유지합니다. 한 사용자의 세션에서만 사용하고 프리필 그래프와 함께 사용하지 마세요. [두 가중치의 검증 기록과 추가 메모리](../../reports/qwen4-gb10/expert-rows.md)를 참고하세요.

고정 길이 입력을 자주 처리하면 [입력 그래프의 준비 시간과 회수 횟수](../../reports/qwen4-gb10/prefill-graph.md)를 확인하세요. `--prefill-graph 49`는 템플릿 적용 후 정확히 49토큰인 입력에 사용합니다. 옵션을 반복해 길이별로 등록할 수 있습니다. 13~2,048토큰 안에서 한 번에 한 요청을 받습니다. [P4와 W3·P4 혼합 모델의 결과](../../reports/qwen4-gb10/prefill-graph.md#p4와-w3p4-혼합-모델)에서 49토큰은 준비 비용 회수에 46~60회가 필요했고 1,536·2,048토큰 일부 설정은 이득이 없었습니다.

같은 길이의 입력을 반복한다면 `--spark-1024 bf16 --bf16-prefill staged --prompt-routes --prefill-graph 256`으로 그래프를 준비할 수 있습니다. W3는 `--spark-1024 w3 --prompt-routes --prefill-graph 256`을 씁니다. 템플릿을 포함한 입력 ID 수가 정확히 맞을 때 재생합니다. [DeltaNet 준비 커널을 결합한 재생 측정값](../../reports/qwen4-gb10/hf-routes.md#deltanet-준비-커널을-유지한-그래프-재생)에서 256토큰은 BF16 27건, W3 62건으로 준비 시간을 상쇄했습니다. 2,048토큰은 직접 실행보다 각각 7.23%, 0.80% 단축됐지만 준비비를 회수하려면 약 96건, 765건을 같은 길이로 처리해야 합니다. 드물게 쓰는 길이는 그래프를 미리 만들지 않아도 됩니다.

### 한 번에 여러 토큰 검증하기

`generate.py`는 273개 투영을 모두 패킹할 수 있는 모델에 기본으로 `stream`을 적용합니다. `--engine classic`을 주면 이전 단일 토큰 경로로 돌아갑니다. 두 경로의 그래프와 가중치 배열이 다르므로 변환 파일은 재배열 전에 저장합니다. 초안 모델은 다음처럼 직접 선택해야 합니다.

```bash
python generate.py "$CKPT" --engine stream --mtp 2 --jsonl \
  '파이썬으로 안정 정렬을 설명하는 간단한 예제를 보여 줘.'

draft_rev=162f0a55c9d0649a91eaf7d4514df15f6c5c95c8
DRAFT="$(hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision "$draft_rev" --include 'model.safetensors' --quiet)"
python generate.py "$CKPT" --engine stream --dflash "$DRAFT" --adaptive --jsonl \
  '장기 기억과 단기 기억은 어떻게 다를까?'

flux="$(hf download SJTU-DAI-Sys/Qwen4-35B-A3B-DFlux \
  --revision 0472de7712b894087f2fa9b59d8a9f6ae3cac2c4 --include model.safetensors --quiet)"
python generate.py "$CKPT" --engine stream --profile channel4 --capacity 2048 \
  --dflux "$flux" --dflux-bits 4 --retain-prefill --rust-int8 --rust-ple --rust-delta \
  --max-new-tokens 128 --jsonl '두 딕셔너리를 키 순으로 합치는 예를 보여 줘.'
```

- `--mtp 1`부터 `--mtp 3`까지는 원본 체크포인트의 MTP 가중치 31개를 읽습니다. `--dflash`는 5개 층의 출력에서 얻은 특징과 별도 [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) 가중치를 씁니다. 단일 파일의 SHA-256을 확인하며 외부 저장소의 Python 코드는 실행하지 않습니다.
- `--rust-experts`는 `lossless-plus`에서 원본 전문가를 비트 손실 없이 다시 저장합니다. `--mtp-bits 8 4`는 CUDA Rust에서 초안의 Q와 출력만 W8A8, 초안의 라우팅 전문가만 W4A8로 바꿉니다. [실행과 검증](CUDA-RUST.md#전문가-가중치를-무손실로-줄이고-초안-생성만-정수화하기)에서 켜는 방법을 확인하세요.
- [`--dflux DIR`](../../reports/qwen4-gb10/dflux.md)는 별도의 [DFlux 가중치](https://huggingface.co/SJTU-DAI-Sys/Qwen4-35B-A3B-DFlux/tree/0472de7712b894087f2fa9b59d8a9f6ae3cac2c4)를 씁니다. `gb10-binary-draft`가 필요합니다. 단일 요청, 2,048개 위치에서 7개를 제안하고 1·2·3·5·7개를 검증합니다. W1A8로 후보를 찾은 뒤 CUDA Rust로 앞 토큰에 따른 점수 보정을 합니다. `--dflux-bits 4`나 `8`로 초안 블록의 Q·출력과 MLP도 압축합니다. 생략하면 이 투영은 BF16입니다. 예제의 목표 모델은 손실이 있는 `channel4`입니다.
- DFlux의 [`--dflux-cost`](../../reports/qwen4-gb10/dflux-decision.md#dflux-비용률-재현)는 후보 한 자리를 더 검증하는 비용을 퍼센트로 지정합니다. 4·8·20·24 중 기본값은 8입니다. `--draft-ko-prefix 65536`을 추가하면 초안에서 한글을 포함한 72,480행만 검색합니다. 목표 모델은 그대로 전체 어휘를 씁니다.
- [`--dflux-compact-kv`](../../reports/qwen4-gb10/dflux-kv.md)는 8행 고정 초안에서 채운 위치 수에 따라 5개 그래프 중 하나를 선택합니다. 임시 8칸을 제외한 KV 한도는 128·256·512·1,024·2,048입니다. `--dflux DIR`이 필요합니다.
- [`--dflux-shared-graph`](../../reports/qwen4-gb10/dflux-decision.md#단일-그래프-실행과-검증)는 DFlux 초안의 컨텍스트를 고정된 8행 그래프 하나로 처리합니다. 같은 토큰을 몇 개씩 확정했는지에 따라 다음 후보가 달라지는 현상을 검사할 때 사용하세요. 단일 요청, 용량 2,048에서 `--dflux DIR`와 함께 지정합니다.
- `--dflash-bits 4` 또는 `--dflash-bits 8`은 DFlash2의 초안층을 정수 텐서 코어로 실행합니다. `--rust-draft`로 초안 어휘 검색도 바꿀 수 있습니다. [준비와 검증 절차](CUDA-RUST.md#dflash2-초안층을-4비트나-8비트로-계산하기)를 따릅니다.
- 고정 `--dflash-depth`는 1~7이고 기본은 7입니다. `--adaptive`는 7개를 예측한 뒤 남은 캐시와 초안 확신도에 따라 1·2·3·5·7개를 검증합니다. 여러 폭의 그래프를 준비하므로 초기 비용이 큽니다. 동시에 두 초안 모델을 사용할 수 없습니다.
- `--mtp-auto`는 확신도에 따라 1~5개를, [`--mtp-wide`](CUDA-RUST.md#mtp-후보를-일곱-개까지-검증하려면)는 1~7개를 제안합니다. [별도 패키지](CUDA-RUST.md)를 빌드한 뒤 `--rust-draft`를 함께 사용하면 MTP 후보를 W1A8로 찾습니다. 기본값은 2비트 초안 검색입니다. `--screen-head`는 무손실 그리디 출력층에서 안전하게 제외할 수 있는 행을 줄입니다. 반환하는 모든 토큰은 목표 모델의 전체 어휘에서 고릅니다. 일치하는 접두부와 첫 보정 토큰 또는 추가 토큰만 반환합니다. 그래서 `matches`는 반환 토큰 수와 다릅니다. `proposals`는 예측한 수, `verified_proposals`는 실제 검증에 넘긴 수입니다.
- `--thinking`은 채팅 템플릿의 추론 옵션을 켭니다. 기본은 끔입니다. `--jsonl`의 `ttft_seconds`는 첫 요청 직전부터 첫 생성 토큰까지의 시간으로 가중치 로딩과 그래프 준비를 제외합니다. `decode_tok_s`는 나머지 토큰 수를 첫 생성 토큰과 마지막 생성 토큰의 시각 차로 나눕니다. 한 토큰으로 끝나면 `null`입니다.

입력의 같은 표현을 일괄 치환한다면 `--rust-mtp7 --rust-attn-proj --repeat-edits`를 지정할 수 있다. 확정된 답의 변경을 다음 후보에 반영한 후 원본 모델로 검증한다. [9건의 결과와 실행 방법](../../reports/qwen4-gb10/repeat-edits.md)에서 부분 치환 시 생기는 감속도 확인할 수 있다.

W3(`--profile ring-mid --rust-w3`)와 P4(`--profile microscale`)에서도 `--engine stream --mtp-wide --rust-draft --mtp-bits 8 4 --retain-prefill`에 `--prompt-lookup` 또는 `--prompt-lookup-127`을 더할 수 있다. [12개 요청 및 배치 17의 결과](../../reports/qwen4-gb10/packed-lookup.md)를 참고한다. 여러 요청에 초안 없이 `--prefill-group 8 --refill --compact-tail`을 적용하려면 [W3와 P4의 50슬롯 명령](REQUESTS.md#w3와-p4도-묶어서-처리하기)과 [450문항 결과](../../reports/qwen4-gb10/packed-queue.md)를 참고한다.

일부 행만 바꾼다면 `--guard-edits`를 선택할 수 있다. 원래 값을 유지한 예를 확인한 뒤 같은 치환을 자동으로 제안하는 일을 멈춘다. [적용 조건과 실패 사례](../../reports/qwen4-gb10/guard-edits.md)를 참고한다.

### Python에서 호출하기

```python
import os
from pathlib import Path

import torch
from kernels import get_local_kernel
from transformers import AutoTokenizer

root = Path(os.environ["CKPT"])
low = get_local_kernel(Path("build").resolve())
attn = get_local_kernel(Path("../gb10-qwen4-attention/build").resolve())
rms = get_local_kernel(Path("../gb10-rmsnorm-gated/build").resolve())
tok = AutoTokenizer.from_pretrained(root / "tokenizer-compat", local_files_only=True)
model = low.load_lossless(root, dense="extended")
low.prepare_(model)
draft = low.load_mtp(root, depth=2)  # 초안 없이 실행할 때는 None

with (
    torch.inference_mode(),
    low.decoder(
        model, attn, rms=rms, router=True, accelerated=True, draft=draft
    ) as runner,
):
    inputs = tok.apply_chat_template(
        [{"role": "user", "content": "한국어로 MoE의 동작을 설명해 줘."}],
        enable_thinking=False,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    output, _ = runner.generate(inputs.input_ids.contiguous().cuda(), 128)
    print(tok.decode(output, skip_special_tokens=True))
```

- 모델은 `inference_mode` 진입 전에 로드합니다. 캡처 중이나 이후에 가중치·버퍼·훅·모듈·백엔드 설정을 바꾸지 마세요. 한 모델을 한 호출자와 한 CUDA 스트림에서 사용합니다.
- 한 행의 연속된 CUDA int64 토큰을 전달합니다. 패딩, 멀티모달 입력, 샘플링, 훈련은 지원하지 않습니다. 프롬프트 길이와 최대 생성 길이의 합에서 1을 뺀 값이 2,048 이하여야 합니다. 채팅 템플릿 토큰도 셉니다.
- 기본 호출은 EOS에서 끝납니다. `fixed=True`는 시간 비교를 위해 EOS를 억제합니다. `output_logits=True`는 전 어휘 로짓을 저장하므로 측정 외에는 끄는 편이 좋습니다. `replay`는 입력 경로를 고정하는 실험용으로만 사용합니다.
- 2,048을 넘는 경우 별도 [어텐션 패키지](../gb10-qwen4-attention/README.md)의 동적 캐시 경로를 참조하세요. 이 디코더의 수치와 속도는 위 범위에서 검증합니다.

### 저비트 경로

[`--profile variance4`와 `--profile spectral4`](../../reports/qwen4-gb10/spectral.md#재현과-동등성-확인)는 전문가 가중치의 분산 또는 상위 특잇값으로 W3 위치를 정합니다. Channel4와 같은 W3 개수와 바이트 상한을 적용합니다. 450문항에서 각각 314개와 296개를 맞혔고, BF16 원본과 끝까지 같은 답변은 155개와 132개였습니다.

`--profile spread4`는 다섯 층의 전문가에 W3를 쓰고 다른 35개 층에는 P4를 씁니다. `--profile blend4`는 가중치만 보고 층 안의 게이트·업과 다운을 각각 고릅니다. `--profile channel4`는 출력 방향 손실이 큰 행을 기준으로 게이트·업 11곳에 W3, 나머지 투영 69곳에 P4를 선택합니다. [혼합 배치의 실행·저장 예제](../../reports/qwen4-gb10/blend4.md#gb10에서-사용하기)를 확인하세요. 세 모델 모두 텍스트 가중치 평균 4비트 이내입니다. 별도 초안과 런타임 메모리는 추가로 필요합니다.

[프로필](plans.py)과 [할당 비용 계산](budgets.py)을 확인하세요. `bits`는 전체 공통 폭 또는 층별 `[게이트와 업, 다운]` 40쌍입니다. `ple_bits`는 128차원 n-gram 행의 코드 폭입니다. `dense`가 `head`면 출력층, `delta`면 출력층과 선형 어텐션의 큰 투영, `all`이면 희소 어텐션의 Q·O 투영까지, `extended`면 잔차 혼합의 저랭크 투영까지 압축합니다. 일부 가중치는 그대로 BF16입니다. '4비트'라는 코드 폭과 메타데이터를 포함한 실제 평균 비트를 구분해야 합니다.

아래는 실험용 변환과 재사용 예입니다. 혼합 폭은 저장소의 [고정된 가중치 분석](../../reports/qwen4-gb10/gb10-01/lowbit/spectra.json)을 읽습니다. 검증용 질문과 정답은 변환에 쓰지 않습니다.

```bash
umask 077
mkdir -p ../../.local/private
cache=../../.local/private/extended.safetensors
python generate.py "$CKPT" --profile extended --save-cache "$cache" '한글로 자기소개를 해 줘.'
python generate.py "$CKPT" --cached "$cache" '한글로 자기소개를 해 줘.'
```

변환 결과는 모델 가중치입니다. 본인이 만든 로컬 파일만 사용하고 Git에 추가하지 마세요. 저장 API는 기존 파일 덮어쓰기를 거부합니다. Python에서는 `low.save_cache(model, path)`를 `low.prepare_(model)` 또는 `low.interleave_(model)` 호출 전에 사용합니다. `low.load_cache(root, path)`로 불러온 뒤 한 번만 재배열하면 됩니다. 무손실 프로필은 원본에서 바로 읽습니다.

### 전문가마다 W3와 P4를 고르고 다시 쓰기

[`expert4`와 `expert35`](../../reports/qwen4-gb10/expert-widths.md#한-파일로-저장하고-다시-불러오기)는 같은 전문가 안에서도 게이트·상향과 하향에 다른 폭을 쓸 수 있습니다. `expert35`는 전문가 계수당 평균 3.499997비트, 모델 전체는 평균 3.768801비트입니다. 두 프로필 모두 원본 BF16과 답변이 달라질 수 있습니다. 전체 450문항 중 두 프로필은 각각 300개, Channel4는 313개, 원본은 306개를 맞혔습니다.

원본을 처음 변환할 때는 저장소에 포함된 [가중치 통계](../../reports/qwen4-gb10/gb10-01/channel4/weights.json)를 읽습니다. 질문이나 정답을 이용한 캘리브레이션은 필요 없습니다. `gb10-qwen4-lowbit` 디렉터리에서 실행합니다. 파일당 약 26~28GB의 빈 공간을 확보하세요. 원본 모델과 토크나이저, 초안 가중치가 있는 `CKPT`는 재로딩할 때도 지정합니다.

```bash
umask 077
mkdir -p ../../.local/private
profile=expert35  # 또는 expert4
cache="../../.local/private/$profile.safetensors"
opts=(--rust-int8-mtp7 --draft-ko-prefix 65536 --rust-shortlist
      --mtp-thresholds 0.33 0.60 --capacity 2048 --max-new-tokens 128 --jsonl)
prompt="행렬의 전치 연산을 두 문장으로 설명해 줘."
python generate.py "$CKPT" --profile "$profile" --rust-expert-fit --save-cache "$cache" "${opts[@]}" "$prompt"
python generate.py "$CKPT" --cached "$cache" "${opts[@]}" "$prompt"
```

`--rust-expert-fit`은 `expert4`와 `expert35`를 처음 변환할 때만 적용합니다. [새 프로세스 여덟 개의 실제 변환 결과](../../reports/qwen4-gb10/packing.md#실제-qwen-4의-혼합-전문가-변환-시간)는 `expert4` 190.82 → 80.14초, `expert35` 457.50 → 158.70초입니다. 기호 탐색, 배율 계산과 부호 비교의 호출 수를 JSON의 `rust_expert_fit`에 기록합니다. `--cached`로 읽을 때는 빼세요. 추론에는 아래의 `--rust-mixed-decode`를 별도로 고를 수 있습니다.

처음 명령은 새 경로를 요구합니다. 다음 실행부터 두 번째 명령만 사용하면 됩니다. 부호 있는 색인은 로딩 후 GPU에서 만듭니다. `--cached`는 로컬에서 만든 파일 하나를 가리킵니다. 두 가지 전체 양자화 모델을 따로 보관할 필요가 없습니다. 검증 시에만 독립적인 W3와 P4를 읽어 모든 바이트를 대조합니다.

`api.rust_viterbi()`는 2·3비트 모델을 처음 만들 때만 쓰는 선택 옵션입니다. [적용 방법과 44개 표본 비교](../../reports/qwen4-gb10/packing.md#전체-모델-변환과-짝지은-표본의-결과)에서 `expert35`의 모든 가중치와 짧은 생성 두 건을 검증했습니다.

`api.rust_ple_fit()`은 처음 변환할 때 2비트와 부호를 반전하지 않는 3비트 n-gram 표의 배율을 CUDA Rust로 구합니다. `api.rust_viterbi()`와 독립적으로 켤 수 있습니다. [128개 조각과 여섯 구간의 비교](../../reports/qwen4-gb10/packing.md#2비트-n-gram의-배율-계산도-같은-방식으로-줄일-수-있을까)에서 압축 버퍼와 표본 조회를 확인했습니다. 변환이 끝난 뒤 추론할 때는 필요하지 않습니다.

위 예시의 두 번째 명령에 `--rust-mixed-decode`를 추가하면 1~8행에서 새 CUDA Rust 혼합 투영을 사용합니다. 다음 명령은 같은 `cache`, `opts`, `prompt`를 재사용합니다. [전체 모델의 48쌍 비교](../../reports/qwen4-gb10/mixed-decode.md#전체-모델에서-실측한-속도), [12개 합성 입력의 측정](../../reports/qwen4-gb10/mixed-decode.md#hugging-face에서-같은-혼합-가중치로-비교하기)과 [오프라인 패키지로 생성한 결과](../../docs/hf-snapshot.md#짧은-혼합-투영을-추가한-빌드)를 확인할 수 있습니다.

```bash
python generate.py "$CKPT" --cached "$cache" --rust-mixed-decode "${opts[@]}" "$prompt"
```

Python에서는 `with api.mixed_decode():` 안에서 새 디코더를 생성합니다. `expert4`와 `expert35`에 사용합니다. 기존 그래프는 이 문맥에 들어와도 바뀌지 않습니다. 길게 묶은 프리필, 16행 검증과 한 가지 비트 폭만 쓰는 행렬의 투영은 기존 구현을 유지합니다.

### 3비트 트렐리스 모델을 처음 변환하기

`--rust-trellis-fit`으로 전문가와 n-gram의 기호 탐색·배율 계산을 CUDA Rust에서 실행할 수 있습니다. 공개한 [전체 변환 및 답변 검사](../../reports/qwen4-gb10/trellis-fit.md)는 `trellis-fit3` 기준입니다. 같은 모델의 기존 압축 결과와 대조합니다. BF16 원본과 답변이 달라질 수 있습니다.

```bash
# kernels/gb10-qwen4-lowbit에서 실행합니다. CKPT는 고정한 Qwen4-35B-A3B 스냅샷입니다.
python generate.py "$CKPT" --profile trellis-fit3 --rust-trellis-fit \
  --max-new-tokens 64 --jsonl "대각 행렬의 예를 하나 들어 줘."
```

`--save-cache`로 쓸 때는 새 경로를 지정합니다. 저장한 파일의 다음 실행부터는 `--cached`만 지정합니다. `--profile` 및 `--rust-trellis-fit`은 빼야 합니다. 같은 128개 단위 설정인 `trellis-mid`, `trellis-small`, `signed-fit3`, `signed-small`, `cyclic-fit3`, `ring-fit3`도 선택할 수 있습니다. 위 측정값을 다른 설정에 그대로 적용할 수 없습니다.

### Channel4 한 요청에 CUDA Rust MTP7 적용하기

[450문항의 A와 B](../../reports/qwen4-gb10/draft-vocab.md#channel4의-450문항-결과)에서 **추론에 쓴 가중치와 초안은 같습니다.** B를 고르는 `--rust-int8-mtp7`은 `--mtp-wide --rust-draft --mtp-bits 8 4 --retain-prefill --rust-int8 --rust-delta --rust-ple`를 함께 켭니다. 한 번에 한 요청씩 처리합니다. `--rust-mtp7`은 원본 BF16 값을 복원하는 모델용입니다.

네 패키지를 빌드하고 `CKPT`를 고정 체크포인트로 지정합니다. 아래 명령은 문항의 정답이나 보정 데이터를 읽지 않습니다. 모델 캐시 이름은 아직 없는 경로를 지정하세요. `verify_channel4.py`는 실행 시간의 유효성을 점검한 뒤 시간값을 제외한 답변, ID와 초안 통계를 확인합니다.

```bash
umask 077
mkdir -p ../../.local/private
cache=../../.local/private/channel4.safetensors
prompts=("행렬의 전치 연산을 두 문장으로 설명해 줘." "Show a Python function that sums all even numbers from 1 to n.")
opts=(--rust-int8-mtp7 --max-new-tokens 64 --jsonl)
python generate.py "$CKPT" --profile channel4 --save-cache "$cache" "${opts[@]}" "${prompts[@]}" > ../../.local/private/fresh.jsonl
python -BES verify_channel4.py ../../.local/private/fresh.jsonl
python generate.py "$CKPT" --cached "$cache" "${opts[@]}" "${prompts[@]}" > ../../.local/private/loaded.jsonl
python -BES verify_channel4.py ../../.local/private/loaded.jsonl --cached
python generate.py "$CKPT" --cached "$cache" "${opts[@]}" --draft-ko-prefix 32768 "${prompts[@]}" > ../../.local/private/smaller.jsonl
python -BES verify_channel4.py ../../.local/private/smaller.jsonl --cached --draft-ko-prefix 32768
```

`--draft-ko-prefix 32768`는 C의 초안만 39,840행으로 줄입니다. 가중치가 손실 압축된 Channel4의 출력이 필요할 때만 사용하세요. 두 예제의 검사값은 [실제 실행한 버전](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/222a67d99821c1482af7a61ecd82e678dd4ba0a5/kernels/gb10-qwen4-lowbit)의 제안 정책을 포함합니다. 이후에 제안 방식을 추가로 바꾸면 토큰이 같아도 통계가 바뀔 수 있습니다.

같은 `opts`에 `--draft-ko-prefix 65536`을 추가하면 [D의 72,480행](../../reports/qwen4-gb10/draft-vocab.md#추가-비교에서-72480행을-쓴-결과)을 사용합니다. 한국어 토큰 등을 추가로 남겨 실제 행 수가 옵션 값보다 큽니다. 이 설정은 위 두 문장용 검사기와 별도로 `compact_mtp_check.py --large-prefix`로 450문항을 검산했습니다.

`--draft-tiers`는 `--rust-int8-mtp7 --draft-ko-prefix 65536 --rust-shortlist`와 조합하는 실험 옵션입니다. 요청마다 39,840행에서 시작해 입력이나 확정 토큰에 따라 72,480행으로 한 번 넓힙니다. [공개 코드와 여행기에서 세 모델을 대조한 결과](../../reports/qwen4-gb10/strata.md#gb10-전체-모델에서-어휘만-바꾼-결과) 일관된 이득이 없어 기본은 고정 어휘입니다. 재현할 때는 `--mtp-thresholds 0.33 0.60`을 함께 지정하세요.

같은 `--rust-int8-mtp7` 또는 무손실 `--rust-mtp7`에 `--rust-shortlist`를 추가하면 [단일 행 투영과 상위 128개 선택](../../reports/qwen4-gb10/draft-index.md)을 CUDA Rust로 실행합니다. 초안 크기를 바꾸는 `--draft-ko-prefix`는 독립 옵션입니다. 선택 커널은 PyTorch 2.14.1+cu130의 고정 커밋에서만 동작합니다. 최종 토큰은 계속 목표 모델이 결정합니다.

제안 길이는 `--mtp-thresholds 0.45 0.75`가 기본입니다. 두 수를 각각 낮추면 검증에 남기는 후보와 새로 만드는 후보 수가 늘어날 수 있습니다. [450문항의 실제 비용](../../reports/qwen4-gb10/draft-horizon.md#초안을-더-계산한-만큼-빨라졌나)을 측정해 기본값을 유지했습니다.

### INT8 어텐션에서 두 출력 채널을 함께 계산하기

한 번에 한 요청을 처리하는 경우 `--rust-int8` 또는 `--rust-int8-mtp7`에 `--rust-dual-attn`을 추가할 수 있습니다. [여섯 요청에서의 교차 측정](../../reports/qwen4-gb10/dual-attention.md#두-출력을-묶었을-때의-결과)에서 첫 토큰을 포함한 처리량이 Channel4는 0.47% 늘었고 W3는 0.03% 줄었습니다. 181.25MiB가 더 필요해 기본값은 꺼 두었습니다. `--rust-byte-attn`과는 함께 쓸 수 없습니다.

```bash
python generate.py "$CKPT" --cached "$PRIV/channel4.safetensors" --rust-int8-mtp7 \
  --rust-dual-attn --draft-ko-prefix 65536 --mtp-thresholds 0.45 0.75 \
  --max-new-tokens 128 --jsonl "${prompts[@]}"
```

JSON의 `rust_dual_attn`이 `true`이면 이 경로를 선택한 것입니다. `rust_int8_bytes`는 어텐션 가중치 사본과 추가 배율을 합친 값입니다. 이 옵션을 빼면 기존의 INT8 투영으로 비교할 수 있습니다.

### INT8 어텐션 사본을 생략하기

한 요청에 한해 `--rust-byte-attn`은 기존 INT8 가중치에서 직접 투영합니다. 위 `--rust-int8-mtp7`에 `--rust-int8`이 포함되므로 두 옵션은 함께 사용할 수 없습니다. 다음은 같은 캐시와 입력을 쓰는 [메모리 절약 경로 C](../../reports/qwen4-gb10/byte-attention.md)입니다. 1,107,558,400바이트 사본이 사라지고 Channel4 전체 디코딩은 B 대비 2.10% 느렸습니다.

```bash
python generate.py "$CKPT" --cached "$cache" --mtp-wide --rust-draft --mtp-bits 8 4 \
  --retain-prefill --rust-byte-attn --rust-delta --rust-ple --max-new-tokens 64 --jsonl "${prompts[@]}"
```

### 공유 코드로 전문가마다 필요한 비트 읽기

[2·3·4비트 공유 실험](../../reports/qwen4-gb10/progressive.md)에서는 32개 가중치마다 8·12·16바이트를 읽습니다. `progressive.load_prefix(payload, levels, bits)`로 그래프 캡처 전에 준비하고 `project(x, ids)`로 투영합니다. `share_two`는 3비트 버퍼의 앞부분을 공유합니다. 2비트 메모리만 쓰려면 `bits=2`로 직접 준비하세요. 여기에 쓰는 코드는 독립적으로 학습한 기존 P4 파일과 호환되지 않습니다.

```bash
python -BES progressive_check.py
python -BES prefix_load_check.py
```

### 8개씩 복원표를 고르는 2.5·3.5비트 전문가

[실제 모델 성능과 비트 비교](../../reports/qwen4-gb10/lane-tables.md#실제-qwen-4에서-저장-폭을-줄인-결과) · [표와 가중치 불러오기](lane_model_run.py) · [입력 위치별 전문가 묶기](../../reports/qwen4-gb10/lane-tables.md#같은-전문가를-고른-입력을-함께-처리하기)

준비한 적응형 표를 쓸 때 `nested.activate(model, bank["packed3"], grouped=True)`로 같은 전문가의 입력을 여덟 개씩 처리할 수 있다. 2.5비트에는 `packed2`를 쓴다. `python -BES lane_prompt_check.py --git`으로 두 정밀도의 기록을 검산한다.

GB10에서 그래프 캡처 전에 전문가별 가중치를 한 번 부호화한다. `levels`는 CUDA BF16 표 `[16, 4]` 또는 `[16, 8]`, `weight`는 BF16 게이트·상향 `[E, 1024, 2048]` 또는 하향 `[E, 2048, 512]`이다. `labels`는 한 행에서 사용할 전문가 번호 여덟 개를 담은 CUDA int64 `[B, 8]`이다. `1 ≤ E ≤ 256`, `1 ≤ B ≤ 128`이고 입력은 모두 연속 배열이다.

```python
import torch
from gb10_qwen4_lowbit import lane_tables, pair_tables

with torch.inference_mode():
    encoder = lane_tables.Encoder(levels)
    raw = encoder.encode(weight)
    projection = encoder.pack(raw)
    # x is BF16 [B, 2048] for gate/up or [8 * B, 512] for down.
    y = projection.project(x, labels)

    # pair_levels is a separate CUDA BF16 [16, 16, 2] or [16, 64, 2] table.
    pairs = pair_tables.Encoder(pair_levels)
    paired = pairs.pack(pairs.encode(weight))
    y_pair = paired.project(x, labels)
```

두 번째 예는 [가중치 쌍을 담은 표](../../reports/qwen4-gb10/pair-tables.md)로 새로 부호화하므로 `y`와 `y_pair`가 달라질 수 있다. 단일 값 표에서 선택할 수 있는 [`stream=True`](../../reports/qwen4-gb10/lane-tables.md#한-토큰을-생성할-때의-가중치-읽기)는 쌍 표에 따로 지정하지 않는다.

`encoder.pack(raw, padded=True)`로 같은 기호와 표를 담은 넓은 대조군을 만들 수 있다. `project`는 복원된 전체 가중치와 매번 실행하는 기준 투영 없이 `[8 * B, M]`을 계산한다. 이 비교는 같은 양자화 값에 대해서만 비트 일치를 검사한다.

### 기존 P4 표의 비트를 유지하며 저장량 줄이기

`--rust-embeddings`는 이미 변환한 W3 n-gram 표와 BF16 입력 표의 저장 형식만 바꿉니다. P4의 전문가 가중치는 바꾸지 않습니다. [크기와 판정 기준](../../reports/qwen4-gb10/compact-embeddings.md) · [합성 입력을 쓴 HF 실험](../../docs/hf-embeddings.md)

아래 예제는 위의 `prompts`와 같은 두 문장을 사용합니다. 첫 명령과 둘째 명령은 각각 원래 표와 압축한 표를 읽습니다. `PRIV`는 변환한 P4 캐시를 보관한 폴더입니다.

```bash
p4=(--cached "$PRIV/microscale.safetensors" --rust-int8-mtp7 --draft-ko-prefix 65536 --rust-shortlist --max-new-tokens 64 --jsonl)
python generate.py "$CKPT" "${p4[@]}" "${prompts[@]}" > ../../.local/private/p4-base.jsonl
python generate.py "$CKPT" "${p4[@]}" --rust-embeddings "${prompts[@]}" > ../../.local/private/p4-compact.jsonl
python -BES - <<'PY'
import hashlib, json
from pathlib import Path
def read(name):
    path = Path("../../.local/private") / f"p4-{name}.jsonl"
    return [json.loads(s) for s in path.read_text().splitlines() if s]
a, b = read("base"), read("compact")
assert len(a) == len(b) == 2
for x, y in zip(a, b, strict=True):
    assert y.pop("rust_embeddings") is True
    omit = {"ttft_seconds", "decode_tok_s", "total_seconds"}
    assert {k: v for k, v in x.items() if k not in omit} == {k: v for k, v in y.items() if k not in omit}
    print(hashlib.sha256(json.dumps(y["generated_ids"]).encode()).hexdigest())
PY
```

Python API는 `api.load_cache`로 읽은 직후 `api.compact_embeddings_(model)`을 한 번 호출합니다. `api.prepare_`, 그래프 캡처와 첫 요청보다 앞서 실행합니다. 새 모델을 변환했다면 이식 가능한 캐시를 먼저 저장합니다. 테이블을 교체하기 전 입력 가중치와 배율 전부, W3 조회 일부를 검사합니다. 입력과 출력 가중치를 공유하는 모델이나 무손실 BF16 전용 프로필에는 사용할 수 없습니다.

## 전체 실험 재현

각자 다른 기록 디렉터리를 만듭니다. 아래는 두 번째 장비의 예입니다. 한 장비에 한 프로세스만 실행합니다. 원본 체크포인트 이외에 약 41GB의 임시 n-gram 파일과 참조 점수를 둘 공간이 필요합니다. `--cache`를 쓰면 프로필마다 변환 파일만큼 공간을 더 사용합니다.

```bash
hf download HAERAE-HUB/KMMLU --repo-type dataset \
  --revision d61b3f19e552c576bf5960dd24289763edc36a88 \
  data/Computer-Science-test.csv data/Information-Technology-test.csv \
  data/Education-test.csv data/korean-history-test.csv data/math-test.csv
hf download Salesforce/wikitext --repo-type dataset \
  --revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  wikitext-2-raw-v1/test-00000-of-00001.parquet

export HF_HUB_OFFLINE=1 TORCHINDUCTOR_COMPILE_THREADS=1
umask 077
raw=../../reports/qwen4-gb10/gb10-02/lowbit
private=../../.local/gb10-02
mkdir -p "$raw" "$private" ../gb10-rmsnorm-gated/.local
python reference.py "$CKPT" "$private/wiki" "$raw/reference.json" --repeats 3
python spectra.py "$CKPT" "$raw/spectra.json"
for name in bf16-graph lossless lossless-plus compact-fast extended balanced
do
  python study.py "$CKPT" "$name" "$raw" "$private" --repeats 3 || break
done
```

[기준 실행](reference.py)은 PyTorch 기본 경로로 생성한 후 일부 참조 로짓을 `private/wiki`에 둡니다. [가중치 분석](spectra.py)은 입력 토큰과 별개로 실행할 수 있습니다. [전체 실험](study.py)은 단계마다 JSON을 씁니다. 기준 이외의 파일은 마지막 `verified` 필드까지 있어야 완료입니다. 검증에 사용한 역변환과 모델 복원은 [별도 파일](verify_weights.py)에 있습니다. `--cache`를 추가하면 양자화 결과의 저장·재로딩도 검사합니다. 변환 가중치 또는 기준 로짓을 공유 폴더에 두지 마세요.

첫 토큰을 포함해 최대 32토큰을 생성하고 고정된 규칙으로 첫 줄에 명시된 선택지를 채점할 수 있습니다. 비교 기준인 무손실 경로를 함께 실행하세요. 각 프로필은 원래 실험과 같은 빌드를 사용해야 합니다.

```bash
for name in lossless-plus compact-fast extended balanced
do
  python open_answers.py "$CKPT" "$name" "$raw" "$private" || break
done
```

무손실 응답 기록이 끝나면 아래 명령으로 캐시 경계와 원본의 전체 어휘 로짓을 검사할 기준을 만듭니다. 저장 공간을 줄이기 위해 원본 토큰별 점수는 메모리에서 바로 해시합니다. 비교용 WikiText 표본은 앞에서 만든 전용 폴더에 있습니다.

```bash
audit=$(dirname "$raw")
for name in reference lossless-plus
do
  python boundary.py "$CKPT" "$name" "$audit/boundary" "$private" || break
done
python limits_check.py "$audit/boundary" --write
python answer_trace.py "$CKPT" "$raw" "$audit/answer-traces/reference.json"
python wiki_trace.py "$CKPT" "$raw" "$private" "$audit/wiki-traces/reference.json"
python trace_check.py "$audit" --records "$raw" --sources --write
```

[커뮤니티 구현과 비교하기](COMMUNITY.md)에서 외부 런타임과 같은 입력을 사용하는 방법과 실제 비트 수 계산을 확인할 수 있습니다.

## 기록 검사

저장소에 포함된 원시 결과와 생성된 표를 대조하는 명령입니다. Python 3.12 표준 라이브러리만 필요합니다. 전체 Git 이력이 있으면 `--git`을 추가해 각 빌드의 측정 스크립트 해시를 비교합니다. 이 검사는 원시 기록의 정합성을 확인합니다. 커널 자체의 동등성을 재현하려면 위의 전체 실험이 필요합니다.

```bash
python summarize.py
python summarize.py --git
```

두 번째 장비에서 직접 생성한 기록도 검사할 수 있습니다. `--write`는 지정한 폴더에서 집계와 체크섬 목록만 다시 만듭니다. 원본 모델의 토크나이저와 KMMLU가 캐시에 있으면 실제 정답과 생성 ID로 채점을 다시 확인할 수 있습니다.

```bash
python summarize.py "$raw" --write
python summarize.py "$raw"
python regrade.py "$CKPT" "$raw"/reference.json "$raw"/compact-fast.json
```

## 별도 평가 문항

[두 번째 평가](final_eval.py)는 새 한국어 객관식 250개와 한국어·영어로 짝지은 수학 100문제씩을 사용합니다. 기존 평가를 기준으로 후보를 정한 뒤에 실행합니다. [문항 선정 코드](holdout.py)는 출력과 정답을 기준으로 표본을 바꾸지 않습니다. 입력 토큰 ID 450세트의 순서와 해시를 고정했습니다.

- 첫 추출에서 행 번호만 비교하면 기존과 입력이 같은 문항이 9개, 세트 내부 중복이 2개 남았습니다. 정규화한 질문과 선택지에서 공백, 대소문자, 유니코드 폭 차이를 무시하고 중복을 제거합니다. 한국사에서 38개만 남아 컴퓨터과학, 정보기술, 수학을 54개씩, 교육학은 50개로 정했습니다. 과목 비중이 1차 평가와 다릅니다.
- [한국어 GSM8K](https://huggingface.co/datasets/kuotient/gsm8k-ko/tree/0b63c02fedcdf506c2f98396659084da83471d1a)와 [영어 원본](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866)은 대응하는 영어 질문과 정답을 대조합니다. 두 언어에 같은 100개 행을 적용합니다. 384토큰 안에 종료되고 마지막 줄이 `#### 정수` 형식이어야 정답으로 셉니다. 양쪽 언어에서 모두 맞힌 수와 마지막 수만 비교한 경우도 별도 기록합니다.
- 전체 로짓을 대조하면서 재는 요청 시간에는 로짓을 모으는 비용이 들어갑니다. 처리량 비교는 별도의 스트리밍 실험을 사용합니다. [결과 검사](final_summary.py)는 공개 기록과 표준 라이브러리로 집계하고 측정한 장비에서는 저장해 둔 비공개 응답 ID로도 다시 채점합니다.

## 긴 입력의 DeltaNet 스캔

`generate.py --engine stream`의 단일 요청에 `--rust-scan`을 추가하면 256~32,768토큰의 프리필에서 CUDA Rust 스캔을 시도합니다. 한 번에 여러 토큰을 검증할 때 사용하는 `--rust-delta`와 독립적으로 선택합니다. `rust_scan_requested`는 요청 여부를 나타냅니다. 실제 적용 횟수는 [패키지 카운터](../gb10-qwen4-attention/README.md#긴-입력의-deltanet-스캔)로 확인할 수 있습니다. [16토큰까지 비교한 모델 실험](../../reports/qwen4-gb10/delta-scan.md)

`--fused-delta-prepare`는 한 층의 청크 준비와 두 삼각행렬 풀이를 한 번에 처리합니다. `--rust-scan`과 따로 켤 수 있습니다. [Qwen4에서 첫 토큰과 최대 GPU 할당량 비교](../../reports/qwen4-gb10/fused-delta.md)

## 잔차 합산과 RMSNorm을 함께 계산하기

`--fused-residual`은 프리필에서 BF16 반올림 순서를 지키며 네 갈래 잔차와 다음 RMSNorm을 함께 처리합니다. 대상은 단일 스트림의 256~32,768토큰입니다. [실제 40층에서 교체 효과를 측정한 실험](../../reports/qwen4-gb10/fused-residual.md)처럼 다른 프리필 옵션과 조합할 수 있습니다. `--pipelined-qsa`는 2,048토큰을 넘는 입력부터 적용합니다.

아래에서 `PROMPT`에는 대화 템플릿을 적용한 뒤 생성 분량까지 32,768토큰 이내인 긴 질문을 지정합니다. `CKPT`에는 위에서 준비한 원본 경로를 지정합니다.

```bash
python generate.py "$CKPT" --profile lossless-plus --engine stream \
  --capacity 32768 --retain-prefill --rust-experts --rust-attn-proj \
  --rust-gate-kv --rust-delta --rust-scan --pipelined-qsa \
  --fused-delta-prepare --fused-residual --max-new-tokens 16 --jsonl "$PROMPT"
```

패키지를 직접 쓸 때는 `api.fused_residual()`에 먼저 들어간 상태에서 `api.decoder(...)`를 엽니다. 한 번의 대상 프리필에서 반환된 카운터에 `residual_norm=79`와 `consumed=79`가 기록됩니다. 그래프를 재생하면 캡처 시점의 선택이 유지됩니다. JSONL의 `fused_residual_requested`는 요청 여부만 표시합니다. 새 프로세스에서 무작위 텐서로 하는 최초 적합성 검사와 반복 추론을 구분하세요.

## 선택되지 않은 키와 값의 곱 줄이기

위의 단일 요청에 `--sparse-values`를 더하면 `--pipelined-qsa`가 32개 키씩 나눈 구간의 마스크를 확인합니다. 모든 쿼리에서 빠진 구간은 확률과 V를 읽지 않습니다. 첫 타일, 마지막 타일과 중간 누산값의 0 부호까지 검사합니다. 커널은 패딩 전 2,049~32,768토큰 입력에서 기존 버전·정밀도·형상 및 유한값 조건을 모두 만족할 때만 시도합니다.

`--jsonl`의 `sparse_values_requested`는 사용자 옵션입니다. `prefill_dispatch`에서 실제 `attend_sparse` 실행 횟수를 확인합니다. [입력 길이별 PyTorch 대조와 첫 토큰 시간](../../reports/qwen4-gb10/sparse-values.md) · [후속 문서 편집 실험](../../reports/qwen4-gb10/qsa-tail.md)

## 원본 체크포인트를 CUDA Rust로 압축하며 불러오기

`--profile lossless-plus --rust-pack`을 함께 주면 읽어 들인 BF16을 무손실로 저장하는 단계만 교체합니다. `load_lossless(path, dense="extended", rust_pack=True)`로도 같은 방식을 선택할 수 있습니다. 내려받은 파일을 변경하지 않습니다. 첫 요청 전의 준비 비용에 영향을 줍니다.

[GB10에서 원본 33개 샤드의 실제 로딩을 비교](../../reports/qwen4-gb10/lossless-import.md)했습니다. 파일 읽기를 따로 실험할 때는 safetensors 0.8.0에서 `--direct-read mmap` 또는 `--direct-read pread`를 추가합니다. 이 두 옵션은 이 장비에서 로딩 시간이 더 길었습니다. 다른 설정과 함께 쓰기 전에 체크포인트, GPU, 저장 장치를 확인하세요.

## 32K 입력과 한국어 표 생성

`--rust-32k`는 [긴 입력에서 표와 설명을 비교한 경로 B](../../reports/qwen4-gb10/long-answers.md)의 실행 옵션입니다. 위에서 네 패키지를 빌드하고 로컬 체크포인트를 `CKPT`로 지정합니다. 40층 원본 BF16을 무손실 압축합니다. 긴 반복을 찾으면 최대 127개의 다음 토큰을 제안하며, 원본 대상 모델이 확인한 범위만 채택합니다.

```bash
prompt=$(python -BES -c 'import ranked_inputs as r; print(r.prompt(32768, "table"))')
python generate.py "$CKPT" --rust-32k --max-new-tokens 512 --jsonl "$prompt"
```

이 입력은 채팅 템플릿 포함 32,257토큰입니다. 한 요청에서 입력 토큰 수와 최대 생성 수의 합에서 1을 뺀 값이 32,768 이하여야 합니다. 짧은 질문에도 32K 캐시와 큰 검증 그래프를 준비합니다. 짧은 대화에 쓰는 `--rust-mtp7`이나 기본 실행 옵션은 그대로 유지했습니다.

- 같은 설정을 직접 지정하려면 `--profile lossless-plus --capacity 32768 --rust-pack --rust-mtp7 --rust-attn-proj --rust-screen --expert-tile 32 --attn-tile 32 --rust-mixer --suffix-127 --rust-scan --fused-delta-prepare --fused-residual --pipelined-qsa --sparse-values`를 씁니다. 기본 파일 읽기 방식은 유지합니다.
- JSONL의 `prefill_dispatch`는 이번 요청에서 Python이 관찰한 호출 수입니다. 위 입력에서는 스캔과 청크 준비 각 30회, 희소 어텐션 10회, 잔차 합산 및 소비 각 79회입니다. 첫 사전 검사와 그래프 준비는 구분해서 보세요. 이미 캡처된 그래프를 재생하면 Python을 지나지 않습니다. 이 값은 장치에서 발생한 모든 명령의 수를 뜻하지 않습니다.
- [CLI 검사](long_answers_cli.py)는 동일한 디코더로 표 네 개를 요청합니다. `python -BES long_answers_cli.py "$CKPT" --git`으로 설정과 요청별 호출 수, 생성 ID 해시, 종료 여부를 먼저 기록한 Transformers 원본과 비교합니다. 소스 이력이 없으면 `--git`을 뺍니다. 이 과정은 전체 GPU 추론을 수행합니다. 저장된 FP32 로짓과 캐시까지 검사하려면 [별도 실험](long_answers_check.py)을 사용하세요.

## 큰 n-gram 표를 파일에서 조회하기

`--mapped-grams`는 `--profile lossless-plus`에서 원본 BF16 표를 파일에 둡니다. Linux의 `/proc/self/maps`와 safetensors 0.8.0으로 원본 파일 매핑을 확인합니다. CPU가 필요한 행만 복사하며 GPU는 고정 호스트 버퍼를 사용합니다. 이 옵션은 실행 가능한 임시 디렉터리와 C11 컴파일러 `cc`가 필요합니다. 시작 시 패키지에 포함된 작은 CPU 함수를 임시 디렉터리에 한 번 컴파일하고, 메모리에 올린 뒤 파일을 지웁니다. 아래 명령은 로컬 체크포인트와 위에서 빌드한 패키지 네 개를 씁니다.

```bash
python generate.py "$CKPT" --rust-32k --mapped-grams --max-new-tokens 16 --jsonl "서울의 계절을 설명해 줘."
```

- 프로그램을 닫기 전에 파일을 지우거나 수정하거나 줄이지 마세요. 한 프로세스에서 한 체크포인트를 엽니다. 다른 체크포인트를 열 때는 새 프로세스를 사용하세요. CUDA 그래프의 호스트 함수가 참조할 수 있어 파일 매핑과 캡처 버퍼를 프로세스 종료까지 유지합니다. 그래프용 고정 호스트 버퍼는 처음에 16MiB입니다. 길이별 프리필 캡처가 이 공간에 들어가지 않으면 캡처 전에 전용 공간을 추가합니다. 추가 요청량의 합은 프로세스당 최대 64MiB입니다. 할당기의 반올림과 내부 공간은 이 수치에서 빠집니다. 그래프를 해제해도 과거 노드의 주소는 다시 쓰지 않습니다. 한도를 넘거나 일반 디코드 노드가 처음 16MiB를 다 쓰면 새 작업자를 사용하세요. 즉시 실행에서는 한 번에 최대 64MiB를 복사합니다.
- 모델 로딩과 CUDA 할당량을 줄이지만, 필요한 행이 저장장치에만 있으면 첫 요청은 더 느릴 수 있습니다. 운영체제 파일 캐시에 남아 있는 바이트도 시스템 메모리를 차지합니다. 디스크 용량은 줄지 않습니다.
- 기존 직접 읽기 방식의 [24개 요청의 로짓과 메모리 비교](../../reports/qwen4-gb10/mapped-grams.md)와 [DeltaNet 상태를 무손실로 보관한 6GiB·22GiB 편집 실험](../../reports/qwen4-gb10/compact-delta.md)을 참고하세요. 기존 수치는 새 CPU 경로의 성능을 나타내지 않습니다. 파일 매핑은 상태 보관 옵션과 함께 쓸 수도 있습니다.

## 한 사용자의 수정 요청에서 앞부분 다시 쓰기

`--reuse-prefix`는 한 번 실행한 프로세스에서 같은 세션의 입력을 순서대로 처리할 때 씁니다. 첫 입력의 중간 상태를 보관하고 다음 입력에서 연산에 필요한 값이 같은 부분만 재사용합니다. 새 답변은 매번 생성합니다. 요청 간에 최종 답변이나 생성 KV 캐시를 공유하지 않습니다.

```bash
table=$(python -BES -c 'import ranked_inputs as r; print(r.prompt(16384,"table"))')
explain=$(python -BES -c 'import ranked_inputs as r; print(r.prompt(16384,"explain"))')
python generate.py "$CKPT" --rust-32k --mapped-grams --reuse-prefix \
    --max-new-tokens 512 --jsonl "$table" "$explain" "$table"
```

- 자신이 신뢰하는 같은 세션의 입력을 두 개 이상 제공합니다. 배치 크기 1의 스트림 실행에서 쓰며 프리필 그래프를 함께 켜지 않습니다. 입력 길이는 각각 최소 13토큰이고 생성 토큰을 포함해 디코더 용량에 들어가야 합니다.
- `--delta-prefix-mib`의 기본값은 6144입니다. 0을 주면 DeltaNet 보관만 끕니다. 전문가와 희소 어텐션이 보관하는 양은 이 상한에 포함되지 않습니다. `prefix_reuse.stored_bytes`의 세 값을 함께 확인하세요.
- JSONL의 `expert_rows`, `qsa_rows`, `delta_rows`는 여러 층에서 사용한 행 수를 합친 값입니다. 원문 자체의 토큰 수와 다릅니다. 입력이 짧아지거나 패딩 조건이 달라져 재사용하지 못한 경우도 출력합니다.
- `python -BES prefix_session_cli.py "$CKPT" --git --mapped-grams`로 [실제 표와 설명 다섯 건](../../reports/qwen4-gb10/long-answers.md#같은-세션에서-다시-입력한-표)을 검증합니다. 전체 이력이 없는 체크아웃에서는 `--git`을 뺍니다.

### 편집 직후 남은 쿼리 처리

위 실행 예시의 `--reuse-prefix` 뒤에 `--sparse-tail`을 붙이면 희소 어텐션에서 입력 끝의 일부만 다시 계산할 때 16행 또는 32행짜리 CUDA Rust 커널을 선택합니다. `--rust-32k`가 `--pipelined-qsa`와 `--sparse-values`를 함께 켭니다. `sparse_tail_requested`는 사용 요청을 뜻합니다. 실제 사용은 [전체 모델의 호출 기록과 성능 비교](../../reports/qwen4-gb10/qsa-tail.md)에서 확인할 수 있습니다. 완전히 같은 입력이나 처음부터 다른 입력에는 부분 계산 커널을 쓰지 않습니다.

## 전문가 압축을 파일에서 직접 시작하기

`--mapped-pack`을 쓰면 CPU가 80개 BF16 전문가 행렬을 64MiB씩 복사합니다. CUDA Rust는 GPU 입력 버퍼에서 압축한 다음 32,212,254,720개 원소의 원시 비트를 같은 버퍼와 대조합니다. 한 번이라도 다르면 모델 로딩을 중단합니다. `--rust-pack`을 함께 활성화합니다. n-gram 표를 파일에 남기는 `--mapped-grams`는 별개 옵션입니다. 두 경로 모두 검증된 GB10, 같은 Linux와 safetensors 0.8.0 환경, 쓰는 동안 변경되지 않는 체크포인트가 필요합니다.

```bash
python generate.py "$CKPT" --rust-32k --mapped-grams --mapped-pack --max-new-tokens 16 --jsonl "프리필을 설명해 줘."
```

`--mapped-pack --pinned-experts`를 함께 쓰면 CPU가 파일에서 복사한 전용 64MiB 버퍼를 CUDA Rust가 읽습니다. 별도의 GPU 입력 사본을 만들지 않습니다. 고정된 CPU 메모리인지, 장치 주소가 같은지 확인한 뒤 사용합니다. 재사용 전 스트림을 동기화하며 파일 주소는 전달하지 않습니다. [메모리에 있는 60GiB 압축·검사](../../reports/qwen4-gb10/mapped-pack.md#페이지-고정-버퍼로-전문가를-압축한-결과)는 `--expert-pages read`에서 3.780초에서 3.082초로 단축됐습니다. 원본 샤드로 `lossless-plus`를 읽을 때만 적용합니다.

`--expert-pages read`는 복사 전에 CPU가 페이지마다 한 바이트를 읽습니다. `--expert-pages populate-read`는 읽기 전에 `MADV_POPULATE_READ`를 추가합니다. 이를 생략하면 페이지 준비 힌트만 씁니다. 세 방식 모두 실제 복사와 대조를 수행합니다. GPU에 올리기 전 파일이 변경되지 않았는지는 별도로 확인하세요. [측정과 점검 방법](../../reports/qwen4-gb10/mapped-pack.md)을 참고하세요.

### GB10에서 프로세스 메모리 상한 적용하기

`--reserve-gib 24`는 시작 시 Linux 가용량과 확인 가능한 cgroup v2의 남은 한도 중 작은 값에서 24GiB를 뺍니다. 기존 PyTorch CUDA 상한이 더 작으면 유지합니다. 단일 스트림에서 `--jsonl`의 `cuda_budget`로 상한과 누적 피크를 확인합니다.

```bash
python generate.py "$CKPT" --rust-32k --mapped-grams --reserve-gib 24 \
  --max-new-tokens 16 --jsonl "프리필을 설명해 줘."
```

이 옵션은 다른 프로세스, CPU 할당이나 파일 매핑을 제한하지 않습니다. 실행 중 실제 여유는 달라집니다. [측정 방식과 장문 다섯 요청의 결과](../../reports/qwen4-gb10/memory-budget.md)를 확인하세요.

### 첫 접근에서 n-gram 페이지를 묶어 요청하기

`--mapped-grams --prefetch-grams`는 즉시 실행 경로에서 현재 프로세스가 필요한 n-gram 페이지를 운영체제에 미리 요청합니다. 리눅스에서 `process_madvise`를 지원하지 않거나 요청을 일부만 수락해도 CPU가 모든 페이지를 확인합니다. 추가 권한을 요구하지 않습니다.

```bash
python generate.py "$CKPT" --rust-32k --mapped-grams --prefetch-grams \
  --reserve-gib 24 --max-new-tokens 16 --jsonl "$PROMPT"
```

`PROMPT`에 입력 텍스트를 넣으세요. 단일 스트림의 `prefill_dispatch.grams`에서 `pages`와 `advised` 차이로 수락되지 않은 힌트를 확인할 수 있습니다. [측정한 세 문서](../../reports/qwen4-gb10/gram-pages.md) 중 30,720토큰에서는 대기가 줄었지만 8,192토큰에서는 늘었습니다. 기본값은 꺼짐입니다.

## 4개 또는 8개 요청에서 Qwen 4의 MTP 사용하기

[HTTP 실측과 대기시간 분포](../../reports/qwen4-gb10/localai.md#동시-48요청에서-mtp로-한-번에-여러-토큰-검증하기) · [측정용 실행기](cohort_run.py) · [독립 상태와 복원](torch-ext/gb10_qwen4_lowbit/concurrent_mtp.py)

네 패키지를 같은 커밋에서 빌드합니다. 아래는 요청 수가 4인 BF16 무손실 예시입니다. `root`, `low`, `attn`, `rms`, `tok`는 위의 단일 요청 예시와 같습니다. 별도 프로세스에서 실행합니다. 이전 빌드의 n-gram 직접 매핑은 사용하지 마세요.

```python
binary = get_local_kernel(Path("../gb10-binary-draft/build").resolve())
model = low.load_lossless(root, dense="extended", rust_pack=True, mapped_grams=True)
low.prepare_(model, rust_vector_experts=True, rust_vector_attn=True)
questions = ["MoE의 뜻은?", "행렬 곱의 예를 들어 줘.", "GPU와 CPU의 차이는?", "서울의 강 이름은?"]
prompts = [
    tok.apply_chat_template(
        [{"role": "user", "content": question}],
        enable_thinking=False, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    )["input_ids"].contiguous().cuda()
    for question in questions
]
proposal = low.load_mtp(root, depth=3, binary=binary, projection_bits=(8, 4))
with torch.inference_mode(), low.decoder(
    model, attn, rms=rms, router=True, accelerated=True,
    capacity=2048, draft=proposal, retain_prefill=True, rust_ple=True,
    rust_delta=True, rust_gate_kv=True, screen_head=True, screen_bits=4,
) as runner:
    cohort = runner.concurrent_mtp(4)
    ids, _ = cohort.generate_queue(prompts, 128)
    for result in ids:
        print(tok.decode(result, skip_special_tokens=True))
```

- 처음 한 번 그래프를 만들고 `cohort.generate_queue`를 같은 스레드에서 반복 호출합니다. 4개 입력은 `depth=1`부터 `3`까지, 8개 입력은 `depth=1`을 사용합니다. 토큰 수가 다른 입력도 가능합니다. 요청마다 첫 종료 토큰에서 멈추며, 중간에 요청을 교체하지 않습니다.
- 출력 한도가 2 이상이면 대화 형식을 포함한 입력 길이와 출력 한도, `depth - 1`의 합이 캐시 용량 이하여야 합니다. 한도 1은 입력만 맞으면 됩니다. 한 번에 하나의 호출만 처리합니다.
- `token_stream=queue.SimpleQueue()`를 전달하면 `(입력 번호, 토큰 ID, 해당 요청의 마지막 여부)`를 전송합니다. `emit_groups=True`를 함께 주면 다음 묶음의 입력 처리를 기다리지 않고 첫 토큰을 보냅니다. 호출이 실패하면 중간 이벤트를 버리세요.
- W3 실험은 `ring-mid` 가중치를 `low.load_cache`로 읽고 `low.prepare_(model, rust_w3=True)`를 실행합니다. 디코더의 `screen_head`와 `screen_bits`를 빼고 `rust_int8=True`를 켭니다. 일치 기준은 같은 압축 가중치로 생성한 결과입니다.

### JSON으로 여러 요청 보내기

[직접 호출 측정값과 설정별 차이](../../reports/qwen4-gb10/localai.md#초안-모델의-투영을-여러-요청에서-함께-계산할-때) · [실행 파일](generate_cohort.py)

이 디렉터리에서 로컬 체크포인트를 `CKPT`로 지정하고 같은 리비전으로 네 패키지를 빌드하세요. 기본 모드에서 프로세스는 길이가 4 또는 8인 문자열 배열 하나를 받습니다. 기본값은 BF16 무손실 가중치, 요청별 투영, 첫 EOS 종료, thinking 꺼짐입니다.

```bash
python generate_cohort.py "$CKPT" --projections routes --reserve-gib 16 \
  --include-ids --max-new-tokens 128 <<'JSON'
["행렬 곱셈을 예로 설명해 줘.", "서울의 강 이름은?", "Write a Python median function.", "2의 10제곱은?"]
JSON
```

- `--projections separate`는 요청별 계산, `qo`는 초안 모델의 Q/O 투영 공유, `routes`는 Q/O와 선택된 전문가 투영 공유입니다. Python API에서 각각 `runner.concurrent_mtp(4)`, `runner.concurrent_mtp(4, shared_qo=True)`, `runner.concurrent_mtp(4, shared_qo=True, shared_routes=True)`로 선택합니다.
- `--w3-cache "$PRIVATE/ring-mid.safetensors"`는 손실 압축 가중치로 바꿉니다. `--capacity 4096`으로 긴 입력을 허용합니다. 출력은 입력 순서대로 한 줄에 JSON 한 개이며 진단 정보는 표준 오류로 보냅니다. `--fixed`는 EOS를 억제하므로 길이를 고정한 속도 시험에서만 사용하세요.
- `--reserve-gib 16`은 프로세스의 CUDA 할당기 상한을 낮춥니다. CPU와 GPU가 물리 메모리를 공유하므로 다른 앱과 전체 시스템의 여유 메모리도 확인하세요.

**프로세스를 유지하려면** `--jsonl`로 표준 입력에서 한 줄에 배열 하나를 읽습니다. 모든 줄의 요청 수는 4개 또는 8개 중 처음 정한 수로 유지하세요. 출력의 `batch`와 `index`는 0부터 시작합니다. 한 묶음의 결과가 모두 도착한 뒤 다음 줄을 보내도 됩니다. [8건씩 여섯 번 실행한 결과](../../reports/qwen4-gb10/community.md#모델을-유지한-채-한-줄씩-요청하기)와 같은 BF16 설정은 다음과 같습니다.

```bash
python generate_cohort.py "$CKPT" --jsonl --join-prefill 8 --bf16-tiles \
  --projections routes --include-ids --max-new-tokens 256 < requests.jsonl
```

`--join-prefill 4` 또는 `--join-prefill 8`은 요청 8개를 각각 4개씩 또는 8개씩 묶어 입력 계산을 공유합니다. 용량은 2,048이고 MTP 깊이는 3입니다. 33~128토큰 범위를 벗어나는 입력이 있으면 일반 그룹을 사용합니다. W3는 위의 `--bf16-tiles` 대신 `--w3-cache "$PRIVATE/ring-mid.safetensors"`를 지정하세요. W3에서는 답변이 달라질 수 있습니다.

한 묶음에 33~64토큰과 65~128토큰 요청이 섞일 때는 `--join-prefill 8 --pack-chunks`로 DeltaNet의 상태 계산을 공유할 수 있습니다. 각 요청은 자기 상태만 읽고 씁니다. [8건을 처리한 결과](../../reports/qwen4-gb10/community.md#길이가-다른-8개-요청의-입력-처리)에서는 묶음 전체의 대기 시간을 줄이려면 8건, 앞 네 건의 첫 텍스트가 중요하면 `--join-prefill 4 --pack-chunks`가 유리했습니다.

## 긴 입력의 W3 전문가와 여러 요청의 검증 폭

[실측한 12개 입력과 4개 동시 요청](../../reports/qwen4-gb10/context.md#w3에서-긴-입력과-네-요청을-함께-검증한-결과) · [동시 요청에서 초안 길이와 스트리밍 간격](../../reports/qwen4-gb10/localai.md#동시-요청에서-초안-길이를-늘린-결과)

- 단일 요청의 `generate.py --staged-prefill`은 `ring-mid` 가중치의 입력 처리에 CUDA Rust 공유 메모리 경로를 사용합니다. 첫 호출 전에 50MiB 크기의 열 우선 복사본을 준비합니다. 한 번만 실행하는 짧은 요청은 이 준비 시간으로 손해를 볼 수 있습니다.
- `generate_cohort.py`에서 `--depth 7`은 동시 4개를, `--depth 3`은 동시 4개와 8개를 지원합니다. 입력 512개와 출력 128개인 HTTP 측정에서는 W3 동시 4·8개 모두 길이 3이 더 빨랐습니다. 8개에서 길이 1은 텍스트를 더 자주 전달합니다. 이 CLI는 HTTP 비용을 포함하지 않습니다.

```bash
python generate.py "$CKPT" --cached "$PRIVATE/ring-mid.safetensors" \
  --engine stream --jsonl --reserve-gib 20 --staged-prefill \
  --rust-int8-mtp7 --rust-shortlist --series-suffix \
  --max-new-tokens 128 --capacity 32768 "$PROMPT"
```

### 가변 폭 검증의 중간 상태

[Qwen 4 실측과 검증 방법](../../reports/qwen4-gb10/context.md#가변-폭-검증에서-deltanet-쓰기-줄이기)

위 `generate.py` 예시에 `--window-limit 16`을 더하면 채택한 DeltaNet 갱신을 다음 검증에서 순서대로 적용합니다. 값은 8·12·16 중 하나이며 `--rust-window`가 자동으로 켜집니다. 요청당 약 30.47MiB가 추가로 필요합니다. `--jsonl`에서는 `window_limit`과 `window_factor_bytes`를 확인하세요. 한도를 지정하지 않으면 기존 동작을 유지합니다.

## 반복되는 숫자 필드로 길게 제안하기

`generate.py`에서 `--periodic-fields`를 더하면 `--suffix-127`과 함께 현재 응답의 반복 양식을 찾는다. `--rust-mtp7` 또는 `--mtp-wide --rust-draft`를 지원하는 저비트 모델에서 사용한다. 제안이 틀리면 목표 모델로 고친다. 컬럼이 반복되는 JSON이나 CSV가 대상이며 일반 문장에서는 폭을 작게 유지한다. 기본값은 꺼짐이다. [공개 입력, 실험 설정과 재현 절차](../../reports/qwen4-gb10/basalt-speed.md)를 참고한다.
