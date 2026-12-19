# 길이가 다른 요청과 긴 문맥에서 Qwen 4 실행하기

[기본 환경과 빌드](README.md) · [입력·참조 생성](STREAM.md) · [그리디 출력층](SCREENING.md) · [비교할 외부 입력](COMMUNITY.md)

`gb10-qwen4-lowbit` 폴더에서 실행합니다. 로컬 캐시는 본인이 만든 파일만 불러옵니다. `--profile`을 생략하면 원본 가중치를 손실 없이 저장하는 `lossless-plus`입니다. `--screen-head`를 쓰면 다음 ID만 요청할 때 원본 BF16로 이길 가능성이 있는 행만 다시 계산합니다. 전체 점수나 로짓을 원하면 `output_logits=True`로 호출합니다.

## 문맥 길이와 제약

`--capacity`는 한 슬롯이 보관할 수 있는 위치 수입니다. 기본값 2048 외에 4096, 8192, 16384, 32768을 선택할 수 있습니다. 입력 토큰 수와 생성 상한의 합에서 1을 뺀 값이 여기에 들어가야 합니다. 마지막 출력은 캐시에 다시 넣지 않습니다. 채팅 템플릿이 붙은 뒤의 입력 길이로 확인합니다.

```bash
python generate.py "$CKPT" --capacity 4096 --mtp 2 --screen-head \
  --max-new-tokens 128 --jsonl '128개씩 처리하는 누적합에서 마지막 묶음이 다른 이유를 설명해 줘.'
```

- 2,048개까지는 모든 유효한 그룹을 볼 수 있습니다. [긴 경로](../gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/causal.py)는 4개씩 완성된 그룹의 상위 512개와 미완성 꼬리를 따로 처리합니다. 검증 블록의 각 위치는 자기보다 미래인 키를 볼 수 없습니다.
- 프롬프트를 작은 덩어리로 나눌 때는 [PyTorch의 CUTLASS 구현](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/transformers/cuda/mem_eff_attention/epilogue/epilogue_rescale_output.h)이 마지막 블록에서만 적용하는 반올림을 고려합니다. [분할 코드](../gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/passage.py)는 128개 키 경계를 맞춥니다. 마지막 연산이 원래와 같은 위치에서 일어나거나, 유효한 키가 모두 중간 블록에 남도록 마스킹된 키를 최대 128개 더 둡니다. 미래 키를 모두 잘라 버린 버전은 [실험용 대조군](tile_bench.py)에만 들어 있습니다.
- 입력이 지원 범위를 벗어나거나, 마스크가 미래 키를 가리키거나, 값의 범위 및 백엔드 확인에 실패하면 분할을 사용하지 않습니다. 장치 초기 검사에서는 합성 데이터로 실행을 확인합니다. 요청을 받을 때마다 원본 Qwen 4를 다시 실행하지 않습니다.
- DFlash2의 초안은 최근 2,048개 위치의 창을 따로 보관합니다. 목표 모델의 문맥은 설정한 용량까지 유지합니다. 초안의 출력은 채택 여부를 결정하지 않습니다.

### 프롬프트 처리 중 줄인 중간 배열

- [QSA 인덱서](../gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/qsa.py)는 네 헤드의 FP32 점수에서 음수를 0으로 바꾸고, 헤드 순서로 합산하고, 스케일과 인과 마스크를 적용하는 연산을 합칩니다. 전부 가려진 타일은 점수를 읽을 필요가 없습니다. 상위 그룹을 고를 때는 경계의 동점 처리를 보존합니다.
- [Gated DeltaNet](../gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/chunk_scan.py)은 64토큰 단위의 시간 순서를 유지합니다. 한 프로그램이 한 헤드의 상태 열 16개를 유지하며 중간 FP32 상태를 매번 전역 메모리로 옮기지 않습니다. 곱셈 누적과 구간 사이 덧셈을 원본과 같은 지점에서 반올림합니다. 256~32,768토큰에 대해 중간 배열 형상과 배치, FP32 정밀도, 장치 검사가 맞을 때만 선택합니다.
- [긴 입력의 CUDA Rust 커널](../gb10-qwen4-attention/PREFILL.md)은 마스크를 직접 읽어 어텐션을 구하고 Gated DeltaNet의 FP32 연립방정식을 구성하고 풉니다. [실제 층별 측정](prompt_bench.py)은 Q·K·V의 배치 변환까지 포함합니다.
- [측정](tile_bench.py)과 [검사](tile_check.py)의 `phases.csv`는 위 두 구간의 지연 시간과 추가 할당량을 보여 줍니다. `summary.csv`의 분할 SDPA 시간 및 전체 모델 첫 토큰 시간과 측정 구간이 다릅니다.

## 여러 질문을 함께 처리하기

```bash
python generate.py "$CKPT" --batch-size 3 --screen-head --jsonl \
  '한글 자모란 무엇인가요?' '17 곱하기 25를 계산해 줘.' 'Explain gravity in one sentence.' \
  '함수가 순수하다는 말의 뜻은?'
```

입력 순서대로 3개를 함께 처리하고 남은 1개는 별도로 처리합니다. 마지막 그룹을 복제하거나 패딩하지 않습니다. 기본 커널로는 최대 16개를 묶습니다. 9개부터 어텐션 상태는 최대 여덟 요청씩 나눠 관리합니다. 그룹 생성은 스트림 디코더에서 초안을 끄고 사용합니다. 기본 설정에서는 각 질문의 프롬프트를 별도로 처리한 뒤 그룹의 첫 토큰을 한꺼번에 돌려줍니다.

### 무손실 전문가로 17~128개 묶기

65~128개도 같은 방식으로 묶을 수 있습니다. 65개 이상에서는 요청별 종료 마스크와 작은 그래프를 쓰는 `--skip-idle-experts`, `--compact-tail`은 끕니다. 모든 슬롯에 독립 캐시와 그래프 공간이 필요합니다. 동시에 실행 중인 다른 프로그램과 로짓 보관 여부에 따라 메모리가 부족할 수 있습니다. [같은 128개 요청의 대기 시간](../../reports/qwen4-gb10/batch128.md#128개-요청이-동시에-도착한-경우)도 확인하세요. 128개를 한꺼번에 처리하면 64개씩 나눌 때보다 합산 디코딩은 15.64% 늘고 슬롯당 속도는 42.18% 줄었습니다. 준비된 그래프에서 전체 완료 시간은 52.63초에서 47.74초로 줄었습니다. 이전 방식의 그래프 준비 시간을 더하면 81.16초에서 109.68초로 늘었습니다.

이제 무손실 전문가로 17~128개를 준비할 때 16개마다 합성 프리필을 한 번만 합니다. 단독 실행과 비교하고 서로 다른 요청의 캐시 저장 범위가 겹치면 실행을 중지합니다. [128개 슬롯과 32개 위치 투영을 고정한 측정](../../reports/qwen4-gb10/chains.md#첫-128건에-걸리는-시간)에서 그래프 준비는 62.05초에서 12.61초로 줄었습니다. 실제 입력의 캐시는 요청마다 새로 채웁니다.

`--rust-experts`와 `--capacity 2048`을 사용합니다. 한 요청의 최대 길이 제한은 유지됩니다. 다음은 Bash에서 32개를 함께 실행하는 예입니다. `--rust-attn-proj`가 QKV도 켭니다. `--rust-mtp7`과는 함께 사용하지 않습니다.

```bash
prompts=()
for i in {1..32}
do
    prompts+=("$i 제곱을 구하고 식을 한 줄로 써 줘.")
done
python generate.py "$CKPT" --batch-size 32 --capacity 2048 --max-new-tokens 64 \
    --rust-experts --rust-attn-proj --rust-gate-kv --screen-bits 4 --retain-prefill \
    --jsonl "${prompts[@]}"
```

각 요청이 선택한 전문가 여덟 개의 순서를 유지한 채, 같은 전문가를 사용하는 최대 여덟 위치가 한 번의 가중치 읽기를 공유합니다. 더 많은 위치가 필요하면 다음 묶음을 엽니다. [측정 설계와 재현법](../../reports/qwen4-gb10/many-plan.md)에서 64개 요청의 가중치 공유를 16개씩으로 제한한 대조군도 확인할 수 있습니다. 요청 수를 늘리면 개인별 대기 시간과 캐시 공간이 늘어날 수 있습니다.

[배치 디코더](torch-ext/gb10_qwen4_lowbit/batch.py)는 가중치 읽기를 공유합니다. 각 행에는 별개의 회전 각도, 위치, PLE 이력, 합성곱, GDN 순환 상태, 키와 값, 압축 그룹과 꼬리가 있습니다. 일찍 종료한 요청의 이후 계산은 버리고 다음 호출에서 모든 슬롯을 새 입력으로 초기화합니다. 기본값은 한 묶음이 전부 끝난 뒤 다음 묶음을 시작하는 방식입니다.

### 같은 전문가를 선택한 요청이 많다면

위 예에 `--expert-tile 32`를 추가하면 디코딩에서 한 전문가의 가중치를 최대 32개 위치에 공유합니다. 8개가 기본값입니다. 17~128개 요청, `--rust-experts`와 캐시 2,048개가 필요합니다. `--rust-paired-experts`, `--rust-vector-experts`는 끕니다. 16개 이하로 줄어든 마지막 묶음과 작은 실행 그래프는 기존 8개 방식을 유지합니다. `--jsonl`의 `expert_tile`은 묶음 시작 시의 공유 상한입니다.

Python에서는 `runner.batch(128, expert_tile=32)`를 사용합니다. 같은 전문가를 고른 행을 연결하고 각 행의 계산과 결과 위치를 그대로 유지합니다. 전용 [CUDA Rust 코드](src/tiled.rs)와 [40개 층의 측정 결과](../../reports/qwen4-gb10/tiled-experts.md#128개-동시-요청에서-가중치-공유를-늘린-효과)을 확인하세요.

### 출력층 가중치도 함께 읽으려면

위 32개 요청 예제처럼 `--screen-bits 4`를 지정하고 `--rust-screen`을 추가합니다. 16~128개 슬롯에서 32개씩 우선 처리하고, 남은 16개도 전용 커널을 사용합니다. 더 작은 그래프로 전환되면 기존 묶음 크기를 자동으로 선택합니다. `--jsonl`의 `rust_screen`은 처음 만든 배치의 적용 여부입니다.

Python에서는 `runner.batch(128, expert_tile=32, rust_screen=True).set_prefill_group(8)`처럼 씁니다. [CUDA Rust 출력층의 실제 입력 검사](../../reports/qwen4-gb10/panels.md#출력층-입력-512개에서의-검사와-시간)와 [128건을 함께 실행한 결과](../../reports/qwen4-gb10/panels.md#128개-요청에서-출력층만-바꾼-결과)를 확인하세요.

### 어텐션 입력 투영을 32개 위치가 공유하려면

17~128개 요청에서 `--rust-attn-proj`와 `--attn-tile 32`를 함께 씁니다. `--rust-vector-attn`은 끕니다. 선형 어텐션의 QKV와 Z, 희소 어텐션의 질의 투영에서 같은 가중치 읽기를 최대 32개 위치로 넓힙니다. 기본값은 16개입니다. 남은 묶음이 16개 이하면 작은 커널로 전환됩니다.

Python에서는 `runner.batch(128, expert_tile=32, rust_screen=True, attn_tile=32).set_prefill_group(8)`을 사용합니다. [128개 요청에서 합산 디코딩이 3.58% 증가](../../reports/qwen4-gb10/attention-panels.md#128개-요청에서-어텐션-입력만-바꾼-결과)했습니다. 첫 토큰 계산은 이 설정과 별개입니다.

### 잔차 혼합도 한 번에 처리하려면

17~128개 슬롯에서 `--rust-experts --capacity 2048`과 함께 `--rust-mixer`를 사용합니다. Qwen 4에서 어텐션과 전문가 앞, 마지막 출력 직전에 계산하는 잔차 혼합을 묶습니다. 슬롯이 16개 이하면 기존 경로를 씁니다. 출력 JSONL의 `rust_mixer`는 묶음 시작 시의 상태입니다.

위 32개 요청 예제의 `prompts`로 실행할 수 있습니다.

```bash
python generate.py "$CKPT" --batch-size 32 --capacity 2048 --max-new-tokens 64 \
    --rust-experts --expert-tile 32 --rust-attn-proj --attn-tile 32 --rust-mixer \
    --rust-gate-kv --screen-bits 4 --rust-screen --retain-prefill --prefill-group 8 \
    --jsonl "${prompts[@]}"
```

Python에서는 `runner.batch(128, expert_tile=32, rust_screen=True, attn_tile=32, rust_mixer=True).set_prefill_group(8)`을 사용합니다. [128개 실제 요청에서 잔차 혼합만 변경](../../reports/qwen4-gb10/residual-mixer.md#128건의-디코딩에서-잔차-혼합만-바꾼-결과)했을 때 디코딩은 합산 325.21토큰/초, 한 슬롯당 2.54토큰/초였습니다.

단일 요청에서도 [긴 초안의 잔차 혼합](../../reports/qwen4-gb10/residual-mixer.md#단일-요청에서-잔차-혼합을-공유한-결과)에 이 옵션을 쓸 수 있습니다. `--rust-mtp7 --rust-attn-proj --suffix-127 --expert-tile 32 --rust-screen --attn-tile 32 --rust-mixer --capacity 2048`로 재현합니다. 반복 코드 400토큰은 271.37 → 277.04토큰/초, 한국어 표는 240.39 → 243.93토큰/초였습니다. 16개 이하 위치를 확인할 때는 기존 경로를 유지합니다.

### 사용하지 않는 작업을 줄이려면

- 33~128슬롯에서 32행 전문가 투영을 사용한다면 `--expert-tile 32 --compact-jobs`를 지정할 수 있습니다. 한 단계에서 비어 있는 작업을 모아 건너뜁니다. [W3와 P4를 비교한 결과](../../reports/qwen4-gb10/packed-panels.md#빈-전문가-작업을-건너뛰는-cuda-rust-커널)에서 128슬롯의 디코딩 처리량은 늘었습니다. 50슬롯 P4에서 첫 토큰을 포함한 속도는 0.10% 낮아졌습니다.
- 한 요청의 CUDA 그래프에서 1~16개 위치의 잔차 혼합만 바꾸려면 `--rust-short-mixer`를 추가하세요. [단일 요청 실험](../../reports/qwen4-gb10/packed-panels.md)에서 무손실 모델은 0.85% 느려졌고 Channel4의 변화는 측정 순서에 따라 달랐습니다. 두 옵션의 기본값은 꺼짐입니다.

### 첫 토큰을 더 일찍 받으려면

여러 요청을 처음 받을 때 위 명령에 `--prefill-group 8`을 추가합니다. 최대 여덟 요청의 프리필에서 같은 전문가가 읽는 가중치를 공유합니다. 무손실 모델에는 `--rust-experts`를 쓰고, [W3와 P4](#w3와-p4도-묶어서-처리하기)는 아래 예시처럼 각 모델의 전문가를 사용합니다. 캐시 2,048칸과 두 슬롯 이상이 필요합니다. 묶음 크기는 1~16이고 기본값은 1입니다. 요청마다 어텐션과 캐시를 따로 유지하고 전문가별 행 수에 따른 누산 순서를 보존합니다. 실제 요청에 앞서 합성 입력으로 한 번 점검합니다.

[고정된 64개 요청에서 측정](../../reports/qwen4-gb10/prefill-group.md#64개-모두의-첫-토큰을-받은-시간)했을 때 64개 모두의 첫 토큰 대기는 12.37초에서 8.53초로 줄었습니다. 64토큰씩 생성한 전체 처리량은 136.40에서 156.33토큰/초로 증가했습니다. 다음 토큰만 생성하는 구간의 속도는 비슷했습니다.

여러 요청의 프리필을 묶으면 같은 전문가의 작업이 실행 목록에서 이웃하게 배치되고, 마지막 위치들의 출력층 투영도 한 번에 계산됩니다. [128개 요청을 8개씩 묶은 대조 실험](../../reports/qwen4-gb10/prefill-order.md#128건의-첫-토큰-대기-시간을-줄인-효과)에서 이 두 동작만 바꾸자 모두의 첫 토큰 대기가 16.83초에서 14.14초로 줄었습니다. 요청마다 64토큰을 생성해 128건을 모두 끝내기까지 평균 39.78초가 걸렸습니다.

32슬롯 W3 작업자에서 `worker.set_prefill_group(8, projections="cut")`은 33~128토큰의 새 요청에 한해 DeltaNet의 입력과 출력 투영을 공유합니다. [길이별 누산과 첫 토큰·두 번째 토큰 시간](../../reports/qwen4-gb10/prefill-shape.md)을 확인하세요. 묶음 길이는 8과 16을 지원합니다.

### 빈 슬롯에 다음 요청 넣기

`--refill`을 쓰면 먼저 끝난 자리에 대기 중인 입력을 넣습니다. 예를 들어 다음은 세 슬롯에 네 질문을 순서대로 배정합니다.

```bash
python generate.py "$CKPT" --batch-size 3 --refill --screen-head --jsonl \
    '가장 작은 소수는?' '등비급수의 합을 유도해 줘.' \
    'Rewrite this in Korean. Welcome home!' 'What is 6 times 7?'
```

2~128개의 슬롯, 2,048칸 캐시, 초안 없는 스트림 모드에서 쓸 수 있습니다. 슬롯 수 이상의 입력을 주세요. 17개 이상 슬롯은 무손실 모델의 `--rust-experts` 또는 지원되는 CUDA Rust 저비트 전문가가 필요합니다. Python에서는 `group.generate_queue(prompts, count)`가 입력 순서의 ID 목록과 점수 목록을 반환합니다. 전체 로짓이 필요하면 `output_logits=True`를 지정하세요. 이때 요청별 **모든 출력 위치의 어휘 점수**를 장치에 보관하므로 긴 대기열에서는 메모리 소모가 커집니다.

결과 순서는 질문 순서입니다. `request_index`는 질문마다 다르고 `slot`은 재사용됩니다. `admission_seconds`는 전체 입력을 제출한 시점부터 프롬프트 처리를 시작하기까지의 시간입니다. `ttft_seconds`와 `finished_seconds`는 같은 제출 시점을 기준으로 합니다. 응답이 끝난 시각은 지연 측정용이며 명령줄로 결과가 도착하는 시각과는 다릅니다. 전체 목록을 처리한 뒤 결과를 내보냅니다. `first_step`과 `last_step`은 각 요청이 사용한 첫 번째와 마지막 단계입니다. [비교 방법과 제약](../../reports/qwen4-gb10/refill-plan.md)도 확인하세요.

```python
from pathlib import Path

import torch
from transformers import AutoTokenizer
from generate import encode, package

root = Path("/path/to/Qwen4-35B-A3B")
api = package("gb10-qwen4-lowbit")
attn = package("gb10-qwen4-attention")
rms = package("gb10-rmsnorm-gated")
tok = AutoTokenizer.from_pretrained(root / "tokenizer-compat", local_files_only=True)
model = api.load_lossless(root, dense="extended")
api.prepare_(model)
xs = [encode(tok, text) for text in ("3 더하기 7은?", "What is a byte?")]

with torch.inference_mode(), api.decoder(
    model, attn, rms=rms, router=True, accelerated=True, screen_head=True
) as decoder:
    group = decoder.batch(len(xs))
    ids, _ = group.generate(xs, 64)
    for row in ids:
        print(tok.decode(row, skip_special_tokens=True))
```

그룹과 원래 디코더는 같은 스레드, 같은 CUDA 스트림, 같은 컨텍스트 안에서 한 번에 한 호출만 사용합니다. 각 입력은 GPU에 있는 패딩 없는 `[1, 길이]` 형태의 연속 `torch.int64` 텐서입니다.

### 종료된 요청의 전문가 연산 건너뛰기

`--skip-idle-experts`는 17~64개 슬롯에서 종료된 행의 상위 여덟 전문가를 배정할 때 쓰는 옵션입니다. 위의 32개 입력을 그대로 준비하고 다음처럼 실행합니다. `--refill`과도 함께 쓸 수 있습니다.

```bash
python generate.py "$CKPT" --batch-size 32 --capacity 2048 --max-new-tokens 64 \
    --rust-experts --rust-attn-proj --rust-gate-kv --screen-bits 4 --retain-prefill \
    --skip-idle-experts --jsonl "${prompts[@]}"
```

`decoder.batch(32, skip_idle=True)`로도 선택할 수 있습니다. 대기열에서 다른 요청으로 채운 자리는 새 요청이 진행 중이면 즉시 계산에 포함합니다. `--refill` 없이 마지막 묶음이 16개 이하면 기존 방식으로 실행합니다. 각 JSONL 출력의 `skip_idle_experts`는 해당 묶음에 이 옵션을 적용했는지 알려 줍니다.

위치를 예측해 미리 제외하지 않습니다. 종료 여부를 알게 된 다음 단계부터 [CUDA Rust 배정 커널](src/routes.rs)이 빈 행의 전문가 작업을 생략합니다. 어텐션, 공유 전문가, 출력층과 캐시 용량은 그대로입니다. 모든 요청의 길이가 같으면 줄일 작업이 없습니다. [원본과 대조하는 실험](../../reports/qwen4-gb10/idle-plan.md)은 같은 크기의 고정 묶음과 빈 슬롯을 채우는 대기열에서 효과를 각각 확인합니다.

### 대기열 끝에서 그래프 줄이기

`--compact-tail`을 `--refill`과 함께 쓰면 대기 중인 입력이 모두 들어간 뒤 남은 요청 수에 맞춰 작은 그래프로 바꿉니다. 17~64슬롯, 용량 2,048에서 무손실 모델의 `--rust-experts` 또는 지원되는 CUDA Rust 저비트 전문가와 함께 사용할 수 있습니다. 새 요청의 길이나 정답을 예측하지 않습니다. `--skip-idle-experts`를 함께 쓰면 17칸 이상에서만 빈 행의 전문가 계산을 건너뜁니다.

```bash
python generate.py "$CKPT" --batch-size 32 --capacity 2048 --max-new-tokens 64 \
    --rust-experts --rust-attn-proj --rust-gate-kv --screen-bits 4 --retain-prefill \
    --refill --prefill-group 8 --skip-idle-experts --compact-tail --jsonl "${prompts[@]}"
```

Python에서는 `decoder.batch(32, skip_idle=True).set_prefill_group(8).enable_compact_tail()`로 준비한 뒤 `generate_queue`를 호출합니다. 그래프 추가 준비 비용이 들고 길이가 균일하면 이득이 작을 수 있습니다. 새 호출은 항상 원래 폭으로 시작합니다. 한 묶음만 실행하는 `generate`에는 적용되지 않습니다.

- `slot`은 처음 배정한 자리입니다. `width_changes`에는 `[완료한 디코딩 단계 수, 이전 폭, 새 폭]`, `slot_moves`에는 해당 요청의 `[완료한 단계 수, 이전 슬롯, 새 슬롯]`이 기록됩니다. 첫 토큰 직후는 0단계입니다. [상태 복사와 검증](../../reports/qwen4-gb10/drain.md)을 참고하세요.

### 첫 토큰을 먼저 전달하기

`--refill`의 `--prefill-ahead N`은 1~256건씩 미리 처리하고 개인별 캐시를 준비합니다. 기본은 0입니다. `--prefill-group`은 한 번에 전문가 계산을 같이 할 입력 수입니다. 두 값을 따로 설정할 수 있습니다. [50슬롯 실험](../../reports/qwen4-gb10/blend-queue.md#8건을-준비했을-때-450문항-완료-시간이-403-줄었다)에서는 미리 8건을 처리하면 전체 완료 시간이 줄었지만 둘째 토큰을 오래 기다리는 요청이 생겼습니다.

```bash
prompts=()
for i in $(seq 1 52); do prompts+=("정수 $i 를 두 번 더한 값을 소수 없이 숫자로만 답해 줘."); done
python generate.py "$CKPT" --cached "$PRIV/channel4.safetensors" --engine stream \
    --batch-size 50 --capacity 2048 --max-new-tokens 16 --rust-delta --retain-prefill \
    --prefill-group 8 --refill --skip-idle-experts --compact-tail --jsonl \
    --attn-tile 32 --expert-tile 32 --rust-mixer --prefill-ahead 256 "${prompts[@]}"
```

52건 모두 첫 ID를 준비한 후 슬롯 배정을 시작하는 예입니다. CLI는 요청별 결과에 `prepared_step`, `decode_admission_seconds`, `second_token_seconds`를 추가합니다. 첫 토큰으로 종료하면 둘째 토큰 시각은 `null`입니다. CLI의 JSONL은 요청별 통계입니다. 실행 중 첫 ID를 받으려면 Python의 `first_tokens` 옵션을 씁니다.

```python
from queue import SimpleQueue

# worker는 준비한 배치 디코더, prompts는 각 [1, 길이] 형태의 CUDA int64 텐서 목록이다.
channel = SimpleQueue()
ids, _ = worker.generate_queue(prompts, 16, prefill_ahead=8, first_tokens=channel)
assert [channel.get_nowait() for _ in prompts] == [(i, seq[0]) for i, seq in enumerate(ids)]
```

호출마다 새 큐를 넘기면 별도 소비자 스레드가 요청 순서대로 `(입력 인덱스, 첫 토큰 ID)`를 받을 수 있습니다. 바로 종료한 요청도 포함합니다. 예외가 발생하면 큐에 일부 결과가 남을 수 있습니다. 디코더 호출은 소유 스레드에서 유지하세요. 상태를 미리 보관할 때는 입력 CUDA 그래프를 함께 캡처할 수 없습니다.

### W3와 P4도 묶어서 처리하기

무손실 경로에는 위 명령을 그대로 사용합니다. [W3와 P4의 48개 프롬프트 및 450문항 검증](../../reports/qwen4-gb10/packed-queue.md)에서는 다음처럼 준비했습니다. `PRIV`에 `ring-mid.safetensors`와 `microscale.safetensors`를 두고, 채팅 템플릿을 적용한 뒤 상한까지 2,048칸 안에 드는 질문을 50개 이상 `prompts` 배열에 넣으세요. 여기서는 각 요청에 최대 32토큰을 배정합니다.

```bash
opts=(--engine stream --batch-size 50 --capacity 2048 --max-new-tokens 32
      --rust-delta --retain-prefill --prefill-group 8 --refill
      --skip-idle-experts --compact-tail --jsonl)
python generate.py "$CKPT" --cached "$PRIV/ring-mid.safetensors" \
    --rust-w3 --rust-gate-kv "${opts[@]}" "${prompts[@]}"
python generate.py "$CKPT" --cached "$PRIV/microscale.safetensors" \
    "${opts[@]}" "${prompts[@]}"
```

이 구성에서 두 모델은 모든 어휘의 점수를 구합니다. W3는 순환 코드, P4는 네 레인이 공유하는 배율을 사용하는 전문가입니다. 각자 같은 파일로 한 번에 한 요청을 실행했을 때와 비교합니다. BF16의 결과가 그대로 필요하다면 무손실 경로를 선택하세요. 캐시 이름과 별개로 실행 전에 40개 층의 전문가 가중치가 모두 지원되는 형식인지 검사합니다.

단일 프롬프트에서도 W3와 P4의 [선택적 CUDA Rust 프리필](../../reports/qwen4-gb10/packed-prefill.md)을 기본으로 사용합니다. 전문가별로 배정된 행 수에 따라 위쪽과 아래쪽 투영의 구현을 고릅니다. 활성화된 실행기에서 이전 전문가 투영을 비교하려면 `with api.front.packed_prefill(False):` 안에서 실행합니다. 그래프를 사용할 때는 캡처 시점에 선택하세요.

W3와 P4가 저장한 INT8 어텐션 투영의 공유 폭은 기본 16행입니다. 위 `opts` 배열에 `--attn-tile 32`를 추가하면 17~128슬롯에서 두 묶음을 합칩니다. 예를 들어 50슬롯은 각 층에서 26행과 24행을 사용합니다. 이 두 양자화 모델에는 `--rust-attn-proj`를 추가하지 않습니다. [50·128슬롯 결과](../../reports/qwen4-gb10/packed-panels.md)에는 프리필과 디코딩이 구분되어 있습니다.

같은 전문가로 배정된 요청이 많으면 위 `opts`에 `--expert-tile 32`를 함께 지정할 수 있습니다. 기본은 8행이며 INT8 어텐션과 전문가의 공유 폭은 따로 정합니다. W3는 `--rust-w3`를 사용하고 P4는 캐시 형식으로 선택합니다. `--rust-experts`는 원본 가중치를 사용하는 옵션입니다. [한 전문가에 모인 행 수와 시간](../../reports/qwen4-gb10/packed-panels.md#같은-전문가가-필요할-때)에서 워크로드에 따른 차이를 확인하세요.

같은 50슬롯에서 잔차 혼합 가중치도 함께 읽으려면 `opts+=(--attn-tile 32 --expert-tile 32 --rust-mixer)`를 위의 두 명령 앞에 추가하세요. 이미 지정한 옵션이 있다면 한 번만 넣으면 됩니다. `--rust-mixer`는 17~128개 요청에서 어텐션·전문가 폭과 별개로 동작합니다. 종료 후 16슬롯 이하로 줄어든 그래프에는 적용되지 않습니다. [잔차 혼합 81쌍과 전체 생성의 속도 차이](../../reports/qwen4-gb10/packed-panels.md#잔차-혼합을-50행과-128행에-함께-적용한-결과)를 함께 확인하세요.

[세 옵션을 모두 켠 450문항](../../reports/qwen4-gb10/packed-queue.md#32행-투영과-잔차-혼합을-함께-켠-결과)에선 W3 242.12토큰/초, P4 230.07토큰/초였습니다. 같은 양자화 가중치에서 단일 요청과 출력 ID 및 로짓을 확인했습니다.

### 32슬롯으로 W3를 실행하려면

[세 가지 계산을 함께 검증한 예시](../../reports/qwen4-gb10/queue32.md)에서는 `--cached "$PRIV/ring-mid.safetensors" --w3-queue32 both --batch-state p4w16`을 사용합니다. 이때 32슬롯과 2,048토큰 캐시, 8개씩 프리필, 자동 재배정이 설정됩니다. `both`는 전문가와 어텐션 투영을 모두 바꿉니다. `planar`와 `paired`로 각각만 선택하거나 `base`로 기존 투영을 실행할 수 있습니다. `--batch-state`를 생략하면 기존 DeltaNet을 사용합니다. 이 모드에는 초안 생성과 끝부분 배치 축소를 함께 쓸 수 없습니다.

[32개 요청을 처리한 네 조합](../../reports/qwen4-gb10/state-vector.md#32개-요청에서-w3-전문가-입력과-상태를-함께-바꾸기)은 `--w3-queue32 both --batch-state p8w16 --rust-vocab32`에 `--vector-tiles`(W3 입력)와 `--vector-state`(DeltaNet 상태)를 독립적으로 추가합니다. 상태 벡터화에는 `p8w16`이 필요합니다.

[36개 질문의 CLI 실행과 정답 판정](../../reports/qwen4-gb10/queue-arithmetic.md)에는 입력과 응답을 비교하는 방법도 있습니다.

### 세 가지 혼합 배치로 실행하기

[혼합 가중치의 50슬롯 실험](../../reports/qwen4-gb10/blend-queue.md)에서는 `spread4`, `blend4`, `channel4`마다 [단일 요청과 같은 파일](../../reports/qwen4-gb10/blend4.md#gb10에서-사용하기)을 불러왔습니다. 위 예시의 `opts`와 `prompts`를 쓰면 다음처럼 실행할 수 있습니다.

```bash
python generate.py "$CKPT" --cached "$PRIV/channel4.safetensors" \
    "${opts[@]}" --attn-tile 32 --expert-tile 32 --rust-mixer "${prompts[@]}"
```

위쪽 투영과 아래쪽 투영의 형식은 각각 가중치에서 결정합니다. 혼합 파일에는 `--rust-w3`나 `--rust-gate-kv`를 추가하지 마세요. 같은 모델의 한 요청과 비교할 때는 같은 입력·생성 상한·종료 조건을 사용하세요. 여러 질문이 한꺼번에 도착하면 첫 토큰을 받기까지 빈 슬롯을 기다리는 시간이 길어질 수 있습니다.

원본과 같은 BF16 결과가 필요하면 [128개 묶음과 마지막 5건의 CLI 검사](../../reports/qwen4-gb10/lossless128.md#128개를-채우지-못하는-마지막-묶음까지-검증하기)의 `--bf16-batch128`을 사용합니다. 초안이나 어휘 선별과 함께 쓰지 않습니다. 부분 묶음은 실제 요청 수에 맞는 일반 경로를 사용합니다.

[W3 32슬롯에서 BF16 피연산자를 직접 쓰는 어텐션 투영](../../reports/qwen4-gb10/paired-panel.md#같은-워프-수에서-bf16-피연산자를-직접-주면)은 `--w3-queue32 both --batch-state p8w16 --vector-state --vector-tiles --rust-vocab32 --mixed-panel`을 사용했습니다. `--mixed-panel`은 `paired` 또는 `both`에만 추가할 수 있습니다.

위 W3 32슬롯 구성에 `--group-ple`를 추가하면 [임베딩, 위치 계산, PLE](../../reports/qwen4-gb10/group-ple.md)를 함께 처리합니다. `--row-norm`을 더하면 잔차와 다음 층의 RMSNorm도 합칩니다. 이 설정에서 첫 출력이 빨라지지는 않았습니다. 극소수에서의 동등성을 확인하려면 [공유 전문가와 Triton 경로의 수정](../../reports/qwen4-gb10/shared-down.md)을 포함해 다시 빌드하세요.

위 `--row-norm` 구성에서 `--pack-state-exponents`를 사용해 [FP32 상태의 지수](../../reports/qwen4-gb10/state-vector.md#fp32-상태의-지수만-무손실로-묶기)를 묶어 쓸 수 있습니다. `--group-qsa`는 [독립 어텐션 32개](../../reports/qwen4-gb10/group-qsa.md)를 함께 처리합니다. `--rust-group-qsa`까지 지정하면 확률과 값을 곱하는 부분을 CUDA Rust로 바꿉니다. 길이가 크게 다른 요청이 섞인 경우 `--group-qsa`만 쓴 쪽이 더 빨랐습니다.

### 128개 요청을 동시에 처리하려면

`--profile ring-mid --w3-batch128 fused`로 [W3 128슬롯 조합](../../reports/qwen4-gb10/queue128.md#w3-128개-요청의-어텐션과-잔차-정규화를-함께-바꾸기)을 사용합니다. `ring-mid` 캐시를 지정해도 됩니다. 모델의 40개 층에서 전체 어휘를 계산합니다. 8개씩 프리필하고 캐시는 2,048위치, 전문가와 어텐션 타일은 32행입니다. `base`는 같은 슬롯 설정에서 어텐션 투영과 PLE, 잔차 정규화만 기존 경로로 돌립니다. 아래의 프리필 옵션을 제외한 별도 그래프 옵션, 초안 생성과 자동 재배정은 함께 선택할 수 없습니다. 마지막 묶음이 128개보다 작으면 일반 경로를 씁니다.

`--qsa-long-first`는 `--rust-group-qsa`를 켰거나 `--w3-batch128`에서 `grouped`, `interleaved`, `striped`, `quad` 중 하나를 고른 경우에 추가할 수 있습니다. [유효 길이 513 이상인 요청](../../reports/qwen4-gb10/group-qsa.md#긴-요청의-두-kv-헤드를-먼저-계산하기)의 두 KV 헤드에 앞쪽 블록 번호를 배정합니다. 기본값은 꺼져 있습니다.

`--w3-batch128 grouped`는 같은 `fused` 설정에서 QSA를 32개씩 계산하고 DeltaNet의 상태를 벡터로 읽어 지수를 묶습니다. [같은 W3와 비교](../../reports/qwen4-gb10/queue128.md#w3-128개-요청에서-qsa와-deltanet을-함께-바꾸기)한 입력 포함 처리량은 659.37 → 689.54토큰/초였고 첫 토큰은 83.4ms 늦었습니다.

`--w3-batch128 interleaved`는 위의 `grouped`에 [어텐션 투영 순서 변경](../../reports/qwen4-gb10/queue128.md#128개-요청에서-int8-투영-순서-바꾸기)을 더합니다. 128개가 모두 512토큰에 도달한 측정에서 입력 포함 684.76 → 723.48토큰/초, 요청당 디코딩 5.93 → 6.30토큰/초였습니다.

[상태를 네 블록에 나누는](../../reports/qwen4-gb10/queue128.md#한-헤드의-deltanet-상태를-네-블록으로-나누기) `--w3-batch128 striped`도 같은 입력과 어텐션 투영을 사용합니다. DeltaNet의 128열을 32열씩 나눕니다. 이번 128건에서는 `interleaved` 대비 724.76 → 727.10토큰/초였습니다. 차이가 0.32%여서 기존 방식을 유지하면서 따로 선택하게 했습니다.

이 설정은 합산 처리량이 중요할 때 사용합니다. 128개를 한꺼번에 시작하면 첫 출력이 늦고 요청당 속도도 낮습니다.

### 첫 토큰까지의 대기 시간을 줄이려면

`--w3-queue32` 또는 `--w3-batch128`을 쓸 때 `--w3-join 8`이나 `--w3-join 16`을 추가할 수 있습니다. 8개나 16개씩 입력 투영을 묶고 출력의 합산 순서를 요청별로 유지합니다. 여기에 `--w3-chunk`를 추가하면 길이 33–64 또는 65–128이 같은 구간에 속하는 요청에 [DeltaNet 묶음 처리](../../reports/qwen4-gb10/prefill-shape.md#단독-실행의-합산-순서를-유지한-deltanet-묶음-처리)를 사용합니다. `--w3-single-down`은 [전문가에 토큰 하나가 배정된 경우의 하향 투영](../../reports/qwen4-gb10/w3-single.md)을 CUDA Rust로 계산합니다. 두 옵션 모두 `--w3-join`이 필요하며 따로 선택할 수 있습니다. 기본값은 모두 꺼져 있습니다. 입력 길이, 정렬과 묶음 조건이 맞지 않으면 해당 최적화를 건너뜁니다.

```bash
# 기존 ring-mid 설정에 추가할 인자
opts+=(--w3-queue32 both --batch-state p8w16 --vector-state --vector-tiles --rust-vocab32)
opts+=(--mixed-panel --group-ple --row-norm --pack-state-exponents --group-qsa --rust-group-qsa)
opts+=(--w3-join 8 --w3-chunk --w3-single-down)
```

이 조합은 입력 처리와 디코딩 옵션을 함께 선택하는 예시입니다. [128건에서의 두 토큰 측정](../../reports/qwen4-gb10/w3-single.md)은 어휘 전체와 W3 기준을 사용했습니다. 응답 길이와 동시 요청 수에 따라 성능이 달라집니다.

### JSONL 측정값 읽기

`--batch-size`가 2 이상인 경우 한 줄은 한 요청입니다. `batch_index`와 `slot`으로 묶여 있습니다. 측정은 이미 준비한 모델과 그래프를 사용합니다. 토큰화, 최초 그래프 생성, 문자열 복원과 화면 출력은 제외합니다.

| 필드 | 의미 |
| --- | --- |
| `ttft_seconds` | 해당 그룹의 첫 토큰이 CPU에 도착한 시간까지의 간격 |
| `finished_seconds` | 해당 요청의 마지막 토큰이 CPU에 도착할 때까지의 간격 |
| `decode_tok_s` | 이 요청의 첫 토큰 다음부터 마지막 토큰까지의 속도. 1토큰으로 종료하면 `null` |
| `total_seconds` | 가장 늦은 요청까지 그룹 전체를 처리한 시간. 그룹당 한 번만 합산 |
| `batch_tokens`, `batch_tok_s` | 그룹에서 실제로 내보낸 토큰의 총수와 그 수를 `total_seconds`로 나눈 값. 그룹 안에서 반복 기재 |

전체 처리량은 그룹별 `batch_tokens`의 합을 그룹별 `total_seconds`의 합으로 나눕니다. 한 사람의 생성 속도는 그 사람의 `decode_tok_s`에서 확인합니다. 곧바로 종료한 요청의 빈 슬롯은 생성량에 더하지 않습니다.

## 원본 대조와 재현

[측정 준비](STREAM.md)의 `CKPT`, `raw`, `private`, `DRAFT`를 사용합니다. `public-reference.json`과 `answer-traces/reference.json`은 `raw`의 상위 폴더에 있어야 합니다. `suite`는 [GPUwerk 질문 파일](public_suite.py)의 경로입니다. 측정 기록을 공유할 때는 공개용 JSON과 표만 사용합니다. 새 측정은 빈 출력 폴더에서 시작하고, 원본과 후보 측정 사이에 빌드를 바꾸지 않습니다.

```bash
set -e
umask 077
measure="$(dirname "$raw")"
python tile_bench.py "$measure/prefill" --records "$raw"
python tile_check.py "$measure/prefill" --records "$raw" --git --write

for mode in reference plain mtp2 dfauto; do
  python long_context.py "$CKPT" "$mode" "$raw" "$private" "$measure/long" \
    --dflash-root "$DRAFT"
done
python long_check.py "$measure/long" --records "$raw" --git --complete --write

for mode in reference batch; do
  python batch_run.py "$mode" "$CKPT" "$suite" "$raw" "$private" "$measure/batch"
done
python batch_check.py "$measure/batch" --records "$raw" --git --write
```

집계 명령의 `--write`를 빼면 이미 만든 표와 원자료의 일치를 검사합니다. 같은 GPU에서 둘 이상의 실행을 겹치지 않습니다. [긴 문맥 검사기](long_check.py)는 길이 경계와 다른 입력으로 초기화한 뒤의 재호출을 확인합니다. [그룹 검사기](batch_check.py)는 요청 24개를 묶는 순서를 바꾸고 각 그룹 크기에서 세 번씩 같은 토큰 수를 생성합니다. 원본 대조에서는 64개 고정 출력의 로짓과 종료 처리 후 점수, 상태, 별도 한국어 입력의 자연 종료를 검사합니다. 그리디 전용 속도 측정은 같은 토큰열을 다시 확인합니다.

각 용량에서 128개를 생성하는 실험은 같은 디코더에서 한 단계씩 바꿔 경로별로 세 번 측정합니다. 두 경로를 비교할 때는 실행 순서를 번갈아 배치합니다. 각 쌍의 전체 로짓, 종료 처리 후 점수, 캐시는 시간 측정 전에 대조합니다.

| 디코더 | 바꾸는 입력 처리 단계 | 고정한 조건 |
| --- | --- | --- |
| `plain` | 순서가 있는 인덱스 → Rust 그룹 선택 | 양쪽에 분할 SDPA |
| `mtp2` | 분할 SDPA → Rust 어텐션 | 같은 그룹 비트 |
| `dfauto` | 별도 행렬 곱과 삼각행렬 풀이 → Rust 준비와 풀이 | 같은 상태 갱신 |
| `rust-mtauto` | 기존 전문가 처리 → Rust 프리필 | 같은 W1 초안 검색 |

`mtp2`에는 검증 위치 세 개를 [이전 어텐션 경로](../gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/causal.py)로 처리하는 그래프도 함께 준비합니다. 이때 프리필과 마지막 한 토큰의 처리, 초안 모델은 그대로 둡니다. 기본 경로, 프리필 대조군, 검증 대조군이 실행 순서의 각 자리에 한 번씩 오도록 돌립니다. `verification_ratio`는 검증 대조군에 대한 기본 경로의 첫 토큰 이후 생성 속도 중앙값 비율입니다. 채택 개수별 빈도와 마지막 단독 실행 수도 비교합니다.

전체 디코더 간의 차이에는 초안과 검증 방식의 차이도 들어갑니다. 커널의 효과는 같은 행의 두 경로로 비교합니다.

## 별도 평가에 사용한 응답의 시간 측정

[문항과 채점 방식](../../reports/qwen4-gb10/evaluation-plan.md)은 그대로 둡니다. [원본 및 KREW 평가](STREAM.md)와 [외부 평가](COMMUNITY.md)를 모두 끝낸 뒤 실행합니다. 각 모델에 대응하는 공개 기록을 `$measure/holdout`에 둡니다. 변환한 저비트 파일은 `$private`에 둡니다. 이때 생성했던 텍스트나 정답을 다음 토큰 선택에 사용하지 않습니다.

```bash
for name in lossless-plus compact-fast channel-3 channel-4 coupled-4 reference; do
  python response_time.py "$CKPT" "$name" "$raw" "$private" \
    "$measure/holdout" "$measure/response"
done
python response_check.py "$measure/response" --evidence "$measure" \
  --git --complete --write
```

`--evidence`의 루트에는 `holdout`, `lowbit`(기존 `raw`에 해당), `external`, `community`가 필요합니다. 같은 문항의 입력 ID, 출력 ID, 길이, EOS가 모두 맞아야 시간을 채점표와 연결합니다. 원래 판정에는 전체 로짓을 보존하는 검증을 사용하고 시간에는 그 작업을 제외합니다. 발행된 표만 검증할 때는 저장소에서 `python -BES response_check.py --git --complete`를 실행합니다.

`--w3-batch128 quad`는 같은 `interleaved`에서 [반 워프당 출력 채널 수를 2개에서 4개로](../../reports/qwen4-gb10/queue128.md#한-번에-출력-채널-네-개를-계산하는-int8-어텐션) 늘립니다. 128건 × 512토큰에서 입력 포함 725.18 → 729.92토큰/초(+0.65%)였습니다. DeltaNet은 `interleaved`와 같은 16워프를 유지합니다.
