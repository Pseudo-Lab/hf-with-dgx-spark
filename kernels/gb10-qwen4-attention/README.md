# DGX Spark에서 Qwen 4 어텐션 커널 실행하기

[전체 모델 실험](../../reports/qwen4-gb10/attention.md) · [첫 장비 결과](../../reports/qwen4-gb10/gb10-01/attention) · [커널 카드](CARD.md) · [이전 RMSNorm 커널](../gb10-rmsnorm-gated/README.md)

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 텍스트 디코더의 선형 어텐션 30개와 희소 어텐션 10개에 사용할 실험용 패키지입니다. 기존 모델에 `optimize`를 적용하거나, 한 토큰용 그룹 쿼리 어텐션(GQA)을 `decode_attention`으로 직접 호출할 수 있습니다. 기존 RMSNormGated 패키지 없이도 두 API를 사용할 수 있습니다. 전체 모델 비교 스크립트에서는 두 패키지를 함께 씁니다.

## 저장된 결과만 검사하기

저장소 루트에서 Python 3.12로 실행합니다. GPU와 가중치가 필요 없습니다. [검사 코드](summarize.py)와 [항목별 검사](record_checks)는 원본 파일 해시, 실행 환경, 커널 실행 횟수, 비교한 원소 수, 불일치 수, 측정 순서, 중앙값과 정답 수를 다시 확인합니다. 저장된 집계와 실행 기록을 검증하는 단계입니다. 텐서를 직접 대조하려면 아래 전체 모델 실험을 실행하세요.

```bash
python3 kernels/gb10-qwen4-attention/summarize.py
python3 kernels/gb10-qwen4-attention/test_records.py
```

[검증기 테스트](test_records.py)는 임시 복사본에서 한쪽 로짓의 비트 차이를 1개로 기록하거나, 원래 있어야 하는 커널 호출을 삭제하는 등 기록을 일부러 바꿉니다. 요약을 새로 쓰기 전에도 이런 오류를 거부하는지 확인합니다.

## 패키지 빌드

첫 장비는 Linux aarch64, NVIDIA GB10(SM 12.1), 드라이버 580.196.07, CUDA 13.0, Python 3.12.14를 사용했습니다. Git, GCC, Docker, uv가 필요합니다. 이미 같은 가상환경이 있다면 활성화한 뒤 빌드부터 시작하세요.

```bash
uv venv --managed-python --python 3.12.14 .venv
source .venv/bin/activate
uv pip install -r kernels/gb10-rmsnorm-gated/requirements.txt 'nvidia-cublas==13.1.1.3'
cd kernels/gb10-qwen4-attention
./build.sh
python -m pytest -q tests
kernels benchmark ./build --iterations 100 --warmup 30
```

[빌드 스크립트](build.sh)는 두 커널이 공유합니다. 임시 복제본에서 고정된 Hugging Face kernel-builder 0.19.1로 설정, 빌드, 로딩을 확인하고 `build/`에 복사합니다. Docker가 실행 중이어야 합니다. 첫 장비에서는 중첩 네임스페이스를 사용할 수 없어 Nix가 내부 샌드박스를 자동으로 해제했습니다. [build.toml](build.toml)의 `huggingface-KREW/gb10-qwen4-attention`은 Hub 배포 후보입니다. 여기서는 로컬 빌드만 사용하며 원격 저장소에 쓰지 않습니다.

## 모델 없이 한 토큰 비교하기

이후 명령은 모두 `kernels/gb10-qwen4-attention`에서 실행합니다. 입력은 쿼리 헤드 16개, KV 헤드 2개, 헤드 폭 256, 공유 불리언 마스크입니다. 마스크의 `True`가 허용하는 토큰입니다. 아래 코드는 검증 예시라서 원본을 한 번 실행합니다. 실제 사용 시에는 `decode_attention`만 호출하면 됩니다.

```python
from pathlib import Path

import kernels
import torch

kernel = kernels.get_local_kernel(Path("build").resolve())
with torch.inference_mode():
    torch.manual_seed(741)
    q = torch.randn(1, 16, 1, 256, dtype=torch.bfloat16, device="cuda")
    k, v = torch.randn(2, 1, 2, 2048, 256, dtype=q.dtype, device=q.device)
    mask = (torch.arange(2048, device=q.device) % 3 != 0).view(1, 1, 1, -1)
    out = kernel.decode_attention(q, k, v, mask)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.view(1, 2, 8, 256), k, v, mask
    ).reshape_as(q)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
```

여러 요청을 한 번에 처리할 때는 쿼리 `[B, 16, 1, 256]`, 키와 값 `[B, 2, N, 256]`, 마스크 `[B, 1, 1, N]`을 전달합니다. 각 요청에 서로 다른 마스크를 사용할 수 있습니다. `B`가 1, 2, 3, 4이면 `B × N ≤ 1,048,576`까지, `B`가 8이면 `N ≤ 1,024`까지 전용 커널을 사용합니다. 그 밖의 유효한 입력은 원본 SDPA로 처리합니다.

## 이미 로드한 모델에 적용하기

**비교 기준을 먼저 고정하세요.** 비트 일치는 같은 입력 ID, 배치 크기, 패딩, 캐시와 구간 분할을 사용한 PyTorch 실행을 기준으로 합니다. 같은 질문을 원본에 단독으로 넣을 때와 여러 행으로 넣을 때는 선택하는 토큰이 달라질 수 있습니다. 단독 실행과 같은 출력이 필요하면 다음 예시처럼 각 요청을 패딩 없이 한 번씩 `generate`에 전달하고 커널 연결만 공유하세요.

Transformers 5.27.1의 원본 BF16 평가 모델과 동적 캐시를 사용합니다. `inputs`에는 토크나이저가 반환한 CUDA 입력을 넣습니다. `optimize`는 해당 인스턴스의 호출 방법만 임시로 바꾸며 예외가 나도 복원합니다. 모델은 `torch.inference_mode()`에 들어가기 전에 로드하세요. 그래야 감쇠 계수에 쓰는 가중치의 버전을 확인할 수 있습니다. 한 번에 한 호출자가 모델을 소유하고, 컨텍스트 안에서 가중치와 설정을 고정하세요.

```python
model.eval()
with torch.inference_mode(), kernel.optimize(model):
    ids = model.generate(
        **inputs, max_new_tokens=32, do_sample=False,
        use_cache=True, cache_implementation="dynamic", disable_compile=True
    )
```

[기존 단일 패스 정규화](../gb10-rmsnorm-gated/README.md)까지 적용한 리포트의 `suite`를 재현하려면 먼저 두 패키지를 빌드하세요. 아래 코드는 캐시한 체크포인트에서 모델을 읽어 여러 요청을 같은 설정으로 처리합니다. 경로를 `"graph"`로 바꾸면 그래프도 한 번만 준비합니다. 입력이 하나일 때는 `"suite"`를 권합니다.

```python
import torch
from verify_attention import Select, b, q

model, tokenizer, original, _ = b.load_runtime()
with torch.inference_mode():
    select = Select(model, original)
    try:
        select("suite")
        for prompt in ("30과 42의 최대공약수를 구해 줘.", "프리필을 한 문장으로 설명해 줘."):
            inputs = q.encode(tokenizer, prompt)
            ids = model.generate(**inputs, generation_config=q.greedy(model, 128))
            answer = ids[0, inputs["input_ids"].shape[1]:]
            print(tokenizer.decode(answer, skip_special_tokens=True))
    finally:
        select("baseline")
```

`features`에 이름을 지정하면 일부만 적용할 수 있습니다. `kernel.optimize(model, {"qsa", "rope", "sdpa"})`는 희소 어텐션에 쓰이는 세 기능을 켭니다.

| 이름 | 적용 대상 | 원래 연산을 유지하는 부분 |
| --- | --- | --- |
| `conv` | 선형 어텐션의 4탭 인과 합성곱과 SiLU | PLE의 팽창 합성곱 |
| `prefill` | Gated DeltaNet의 입력 준비, 블록별 출력 및 상태 갱신 | 누적합, 지수, 행렬곱, 삼각 연립방정식 풀이 |
| `recurrent` | 한 토큰의 Q/K 정규화와 상태 갱신, `conv`와 함께 쓸 때 감쇠·시그모이드 조회 | 조회 조건을 벗어날 때 원래 계수 계산 |
| `rope` | Q/K 정규화와 처음 64개 채널의 회전 | 위치 각도 계산 |
| `qsa` | 4토큰 그룹, 선택 범위와 위치 복원, 마스크 | BF16 누적, 동점이 있는 `topk` |
| `sdpa` | 한 토큰의 마스킹된 GQA, 짧은 추가 입력에서 KV 공유 | 여러 토큰을 처리하는 SDPA 계산 자체 |
| `residual`, `gates` | 4갈래 잔차 혼합, 그룹 정규화, 출력 게이트 | 선형 투영 |
| `experts` | 1·2·3·4·8행의 `batched_mm`에서 토큰당 8개 전문가의 가중치를 직접 읽는 투영과 3·4·8행의 중복 읽기 감소 | 라우터, 게이트, 가중합과 `grouped_mm` |

### 입력에 따라 달라지는 동작

- **새 프롬프트**에서 배치 1·2·3·4·8이고 배치 크기와 입력 길이의 곱이 8,192 이하면 여러 행의 희소 인덱싱, 부분 RoPE와 Gated DeltaNet 프리필에 전용 경로를 사용합니다. 마스크는 행마다 다를 수 있습니다. 한 번에 처리하는 입력의 크기와 캐시의 전체 길이는 구분합니다.
- **한 토큰을 생성**할 때 `conv`와 `recurrent`가 모두 켜져 있으면 [감쇠 계수 표](torch-ext/gb10_qwen4_attention/decay.py)를 사용합니다. 고정된 가중치에서 층마다 32개 헤드의 BF16 입력 65,536개를 전부 열거해 FP32 결과를 검증합니다. 30개 층의 표가 47.81 MiB이고 인덱스 등은 별도입니다. 가중치 버전을 확인할 수 없거나 표에 오차가 있으면 원래 계수 계산을 유지합니다. 이 표는 모델 객체에 연결되며 커널을 다시 연결해도 재사용합니다.
- **기존 캐시에 여러 토큰을 추가**할 때는 배치 1에서 총 키 수 `N`이 256~1,048,576이고 추가 토큰 수 `T`가 `2 ≤ T ≤ min(512, N // 2)`이면 두 KV 헤드의 저장 공간을 공유합니다. 한 토큰 커널과 별도로 동작하며 PyTorch의 메모리 효율형 SDPA가 선택돼야 합니다. `generate` 뒤에 직접 `model(..., cache=...)`을 호출할 때는 [실험 예제](verify_batches.py)처럼 현재 구간의 텍스트 `position_ids`를 명시하세요. 이전 배치의 위치 정보가 남아 있을 수 있습니다.
- **전문가 투영**은 PyTorch가 처리할 `batched_mm`과 같은 두 가지 모양에만 적용합니다. 토큰 행이 3·4·8개면 선택된 전문가 번호를 한 번 정렬해 두 투영에서 공유합니다. 각 투영의 결과를 원래 순서에 저장해 게이트와 마지막 가중합의 순서를 유지합니다. 여기서 행 수는 배치와 입력 길이를 곱한 값입니다.

`graphs=True`는 선택 사항입니다. 전체 기능을 켜고 `torch.inference_mode()` 안에서 고정된 평가 모델을 한 스레드와 한 스트림으로 반복 호출할 때 사용하세요. 배치 1에서 한 토큰을 처리하는 잔차 혼합과 MoE 블록만 캡처합니다. 캐시와 어텐션은 매 단계 실제 입력을 받습니다. 내부 훅이 필요하면 그래프 옵션을 끄세요. 가중치를 바꾸기 전에는 컨텍스트를 종료하세요. 요청별 캡처 비용을 피하려면 여러 요청을 하나의 컨텍스트에서 실행합니다.

### 긴 입력의 DeltaNet 스캔

[감쇠 계산을 통합하는 CUDA Rust 옵션과 12개 입력에서의 검증](../../reports/qwen4-gb10/context.md#deltanet-감쇠를-사용할-때-계산하기)을 참고하세요. 이 옵션은 `fused_delta_prepare(inline_decay=True)`로 선택할 수 있습니다. 기본 동작은 유지됩니다.

이미 패키지를 `kernel`로 불러왔다면 프리필 전에 `rust_scan()`을 엽니다. 한 번에 한 요청, 프리필 길이 256~32,768, 지원하는 GB10 환경에서만 선택합니다. 64토큰 청크의 중간 텐서 형식, FP32 연산 정책, 16바이트 정렬과 장치 검사를 통과해야 합니다. 조건이 맞지 않으면 기존 경로를 유지합니다.

```python
with torch.inference_mode(), kernel.optimize(model), kernel.rust_scan() as calls:
    output = model(**inputs, use_cache=True)
print(calls["delta_scan"])
```

대상 40층 모델에서 한 번의 지원되는 프리필을 실행하면 30입니다. 카운터에는 그래프 캡처 중 호스트가 호출한 횟수도 들어갑니다. 이미 캡처한 그래프를 재생하면 캡처 당시의 구현이 그대로 실행되고 카운터는 올라가지 않습니다. [비트 검증과 전체 모델 결과](../../reports/qwen4-gb10/delta-scan.md)에서 설정과 범위를 확인할 수 있습니다.

### 긴 입력에서 키를 먼저 읽기

패딩 없는 단일 입력이 2,049~32,768토큰이면 다음 옵션을 쓸 수 있습니다. `model`은 평가 모드이며 `kernel`은 이 패키지입니다.

```python
with torch.inference_mode(), kernel.optimize(model), kernel.pipelined_qsa() as calls:
    output = model(**inputs, use_cache=True)
print(calls["attend_prefetch"])
```

새 커널로 40층 프리필을 모두 마치면 10이 표시됩니다. 장치, 자료형, 어텐션 백엔드 또는 수치 검사를 통과하지 못하면 기존 경로를 유지합니다. 이전 어텐션을 재사용하고 남은 구간만 계산할 때도 기존 경로를 씁니다. 프리필 그래프를 캡처하는 도중에는 이 경로를 사용하지 않습니다. [단일 스트림 생성기](../gb10-qwen4-lowbit/generate.py)에서는 `--pipelined-qsa`입니다. [길이별 측정](../../reports/qwen4-gb10/pipelined-qsa.md)과 [마지막 타일의 부호 처리 수정 결과](../../reports/qwen4-gb10/qsa-zero.md)을 함께 확인하세요.

### 여덟 헤드가 같은 키를 사용할 때

`pipelined_qsa(skip_empty=True, grouped=True)`는 한 블록에서 네 위치의 쿼리 헤드 8개를 함께 처리합니다. 2,049~32,768토큰의 프리필에서 지원하는 마스크와 형상에만 `attend_grouped`를 사용합니다. 같은 키·값 헤드를 공유하는 쿼리의 합집합에 없는 조각은 읽지 않습니다. 내적 순서와 음의 0 처리는 기존 경로와 같습니다. [실제 모델 실험](../../reports/qwen4-gb10/grouped-query.md)에서 어텐션만 바꿨을 때 32,257토큰 처리량은 BF16 +7.79%, W3 +8.54%였습니다.

### 같은 문서의 수정본을 처리할 때

단일 사용자의 연속된 요청에서만 사용하세요. `runner`는 [스트림 실행기](../gb10-qwen4-lowbit/README.md), `kernel`은 이 어텐션 패키지입니다. 다음 예시는 16토큰의 응답 세 개를 각각 생성합니다. 각 입력은 패딩 없는 단일 요청입니다.

```python
with (
    torch.inference_mode(),
    kernel.rust_scan(),
    runner.reuse_expert_rows() as experts,
    kernel.reuse_qsa() as qsa,
    kernel.reuse_delta(max_bytes=6 << 30) as delta,
):
    for ids in (document, edit_one, edit_two):
        reply = runner.generate(ids, 16, fixed=True)
        print(reply)
    print(sum(r.action == "hit" for r in delta))
```

첫 입력에서 저장한 값을 각 수정본과 대조합니다. 전문가 행, 희소 어텐션, DeltaNet은 각각 독립적으로 켤 수 있습니다. `max_bytes`는 DeltaNet에 저장하는 텐서의 한도입니다. 전문가와 희소 어텐션의 저장 공간, 임시 텐서는 별도로 필요합니다. 같은 모델과 가중치, CUDA 스트림을 유지하고 세션을 벗어나면 저장했던 입력과 상태의 참조를 해제합니다. [문서별 시간과 추가 메모리](../../reports/qwen4-gb10/attention-prefix.md)를 확인하세요.

## 전체 모델 재현

첫 장비의 128GB 통합 메모리에서 가중치 샤드 33개를 읽고, 약 41GB인 PLE n-gram 표를 파일로 매핑해 CPU에 둡니다. 나머지는 GPU에 둡니다. 체크포인트 캐시 약 114GB 외에 임시 파일과 빌드 공간이 필요합니다. 동일한 장비에서 큰 모델이나 GPU 벤치마크를 함께 실행하면 결과에 영향을 줄 수 있습니다.

```bash
../gb10-rmsnorm-gated/build.sh
hf download Qwen/Qwen4-35B-A3B \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --include '*.safetensors' --include 'model.safetensors.index.json' \
  --include 'config.json' --include 'generation_config.json' \
  --include 'tokenizer-compat/*' --max-workers 5
hf download HAERAE-HUB/KMMLU --repo-type dataset \
  --revision d61b3f19e552c576bf5960dd24289763edc36a88 \
  data/Computer-Science-test.csv data/Information-Technology-test.csv \
  data/Education-test.csv data/korean-history-test.csv data/math-test.csv
```

장비별 새 폴더를 정합니다. 첫 장비의 `gb10-01`은 [기존 비교 기준](../../reports/qwen4-gb10/gb10-01)으로도 사용합니다. 팀의 다른 두 장비에서는 각각 `gb10-02`, `gb10-03`에 기록하세요.

```bash
dest=../../reports/qwen4-gb10/gb10-02/attention
export HF_HUB_OFFLINE=1
export TORCHINDUCTOR_COMPILE_THREADS=1
python measure_attention.py --output "$dest"
python verify_batches.py --output "$dest"
python verify_attention.py --output "$dest"
python standalone.py --output "$dest"
python batch_effect.py --output "$dest"
python long_context.py --output "$dest"
python summarize.py "$dest" --write
python summarize.py "$dest"
python plot.py "$dest"
```

[독립 실험](standalone.py)은 기존 RMSNormGated 빌드 없이도 실행할 수 있습니다. 모델을 새로 로드하고 임시 Triton 캐시를 사용해 컴파일을 포함한 첫 호출과 그다음 호출을 따로 잽니다. 이어서 기존 패키지를 연결하지 않은 상태에서 어텐션만 켰을 때와 기본 설정을 비교합니다. 5,118토큰 프롬프트에서는 생성 중에 KV 길이가 5,120을 넘습니다. [다른 백엔드 비교](alternatives.py)는 원본의 첫 디코딩 단계에서 10개 층의 Q·K·V와 마스크를 복사해 같은 입력을 전용 커널과 PyTorch·Transformers의 여러 경로에 따로 넣습니다. FlexAttention 경로 두 개는 `torch.compile`로 각각 컴파일합니다. cuDNN을 사용할 수 없으면 미지원으로 기록합니다. 이 비교값은 생성이나 속도 측정에 사용하지 않습니다.

[배치 실험](verify_batches.py)은 배치 2·3·4·8에서 같은 질문 묶음을 원본, 어텐션만 연결한 모델, 새 패키지 기본 설정에 제공합니다. 왼쪽 패딩, 32개 생성 토큰 전체의 어휘 로짓과 점수, 처음 8단계의 레이어별 텐서와 동적 캐시를 비교합니다. 추가로 배치별 커널 전환 지점을 지나며 8토큰을 생성합니다. 같은 프롬프트를 20개 구간으로 나눈 실험에서는 모든 입력 위치의 로짓과 캐시 상태를 봅니다. 4토큰씩 8번 이어 넣는 별도 실험은 KV 공유 전후를 비교합니다. [전문가 연산 실험](replay_routes.py)은 라우터가 실제로 선택한 160회분 입력을 배치별로 다시 계산합니다. 시간 측정에는 검사용 훅을 사용하지 않습니다.

[배치 크기 대조 실험](batch_effect.py)은 원본 모델의 첫 질문을 단독으로 처리한 경우, 다른 질문과 묶은 경우, 그 질문을 반복한 경우를 구분합니다. 첫 질문의 입력 ID와 마스크를 고정합니다. 두 답변이 같은 입력 이력을 공유하는 단계까지만 로짓의 차이를 세고, 첫 입력과 첫 캐시 업데이트에서 가장 먼저 달라진 관측 지점을 찾습니다. 같은 배치 안의 최적화 전후는 생성한 32단계를 모두 대조합니다.

[긴 문맥 실험](long_context.py)은 코드 입력을 반복한 뒤 앞의 32,768토큰을 일곱 구간으로 나눕니다. 16,384개 키를 넘을 때의 GQA 계산 경로를 확인하고 네 경로가 각자 고른 토큰을 계속 넣습니다. 원본, SDPA를 원본에 맡긴 어텐션 5개 기능, 어텐션 6개 기능, 기본 설정의 동적 캐시는 독립적입니다. 구간별 마지막 로짓, 이어서 실행하는 776단계의 로짓, 32개 지점의 캐시를 비교합니다. 길이 32인 24개 구간의 시간은 `generate`를 거치지 않는 연속 디코딩으로 따로 기록합니다.

[연산별 실험](measure_attention.py)은 합성 입력과 실제 체크포인트의 일부 블록을 사용합니다. [감쇠 계수 비교](activation_study.py)는 체크포인트에서 30개 층의 가중치를 읽어 CUDA 함수별 반올림 차이를 셉니다. [전체 모델 실험](verify_attention.py)은 같은 프로세스에서 모델 한 개를 로드해 각 경로를 번갈아 실행합니다. `--stages trace wide sample`로 정확성 검사만 먼저 실행할 수도 있습니다. 이 경우 별도 임시 폴더를 사용하세요. 요약은 전 단계를 실행한 결과가 필요합니다.

- `trace`, `wide`는 레이어별 출력, 재귀 상태, KV, 선택 위치, 전체 어휘 로짓과 점수를 비교합니다. `sample`은 시드와 왼쪽 패딩을 바꿉니다.
- `setup`은 준비된 커널을 다시 연결하는 비용입니다. `speed`와 `sustained`는 검사용 훅 없이 32토큰과 128토큰을 생성합니다.
- `quality`는 KMMLU 250문항과 JSON 32문제를 풉니다. `long`은 두 응답의 종료 토큰까지 모든 단계의 로짓을 다시 대조합니다.

## 지원 범위

- PyTorch `2.14.1+cu130` 커밋 `5c488690`, Triton 3.8.0, Transformers 5.27.1과 GB10에서 검증했습니다. MoE에는 cuBLAS 13.1.1.3과 기본 `batched_mm` 선택이 필요합니다. 기울기 추적과 CUDA autocast를 끈 상태입니다.
- 전체 모델 기준은 Qwen4-35B-A3B, 배치 1과 별도 시험한 배치 2·3·4·8, BF16, `sdpa`, `experts_implementation="auto"`, 동적 캐시, FLA와 causal-conv1d 확장 미설치입니다. 한 번에 처리한 프리필은 최대 8,192토큰이며 나눠서 채운 입력은 32,768토큰입니다. KV 길이 1,048,576은 한 토큰 GQA 단독 실험 범위입니다.
- 각 연산은 지원 조건을 검사합니다. SDPA와 전문가 행렬곱은 [장치·연산·행 수별 합성 입력 검사](torch-ext/gb10_qwen4_attention/checks.py)에서 비트가 달라지면 원래 연산에 맡깁니다. 한 토큰 GQA와 여러 토큰의 KV 공유는 서로 다른 검사를 사용합니다. 초기화가 끝나면 같은 입력으로 원본과 후보를 동시에 계산하지 않습니다. 버전, 자료형, 모델 구현 또는 백엔드가 달라지면 동등성을 다시 검증하세요.
- [Apache-2.0](LICENSE) 커널 예제입니다. 모델 가중치와 KMMLU 원문은 저장소에 포함하지 않습니다.

### 짧은 문맥의 희소 어텐션

Qwen4 인덱서가 4토큰씩 묶은 그룹이 512개 이하이면 유효한 그룹을 전부 선택할 수 있습니다. 이 구간에서 선택 점수를 외부로 내보낼 필요가 없는 호출은 그룹별 유효 토큰 순위로 마스크를 만듭니다. 패딩과 부분 그룹을 그대로 처리하며 인덱서 키와 꼬리 상태를 계속 갱신합니다. 선택 예산을 넘는 경우에는 아래 조건에 따라 그룹을 고릅니다.

[전용 디코더](../gb10-qwen4-lowbit/README.md)는 단일 요청의 현재 길이를 GPU에 저장해 2,048위치까지 같은 CUDA 그래프를 재사용합니다. [경계 검사](tests/test_bounded.py)에서 쓰지 않는 KV 공간을 NaN으로 덮고 재생 길이를 줄여 기본 SDPA와 비교합니다. 기존 장문 측정의 원본 커밋과 새 실험의 커밋은 각 실행 기록에 별도로 남깁니다.

### 긴 문맥에서 그룹 고르기

[CUDA Rust 인덱서](SELECTOR.md)는 2,049~32,768토큰의 단일 프리필에서 필요한 내적만 계산하고, SDPA에 필요한 선택 여부를 그룹당 한 비트로 전달합니다. 4개 헤드의 FP32 합산 순서와 512번째 점수에서 동점인 그룹을 검사합니다. 긴 프리필을 처리할 때 SDPA는 각 쿼리 구간에 마지막 마스킹 타일을 하나 더 남겨 기존 반올림 순서를 보존합니다. 인덱서를 직접 호출하면 순서가 있는 인덱스를 반환합니다.

설치용 빌드는 포함된 SM 12.1 PTX를 패키징합니다. 실행에는 PyTorch CUDA 환경의 `cuda.bindings`가 필요합니다. Rust 코드를 바꾸는 경우 [PTX 재빌드 방법](SELECTOR.md#빌드와-재현)을 따르세요. 기존 커밋의 측정 결과에는 이 변경을 소급해 적용하지 않습니다.

[긴 입력용 CUDA Rust 커널](PREFILL.md)은 그룹 비트를 직접 읽는 BF16 어텐션과 Gated DeltaNet의 FP32 행렬 구성 및 삼각행렬 풀이를 처리합니다. 기존 결과의 입력 범위는 위에 표시했습니다. 새 경로의 지원 상한은 한 요청당 32,768토큰입니다.

### 여러 위치를 한꺼번에 검증할 때의 인덱서

[`ranking.scores`](torch-ext/gb10_qwen4_attention/ranking.py)는 질의가 1~8개 또는 16개이고 그룹이 1,024·2,048·4,096·8,192개일 때 [순서를 고정한 내적](src/index.rs)을 사용합니다. 질의는 BF16 `[D, 1, 4, 128]`, 키는 BF16 `[1, W, 128]`이고 두 텐서 모두 연속이며 시작 주소가 8바이트 경계에 있어야 합니다. 결과는 FP32 `[D, 4, W]`입니다. 지원 장치, 정밀도 설정, 합성 입력의 준비 검사를 통과한 뒤 자동으로 선택합니다.

32K 캐시에서 16개의 질의를 하나의 64행 행렬로 평탄화하면 마지막 선택 그룹이 달라질 수 있습니다. [반례와 36가지 입력 크기별 속도](../../reports/qwen4-gb10/index-order.md)를 참고하세요. [Hugging Face 벤치마크](benchmarks/benchmark.py)의 `Qwen4RankedAttention`은 선택 마스크와 최종 출력의 비트를 각각 확인합니다.
