# GB10에서 Qwen 4의 RMSNormGated 실행하기

Qwen4-35B-A3B의 선형 어텐션 블록은 정규화한 값에 채널별 가중치와 sigmoid 게이트를 곱합니다. 이 디렉터리에는 세 연산을 한 번에 처리하는 Triton 구현, Hugging Face Kernels 빌드 설정, 원본과 비교하는 테스트가 있습니다.

[GB10 단일 커널 검증](../../reports/qwen4-gb10/single.md) · [기존 검사 비용](../../reports/qwen4-gb10/exact.md) · [첫 측정 리포트](../../reports/qwen4-gb10/README.md) · [English kernel card](CARD.md) · [Transformers 구현](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L102-L120)

## 1. 환경 준비

Linux aarch64, NVIDIA GB10(SM 12.1), CUDA 13.0 호환 드라이버, GCC, Git, Docker, uv를 사용합니다. 루트에서 시작합니다. 패키지와 Nix 캐시를 위해 여유 디스크 공간을 확보하세요. 첫 빌드는 수 GB를 다운로드합니다.

```bash
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
uv venv --managed-python --python 3.12.14 .venv
source .venv/bin/activate
cd kernels/gb10-rmsnorm-gated
uv pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_properties(0))'
```

- uv가 없다면 저장소 루트에서 `python3 -m venv .local/tools`, `.local/tools/bin/pip install uv==0.13.15`, `export PATH="$PWD/.local/tools/bin:$PATH"`를 차례로 실행합니다.
- 관리형 Python에는 Triton JIT 컴파일에 필요한 `Python.h`가 포함됩니다. PyTorch 휠은 CPython 3.12와 Linux ARM64용입니다.
- 이 환경의 `uv pip check`는 PyTorch가 고정한 `nvidia-cusparselt-cu13==0.8.1`의 내부 플랫폼 태그 `manylinux2014_sbsa`를 경고합니다. 실제 공유 라이브러리는 AArch64였으며 아래 GPU 테스트를 통과했습니다.

## 2. 패키지 빌드와 테스트

```bash
./build.sh
python -m pytest -q tests
python check_qwen4.py
kernels benchmark ./build --iterations 100 --warmup 30
```

`kernels benchmark`는 `rms_norm_gated_gb10`의 단일 실행 경로를 사용합니다. [네 패키지의 검사 방법](../gb10-qwen4-lowbit/CUDA-RUST.md#모델을-받지-않고-hf-패키지-확인하기)에서 입력과 비교 기준을 확인할 수 있습니다.

`build.sh`는 임시 Git 복제본에서 고정된 Nix 이미지와 Hugging Face `kernel-builder`를 사용합니다. Docker에는 호스트의 GPU나 Hub 인증 정보가 필요 없습니다. 빌드 결과는 `build/torch-cuda`에 생성됩니다. Python 테스트와 벤치마크는 호스트의 GB10에서 실행합니다. 커널 코드를 바꾼 뒤에는 다시 빌드하세요.

`check_qwen4.py`는 공개 체크포인트에서 0번 선형 어텐션 블록에 필요한 BF16 가중치만 HTTP Range로 가져와 `.local/`에 보관합니다. 첫 실행에는 네트워크가 필요합니다. 프록시가 Range를 무시하면 전체 샤드를 받지 않고 중단합니다. 원본과 교체 후의 블록 출력을 비교하며 각 입력에서 Triton 실행이 정확히 한 번인지 확인합니다. 나머지 연산은 양쪽 모두 Transformers 구현을 사용합니다. 별도 가속 패키지가 없으면 `causal_conv1d`와 `flash-linear-attention` 관련 경고가 나올 수 있습니다.

## 3. 비교할 결과 기록

같은 터미널에서 실행합니다. 두 번째와 세 번째 기여자는 각각 빈 `gb10-02`, `gb10-03` 경로를 사용합니다. 기존 결과를 보존하기 위해 새 측정은 새 폴더에 기록하세요.

```bash
out=../../reports/qwen4-gb10/gb10-02
mkdir "$out" && python check_qwen4.py > "$out/block.jsonl" && python measure.py > "$out/latency.json"
```

`measure.py`는 동일한 입력으로 Transformers 기본 실행, TorchInductor, 로컬 커널을 비교합니다. 세 경로의 출력 검증에 실패하면 측정을 중단합니다. 장비별 결과 파일과 특이사항을 PR에 첨부합니다. 인증 토큰, 가중치, 빌드 산출물은 커밋하지 않습니다.

## 4. 전체 모델에서 32토큰 생성 비교

앞 단계와 같은 가상환경과 커널 빌드를 사용합니다. 첫 장비에서는 128GB 통합 메모리의 GB10에서 실행했습니다. Hugging Face 캐시에 가중치 약 114GB가 필요하며, 실행 중 이 디렉터리의 `.local/`에 약 41GB짜리 임시 파일을 만듭니다. 다른 대형 모델은 동시에 실행하지 않는 편이 좋습니다.

```bash
hf download Qwen/Qwen4-35B-A3B \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --include '*.safetensors' --include 'model.safetensors.index.json' \
  --include 'config.json' --include 'generation_config.json' \
  --include 'tokenizer-compat/*' --max-workers 5

# 3단계에서 정한 장비별 경로를 사용합니다.
HF_HUB_OFFLINE=1 python benchmark_model.py --tokens 32 --pairs 12 > "$out/generation.json"
```

[측정 스크립트](benchmark_model.py)는 모델을 한 번 로드하고 두 경로에서 같은 BF16 가중치를 사용합니다. PLE의 대형 n-gram 임베딩 테이블만 CPU에서 파일로 매핑해 읽고, 나머지 파라미터는 GPU에 둡니다. 입력은 짧은 한국어 질문과 `op.py`를 포함한 코드 설명 요청입니다. 모델 리비전, [공식 호환 토크나이저](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat), 프롬프트와 커널 소스를 고정해야 입력이 같습니다.

- 결과를 비교하기 전에 `probe_launches`가 입력별로 기본 0회, Triton 60회인지 확인합니다. 2토큰을 생성하면서 선형 어텐션 블록 30개에서 프리필과 디코딩을 각각 한 번씩 검사합니다.
- `pairs`는 실행 순서와 실측값을 담습니다. `output`은 같은 입력의 `output_token_ids` 배열을 가리키는 0부터 시작하는 인덱스입니다. `identical_pairs`가 반복 횟수보다 작으면 토큰 차이를 함께 보고해 주세요.
- `paired_total_reduction_pct`는 쌍별 전체 시간 단축률의 중앙값입니다. 양수면 빨라졌고 음수면 느려졌습니다. 같은 조건에서 반복해도 클럭과 시스템 부하에 따라 달라질 수 있습니다.

### 생성한 토큰이 다를 때

두 경로가 서로 다른 문장을 생성하면 이후 입력도 달라집니다. 추가 비교에서는 각 프롬프트의 첫 번째 기본 실행에서 나온 토큰을 두 경로에 동일한 순서로 공급합니다. 입력 파일을 덮어쓰지 않도록 별도 파일에 기록합니다.

```bash
HF_HUB_OFFLINE=1 python benchmark_model.py --tokens 32 --pairs 12 \
  --replay "$out/generation.json" > "$out/replay.json"
```

매 단계에서 전체 모델이 다음 토큰 점수를 계산한 후 `ReplayTokens`가 지정한 토큰만 선택할 수 있게 합니다. 두 경로 모두 같은 처리 비용이 추가됩니다. 이 보조 실험에서 생성한 토큰은 강제로 일치하므로 자연 생성의 정확성 판단에 사용하지 않습니다. 예열 중에만 강제 선택 직전 각 경로의 1순위 토큰을 `warmup_unforced_top1`에 기록합니다. `source_sha256`은 사용한 `generation.json`의 해시입니다.

## 5. 출력 차이와 답변 품질 확인

[원인 분석과 품질 리포트](../../reports/qwen4-gb10/quality.md)에서 비교 방법을 확인할 수 있습니다. 같은 장비에서 4단계의 `generation.json`을 먼저 만듭니다. 다음 명령으로 [HAE-RAE의 KMMLU](https://huggingface.co/datasets/HAERAE-HUB/KMMLU) 테스트 파일 5개만 추가로 받습니다. 문항과 보기는 로컬 캐시에서 읽습니다.

```bash
hf download HAERAE-HUB/KMMLU --repo-type dataset \
  --revision d61b3f19e552c576bf5960dd24289763edc36a88 \
  data/Computer-Science-test.csv data/Information-Technology-test.csv \
  data/Education-test.csv data/korean-history-test.csv data/math-test.csv

HF_HUB_OFFLINE=1 python evaluate.py --reference "$out/generation.json" --out "$out/quality"
```

새 디렉터리에 결과를 기록합니다. 전체 모델을 한 번 로드하고 배치 1에서 두 경로를 교대로 선택합니다. [기본 측정](benchmark_model.py)과 같은 메모리 배치를 사용합니다. 진단 중에는 중간 텐서를 수집하므로 실행 시간을 속도 비교에 쓰지 않습니다.

| 파일 | 점검할 내용 |
| --- | --- |
| `answers.json` | 원래 질문 두 개의 답변 전문, 종료 토큰, 첫 32토큰 ID와 길이. 길이 제한에 걸리면 `eos`가 거짓입니다. |
| `kmmlu.jsonl` | 과목별 CSV의 0 기반 행 번호, 실제 첫 토큰과 정오, A~D 순서의 점수, 보기로 제한한 선택. 문항과 보기는 제외합니다. |
| `diagnosis.json` | 동일한 토큰 이력에서 연산별 교체, 전문가 선택, 후보 점수, 첫 수치 차이와 sigmoid 전수 비교. 토큰 위치는 1부터, 레이어와 채널은 0부터 셉니다. |
| `exam_changes.json` | 두 채점 방식 중 하나라도 정오가 달라진 문항에서 정규화, sigmoid, 라우팅을 분리해 재검사한 결과. |
| `checks.jsonl` | 정수 배열 생성 과제의 입력, 계산한 정답, 출력과 정오. 배열 순서와 정수 자료형까지 검사합니다. |
| `check_changes.json` | 정오가 달라진 배열 과제의 첫 분기 위치와 두 후보의 점수. |
| `summary.json` | 두 경로에서 맞힌 수, 정답에서 오답으로 바뀐 수(`lost`), 오답에서 정답으로 바뀐 수(`gained`)와 앞선 측정의 출력 일치 여부. |

기존 결과를 다시 채점하려면 아래 명령을 실행합니다. 모델은 로드하지 않습니다. 고정된 KMMLU 파일을 읽어 문항 ID와 정오를 확인하고 `summary.json`만 다시 씁니다.

```bash
HF_HUB_OFFLINE=1 python evaluate.py --reference "$out/generation.json" \
  --out "$out/quality" --summary-only
```

## 6. GB10에서 기준값 재계산 없이 추론하기

[실측 리포트](../../reports/qwen4-gb10/single.md) · [커널 소스](torch-ext/gb10_rmsnorm_gated/single.py) · [전체 모델 검증 코드](verify_single.py)

**Qwen4-35B-A3B의 BF16 추론에는 `RMSNormGatedGB10`을 명시적으로 선택하세요.** 1~2단계의 빌드를 사용합니다. 기존 입력과 측정 기록을 재현할 수 있도록 `op.py`와 기존 진입점은 유지했습니다.

```python
from pathlib import Path

import kernels
import torch

package = kernels.get_local_kernel(Path("build").resolve())
x = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
gate = torch.randn_like(x)
weight = torch.ones_like(x[0])
with torch.inference_mode():
    y = package.rms_norm_gated_gb10(x, gate, weight)
```

| 레이어 이름 | 함수 | 동작 |
| --- | --- | --- |
| `RMSNormGatedGB10` | `rms_norm_gated_gb10(...)` | 초기화 후 한 번의 커널 실행으로 결과를 냅니다. 조건을 벗어나면 PyTorch로 한 번 계산합니다. |
| `RMSNormGatedExact` | `rms_norm_gated_exact(...)` | 이전 순서 고정 커널과 PyTorch 기준값을 매번 계산하고 다른 비트 패턴을 기준값으로 교체합니다. |
| `RMSNormGatedOrdered` | `rms_norm_gated_exact(..., checked=False)` | 같은 합산 순서와 sigmoid를 적용한 단일 커널입니다. 매번 검사하는 비용을 생략하며 새로운 입력에서 동일성을 보장하지 않습니다. |
| `RMSNormGated` | `rms_norm_gated(...)` | 3~5단계의 기존 비교용 구현입니다. 이전 측정에서 답변 차이가 있었습니다. |

GB10 전용 경로는 이 저장소의 PyTorch 2.14.1+cu130 빌드와 Triton 3.8.0을 확인합니다. 현재 GPU의 16바이트 정렬된 연속 BF16 입력과 가중치, 폭 128, sigmoid, `eps=1e-6`, 자동 혼합 정밀도와 기울기 추적을 끈 추론이 대상입니다. 입력 원소 수는 1 이상 2²⁹ 미만입니다. FP16과 SiLU 등 지원 범위 밖의 유효한 호출은 PyTorch로 처리합니다.

처음 사용할 때 장치마다 256 KiB의 sigmoid 표를 만들고 합성 입력을 한 번 대조합니다. 초기 검사에서 비트 차이가 나면 해당 프로세스의 그 장치에서 전용 경로를 사용하지 않습니다. 지연 시간을 잴 때나 CUDA 그래프를 캡처할 때는 위 예제로 먼저 준비하세요. 최초 호출이 캡처 안에서 일어나면 해당 그래프에는 PyTorch 경로가 기록됩니다. 동등성 범위는 같은 텐서를 넣은 이 레이어의 반환값입니다.

기존 최적화가 적용되지 않은 Qwen 4 모델을 `model`로 준비했다면 다음과 같이 연결합니다. 매핑의 키는 Transformers에서 조회하는 이름이고 `layer_name`은 로컬 패키지에서 선택하는 구현입니다.

```python
repo = kernels.LocalLayerRepository(
    Path("build").resolve(), layer_name="RMSNormGatedGB10"
)
with kernels.use_kernel_mapping({"RMSNormGated": {"cuda": repo}}):
    for block in model.model.language_model.layers:
        if hasattr(block, "linear_attn"):
            kernels.kernelize(
                block.linear_attn.norm, mode=kernels.Mode.INFERENCE, use_fallback=False
            )
```

### 전용 커널 검증 재현

단일 연산 측정은 체크포인트 없이 실행할 수 있습니다. 전체 모델 비교에는 4~5단계의 Qwen 4와 KMMLU 캐시가 필요합니다. 저장소에 포함된 첫 장비의 원본 데이터를 읽으므로 이전 장비의 실험을 먼저 다시 실행할 필요는 없습니다.

```bash
# gb10-02 또는 gb10-03 아래 아직 사용하지 않은 경로를 고릅니다.
dest=../../reports/qwen4-gb10/gb10-02/single
HF_HUB_OFFLINE=1 python verify_single.py --out "$dest" && python measure_single.py > "$dest/operator.json"
```

- `verify_single.py`는 전체 모델을 한 번 로드합니다. 네 경로의 32토큰 생성 시간을 측정한 뒤 별도 실행에서 레이어 비트와 어휘 점수를 비교합니다. KMMLU 250문항과 정수 배열 32문항은 기본 경로와 새 커널로 다시 풉니다. 긴 답변은 새 커널로 종료 토큰까지 생성해 저장된 기본 답변과 대조합니다. 기준값 재계산, 동등성 검사 실패 또는 예상 호출 수의 차이는 오류로 처리합니다.
- `measure_single.py`는 체크포인트 없이 실행할 수 있습니다. 역제곱근과 두 곱셈의 입력 범위를 순회하고 합성 텐서로 전체 레이어를 검사합니다. 실행 시간은 이 검사가 끝난 뒤 측정합니다. 명령을 따로 실행한다면 출력 폴더를 미리 만들고, 전체 모델을 사용하는 동안에는 다른 GPU 작업을 피하세요.
- [이전 실험](../../reports/qwen4-gb10/exact.md)은 별도의 빈 경로를 지정해 `HF_HUB_OFFLINE=1 python verify_exact.py --out "$dest"`와 `python measure_exact.py > "$dest/operator.json"` 순서로 재현합니다.

## 구현 범위와 배포

- 기존 세 구현의 빠른 경로는 연속 CUDA 텐서, 동일한 BF16 또는 FP16 자료형, 마지막 차원 128, sigmoid, 추론 조건에서 사용합니다. 입력과 게이트의 모양은 같아야 하고 가중치는 길이 128의 벡터입니다.
- 나머지 지원 입력과 SiLU, 기울기 추적은 PyTorch로 처리합니다. Hub 레이어는 추론 전용입니다. 다른 활성화 함수는 예외를 냅니다.
- [build.toml](build.toml)의 `huggingface-KREW/gb10-rmsnorm-gated`는 배포 후보입니다. 위 명령은 로컬 패키지만 읽으며 Hub에 쓰지 않습니다. [CARD.md](CARD.md)의 원격 로딩 예제는 배포 후 사용할 수 있습니다.
- 첫 장비에서 Docker가 중첩 네임스페이스 생성을 지원하지 않아 Nix 내부 샌드박스가 자동으로 해제됐습니다. 공개 배포용 빌드는 샌드박스가 활성화된 Nix 환경에서 깨끗한 Git 커밋으로 다시 만들고 [Hub 커널 요건](https://huggingface.co/docs/kernels/kernel-requirements)을 확인하세요.

이 커널 예제에는 [Apache-2.0](LICENSE)이 적용됩니다. 모델 가중치는 포함하지 않습니다. [공식 Qwen 체크포인트](https://huggingface.co/Qwen/Qwen4-35B-A3B)와 [Hugging Face의 Triton 예제](https://github.com/huggingface/kernels/tree/v0.19.1/examples/kernels/relu-triton)를 참고했습니다.
