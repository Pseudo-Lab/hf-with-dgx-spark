# GB10에서 Qwen3.5 GDN을 캐시 수정 후 다시 측정한 결과

[PR #5 원자료](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/bbfe91bf3b2b8dfcdbe8455543154d164f87832d/reports/qwen35-gdn-gb10) · [캐시 수정 #51665](https://github.com/huggingface/transformers/pull/51665) · [성능 이슈 #51544](https://github.com/huggingface/transformers/issues/51544) · [재집계](results/summary.json) · [로짓 대조](results/logits.json)

**AutoTrust Decider Mini 9B에서 Atlas 대비 FLA의 전체 프리필 시간 단축률은 512·2,048·8,192토큰에서 +16.58%, +17.25%, +17.20%였다.** 512토큰의 캐시를 준비한 뒤 고정한 16개 토큰을 처리했을 때는 +2.80%였다. 두 경로의 로짓 전체가 같은 비교는 0/28건이었다.

한 대에서 환경을 별도로 구성했다. PR #5 작성자의 장비와 다른 물리 장비인지는 확인하지 않았다. 앞서 공개한 수치는 11월 30일 빌드 기준이며 프레임워크와 커널 등 여러 조건이 다르다. 시간 차이의 변화를 캐시 수정 한 건의 효과로 분리할 수 없다.

## 프리필과 후속 처리 시간

| 전체 모델 처리 | 기존 단축률 | Atlas ms | FLA ms | 이번 단축률 | FLA 먼저 | Atlas 먼저 |
|---|---:|---:|---:|---:|---:|---:|
| 프리필 512 | 12.0% | 183.203 | 152.823 | +16.58% | +18.35% | +14.79% |
| 프리필 2,048 | 14.5% | 678.365 | 561.362 | +17.25% | +18.73% | +15.76% |
| 프리필 8,192 | 16.5% | 2673.997 | 2213.963 | +17.20% | +17.31% | +17.11% |
| 512 뒤 16단계 | — | 1485.960 | 1444.317 | +2.80% | +1.05% | +4.50% |

[FLA 1](results/fla-1.json) · [Atlas 1](results/atlas-1.json) · [Atlas 2](results/atlas-2.json) · [FLA 2](results/fla-2.json)

프리필 60회 중 60회, 고정 디코딩 20회 중 20회에서 측정한 마지막 위치의 로짓이 같은 구현의 별도 추적 실행과 비트까지 일치했다. 이 결과는 각 구현의 반복성을 확인한다. 두 구현의 출력 차이는 별도로 검사했다. 두 순서만 실행해 온도 등 시간에 따른 변화까지 통제할 수는 없다.

## 마지막 위치의 어휘 248,320개 비교

각 칸은 첫 번째 쌍과 두 번째 쌍이다. 같은 접두어에서 자료형의 비트가 다른 원소 수, 최대 절대 차이, Atlas 분포에서 FLA 분포로의 KL 발산과 후보를 구했다. 프리필 512토큰과 캐시의 첫 입력은 겹친다. 28건은 독립된 28개 문장이 아니다.

| 조건 | 다른 원소 수 | 최대 차이 | KL | 첫 후보 | 공통 상위 20개 |
|---|---:|---:|---:|---|---:|
| 프리필 512 | 162,333 / 162,333 | 0.063 / 0.063 | 1.01e-4 / 1.01e-4 | 같음 / 같음 | 20 / 20 |
| 프리필 2048 | 131,735 / 131,735 | 0.063 / 0.063 | 5.01e-5 / 5.01e-5 | 같음 / 같음 | 19 / 19 |
| 프리필 8192 | 145,079 / 145,079 | 0.063 / 0.063 | 4.95e-5 / 4.95e-5 | 같음 / 같음 | 20 / 20 |
| 16단계 뒤 | 151,871 / 151,871 | 0.063 / 0.063 | 5.65e-5 / 5.65e-5 | 같음 / 같음 | 20 / 20 |
| 캐시 512 | 162,333 / 162,333 | 0.063 / 0.063 | 1.01e-4 / 1.01e-4 | 같음 / 같음 | 20 / 20 |
| 캐시 513 | 149,119 / 149,119 | 0.063 / 0.063 | 1.27e-4 / 1.27e-4 | 같음 / 같음 | 20 / 20 |
| 캐시 514 | 125,351 / 125,351 | 0.063 / 0.063 | 5.71e-5 / 5.71e-5 | 같음 / 같음 | 20 / 20 |
| 캐시 515 | 117,039 / 117,039 | 0.063 / 0.063 | 3.95e-5 / 3.95e-5 | 같음 / 같음 | 19 / 19 |
| 캐시 516 | 149,011 / 149,011 | 0.063 / 0.063 | 6.98e-5 / 6.98e-5 | 다름 / 다름 | 20 / 20 |
| 재계산 512 | 162,333 / 162,333 | 0.063 / 0.063 | 1.01e-4 / 1.01e-4 | 같음 / 같음 | 20 / 20 |
| 재계산 513 | 128,728 / 128,728 | 0.063 / 0.063 | 4.29e-5 / 4.29e-5 | 같음 / 같음 | 20 / 20 |
| 재계산 514 | 128,472 / 128,472 | 0.063 / 0.063 | 4.81e-5 / 4.81e-5 | 같음 / 같음 | 20 / 20 |
| 재계산 515 | 170,324 / 170,324 | 0.125 / 0.125 | 6.91e-5 / 6.91e-5 | 같음 / 같음 | 19 / 19 |
| 재계산 516 | 147,238 / 147,238 | 0.063 / 0.063 | 7.64e-5 / 7.64e-5 | 같음 / 같음 | 20 / 20 |

- 경로 사이에서 첫 후보는 총 26/28건이 같았다. 512토큰에서 시작한 8개 탐욕 생성 ID 전부가 같은 쌍은 2/2쌍이었다. 각 경로 안에서 두 프로세스 사이 로짓 해시가 일치한 수는 FLA 14/14건, Atlas 14/14건이었다.
- 같은 경로에서 캐시를 쓰는 경우와 접두어 전체를 다시 처리한 경우를 512~516토큰에서 대조했다. 32층의 캐시 길이가 실제 입력과 일치하고 24개 GDN 층에 이전 상태가 존재했다. 20건 중 첫 후보는 18건, 로짓 전체는 4건이 일치했다. 최대 절대 차이는 0.125였다. 입력 길이가 다른 연산은 반올림도 달라질 수 있다. 길이와 첫 후보가 맞아도 내부 상태의 모든 바이트가 일치하거나 다른 입력에서 오류가 없다는 보장은 없다.

### 캐시 길이 516에서 첫 후보가 바뀐 이유

두 순서 모두 **같은 516토큰 접두어의 캐시 경로**에서만 첫 후보가 달라졌다. 이 입력은 캐시 대조를 위해 임의로 생성한 ID 512개 뒤에 고정된 4개를 넣은 것이다. 판정 문항과는 구분한다.

| 경로 | 토큰 11 | 토큰 286 | 토큰 290 | 최고점인 ID 전부 | 선택 ID |
|---|---:|---:|---:|---|---:|
| Atlas 캐시 | 5.5625 | 5.625 | 5.625 | 286, 290 | 286 |
| Atlas 재계산 | 5.5625 | 5.625 | 5.625 | 286, 290 | 286 |
| FLA 캐시 | 5.59375 | 5.59375 | 5.59375 | 11, 286, 290 | 11 |
| FLA 재계산 | 5.5625 | 5.59375 | 5.59375 | 286, 290 | 286 |

FLA에서 캐시를 쓰니 11의 최종 BF16 로짓이 재계산보다 0.03125 높아져 그 구간에서 한 칸 차이로 공동 1위가 됐다. 286과 290은 두 호출 모두 5.59375였다. 실제 `argmax`가 공동 1위 중 인덱스가 가장 작은 11을 고른 것을 확인했다. 두 커널의 상위 20개 집합이 같아도 첫 토큰이 바뀔 수 있다. 이 관찰은 최종 로짓에서 선택이 바뀐 이유를 설명한다. 수치 차이가 처음 발생한 층까지는 특정하지 않았다.

[Atlas 1](results/atlas-1.json) · [FLA 1](results/fla-1.json) · [Atlas 2](results/atlas-2.json) · [FLA 2](results/fla-2.json)의 `cache` 마지막 항목에 저장된 최댓값 인덱스와 해시를 대조했다. 아래 코드는 뒤의 재측정 절차로 만든 `$work/logs`의 원본 텐서가 필요하다. 네 번의 실행에서 각 텐서의 해시, 동점 집합과 선택 ID를 확인한다.

```bash
python3 -B - "$work/logs" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file

root = Path(sys.argv[1])
for tag in ("fla-1", "atlas-1", "atlas-2", "fla-2"):
    raw = load_file(root / (tag + ".safetensors"), device="cpu")
    doc = json.loads((root / (tag + ".json")).read_bytes())
    sample = doc["cache"][-1]
    assert sample["length"] == 516
    for mode, source in (("cache", "cached"), ("full", "recomputed")):
        x = raw[mode + "-516"].contiguous()
        assert x.dtype == torch.bfloat16 and x.shape == (248320,)
        digest = hashlib.sha256(x.view(torch.uint8).numpy()).hexdigest()
        assert digest == sample[source]["sha256"]
        ids = torch.where(x == x.max())[0].tolist()
        assert ids[0] == int(x.argmax()) == sample[source]["top1"]
        print(tag, mode, ids, float(x.max()), float(x[11]))
PY
```

## 실제 판정 헤드

[입력과 정답](probes.py)은 아래 표의 순서다. 숫자는 공개된 보기 순서에서 0부터 세는 위치다. 선택 결과는 실행 순서대로 FLA 1, Atlas 1, Atlas 2, FLA 2다. 마지막 열은 각 쌍에서 보기별 확률 차이의 절댓값 중 가장 큰 값이다.

| 번호 | 언어 | 종류 | 정답 | 선택 결과 | 최대 확률 차이 |
|---|---|---|---:|---|---:|
| 1 | 영어 | noul | 1 | 1 / 1 / 1 / 1 | 0.003252 / 0.003252 |
| 2 | 영어 | noul | 0 | 0 / 0 / 0 / 0 | 0.000071 / 0.000071 |
| 3 | 한국어 | noul | 1 | 0 / 0 / 0 / 0 | 0.010555 / 0.010555 |
| 4 | 한국어 | noul | 0 | 0 / 0 / 0 / 0 | 0.000361 / 0.000361 |
| 5 | 영어 | choice | 2 | 2 / 2 / 2 / 2 | 0.000001 / 0.000001 |
| 6 | 영어 | choice | 0 | 0 / 0 / 0 / 0 | 0.001327 / 0.001327 |
| 7 | 한국어 | choice | 1 | 1 / 1 / 1 / 1 | 0.000005 / 0.000005 |
| 8 | 한국어 | choice | 2 | 2 / 2 / 2 / 2 | 0.001623 / 0.001623 |
| 9 | 영어 | score | 3 | 3 / 3 / 3 / 3 | 0.000136 / 0.000136 |
| 10 | 영어 | score | 0 | 0 / 0 / 0 / 0 | 0.001543 / 0.001543 |
| 11 | 한국어 | score | 5 | 5 / 5 / 5 / 5 | 0.000418 / 0.000418 |
| 12 | 한국어 | score | 2 | 2 / 2 / 2 / 2 | 0.001068 / 0.001068 |

12개 중 정답 수는 각각 11, 11, 11, 11개였다. 두 구현의 판정이 다른 경우는 첫 쌍 0건, 두 번째 쌍 0건이었고 전체 최대 확률 차이는 0.010555였다. 작은 진단 표본에서 같은 결론을 내리는 것과 분포 전체가 같은 것은 별개다.

## 실제 호출을 확인하는 절차

- [AutoTrust Decider Mini 9B](https://huggingface.co/autotrust/AutoTrust-Decider-Mini-9B/tree/7ac669b8fb476ba926491e3d1c39f9330d68dbed)에서 어댑터 400개 텐서의 이름·모양·자료형과 바이트를 확인한 뒤 병합했다. 실제 모델의 파라미터 427개, 원소 8,953,803,264개에 대해 이름, 형상, 자료형과 값 전체를 해시로 비교한다. 네 프로세스에서 모델이 같아야 한다.
- [릴리스 v5.27.1의 매핑](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/integrations/hub_kernels.py#L166-L175)과 [Qwen3.5 구현](https://github.com/huggingface/transformers/blob/7c10499824af65dad91c0f7e0122ab6282d5994c/src/transformers/models/qwen3_5/modeling_qwen3_5.py)을 설치 파일과 Git 해시로 대조한다. [확인한 main](https://github.com/huggingface/transformers/blob/3b5b7625599237a61aff9a1c1ab39aa9f415b913/src/transformers/integrations/hub_kernels.py#L166-L175)도 해당 장치에서 같은 Atlas 빌드를 지정했다.
- [Atlas GDN](https://huggingface.co/kernels/Atlas-Inference/gdn/tree/7f064fcd95d78738918f1f52894699e6566249c3/build)은 매핑을 유지했다. [FLA v3](https://huggingface.co/kernels/kernels-community/fla/tree/14c59d36abbf3a0762d10ea79f0d796bbfc436e2/build)에서는 현재 프로세스의 해당 장치 항목 하나만 제거했다. [계측과 분리한 추적](calls.py)에서 Atlas는 `_gdn_run`, FLA는 프리필 `chunk_gated_delta_rule`과 한 토큰 `fused_recurrent_gated_delta_rule`이 24개 GDN 층에서 호출되는지 확인한다. 16단계를 연달아 실행할 때는 384회다. 추적은 별도 실행의 Python 함수 호출을 확인하며 GPU 명령별 프로파일은 제공하지 않는다.
- 길이마다 CPU 생성기의 시드를 `1 + 길이`로 두고 10 이상 30,000 미만 토큰 ID를 뽑았다. 프리필은 캐시 없이 배치 1로 마지막 위치의 로짓만 요청했다. 고정 디코딩은 512개 토큰을 먼저 처리한 새 캐시에서 동일한 후속 16개를 한 토큰씩 공급했다. 캐시 준비와 후속 토큰 선택 시간은 제외했다. 이 구간은 자유 생성 처리량과 구분한다.
- 별도 프로세스를 FLA → Atlas → Atlas → FLA 순으로 실행했다. [측정 코드](measure.py)는 조건마다 두 번 준비한 뒤 모델의 실제 장치를 앞뒤로 동기화해 5회 시간을 나노초로 기록한다. 4회 실행 × 3개 길이 × 5회가 프리필 60개, 디코딩 20개다. 각 프로세스의 중앙값을 구하고 같은 구현의 중앙값 두 개를 평균했다. 단축률은 `100 × (1 − FLA 시간 / Atlas 시간)`이다. 순서별 두 값은 처음과 마지막 쌍에서 따로 구했다. 양수이면 FLA가 빨랐다.
- [판정 12개](probes.py)는 영어와 한국어 각각 6개다. 참·거짓, 선택형, 점수형에 `bare-v1` 입력 규칙, 모델에서 제공한 투영 헤드와 종류별 온도를 그대로 적용했다. 새로운 보정 데이터는 사용하지 않았다. 작게 구성한 민감도 확인용 표본이다.

## 같은 환경에서 재측정하기

프로젝트의 Qwen 4용 환경과 분리한다. Linux AArch64, CPython 3.12.14, CUDA 13.0과 단독으로 쓸 수 있는 GB10이 필요하다. [고정한 패키지 63개](requirements-gb10.txt)에는 PyTorch 2.12.1+cu130, Triton 3.7.1, Transformers 5.27.1, Kernels 0.19.1, PEFT 0.22.0이 포함된다. 다른 Torch 버전에서는 같은 경로가 선택되지 않을 수 있다.

```bash
# 저장소 루트에서 Bash로 실행한다. 새 디렉터리를 사용한다.
set -euo pipefail
cd docs/team-review/gdn
work=$(mktemp -d)
echo "$work"
uv venv --python 3.12 "$work/env"
uv pip install --only-binary :all: --python "$work/env/bin/python" -r requirements-gb10.txt
source "$work/env/bin/activate"
unset PYTHONPATH HF_HUB_OFFLINE HF_HUB_CACHE TRANSFORMERS_CACHE
export HF_HOME="$work/cache" TRITON_CACHE_DIR="$work/triton" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"

# 새 Hub 캐시에만 스냅샷과 버전 별칭을 만든다.
python3 -Bu hub_builds.py "$HF_HOME/hub" --fetch
python3 -Bu checkpoint.py "$work/model"
export HF_HUB_OFFLINE=1
python3 -BES checkpoint.py "$work/model" --local
python3 -B check_inputs.py "$work/model"

mkdir "$work/logs"
export PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.42
for label in fla-1 atlas-1 atlas-2 fla-2
do
  python3 -Bu measure.py --model "$work/model" --arm "${label%-*}" \
    --output "$work/logs/$label"
done
python3 -B analyze.py "$work/logs" --raw "$work/logs"
python3 -BES analyze.py "$work/logs"
```

- 모델은 [고정한 파일 15개](checkpoint.json)로 18,088,582,883바이트다. [Hub 빌드 7종의 파일 441개](builds.json)도 별도로 검증한다. 가상환경, 모델, GPU 빌드 캐시와 임시 파일을 위한 공간을 추가로 확보한다. 저장소에는 해시, 원시 시간, 판정값과 통계만 올렸다. 텐서 전체는 재측정한 디렉터리에만 보관한다.
- `uv 0.13.15`에서 `uv pip check`는 `nvidia-cusparselt-cu13==0.8.1` 한 건을 다른 플랫폼용이라고 표시했다. [PyPI AArch64 파일](https://pypi.org/project/nvidia-cusparselt-cu13/0.8.1/#files)의 이름은 `manylinux2014_aarch64`인데 내부 `WHEEL`의 태그는 `py3-none-manylinux2014_sbsa`다. 설치한 `libcusparseLt.so.0`은 ELF64 AArch64였고 아래 명령으로 바이트를 대조했다. 메타데이터를 고치거나 다른 라이브러리로 교체하지 않았다.

```bash
libdir=$(python3 -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
grep '^Tag:' "$libdir"/nvidia_cusparselt_cu13-0.8.1.dist-info/WHEEL
lib="$libdir/nvidia/cusparselt/lib/libcusparseLt.so.0"
file "$lib"
printf '%s  %s\n' fbb03bbf8d2238670f24256c5452281c2a660162899b838bb4d0cc06dad027df "$lib" | sha256sum -c -
```

GPU가 없다면 저장소 루트에서 아래 두 명령으로 경로별 호출 횟수와 리비전, 시간 집계, 캐시 길이, 저장된 출력 해시, 판정 변화를 검산할 수 있다. 절대 오차와 KL 발산을 원소부터 다시 계산하려면 위의 `--raw` 실행이 필요하다.

```bash
python3 -BES docs/team-review/gdn/analyze.py docs/team-review/gdn/results
python3 -BES docs/team-review/gdn/test_analyze.py
```
