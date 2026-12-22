# Hugging Face 벤치마크에서 BF16 한 비트 차이 검출하기

[제안 패치](benchmark-bitwise.diff) · [KREW의 네 패키지](../kernels/gb10-qwen4-lowbit/CUDA-RUST.md) · [장치 실행 기록](../reports/qwen4-gb10/gb10-01/hf-benchmark.json) · [기록 검사기](check_hf_benchmark.py) · [별도 빌더 검토안](hf-kernel-builder-archs.md)

[GB10에서 같은 PTX가 서로 다른 FP32 잔차를 낸 사례](f32x2.md)도 이 수정안으로 검사할 수 있다.

[기준 함수가 실제 출력을 덮어쓸 때](hf-benchmark-output.md)는 비교 전에 커널 결과를 보존해야 한다.

[그래프의 마지막 출력 검사](hf-benchmark-replay.md)는 일반 호출과 재생한 결과가 달라지는 경우에도 같은 기준을 적용한다.

[GB10의 BF16 행렬곱 반례](mma-order/README.md)는 K=8 두 번을 K=16 한 번으로 바꾸면 초기 누적값 2⁻²⁴가 사라지거나 보존되는 차이를 보여 준다. 허용 오차 0.01은 두 출력을 모두 허용한다. 같은 가중치를 쓴 기준 경로와 비트를 맞추려면 이 차이도 검출해야 한다.

## 실제 희소 어텐션이 검증을 통과한 오류

[두 원소 CPU 예제와 GB10 비교](verify-zero/README.md)에는 허용 오차를 0으로 만들어도 잡을 수 없는 사례가 있다. `0.0 == -0.0`은 참이므로 두 BF16 값의 비트 패턴까지 비교해야 한다. CPU 예제에서 필요한 위치에만 양의 0을 더하는 경우, 덧셈을 생략하는 경우, 모두 더하는 경우를 나눴다. 세 경우 모두 기준과의 절댓값 차이는 0이다.

실제 CUDA Rust [어텐션의 마지막 타일](../reports/qwen4-gb10/qsa-zero.md)에서 문제가 나타난 입력도 검사했다. 2,176토큰에서 8,912,896개 중 90개가 달랐다. 수정 뒤에는 전부 일치했다. 마지막 128행에 있어야 하는 음의 0은 132,546개였다. 비교 기준은 이 입력의 전체 PyTorch SDPA다.

| `kernels benchmark` | CPU 생략 · 모두 더함 | CPU 필요한 위치만 | 기존 GB10 | 수정 GB10 |
| --- | --- | --- | --- | --- |
| 0.19.1 | 둘 다 잘못 통과 | 통과 | 잘못 통과 | 통과 |
| [개발판](https://github.com/huggingface/kernels/commit/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01) | 둘 다 잘못 통과 | 통과 | 잘못 통과 | 통과 |
| 개발판과 비트 비교 패치 | 둘 다 거부 | 통과 | 거부 | 통과 |
| 개발판과 로컬 패치 13개 | 둘 다 거부 | 통과 | 거부 | 통과 |

[20건의 판정 기록](../reports/qwen4-gb10/gb10-01/hf-qsa-zero.json)과 [검사기](verify-zero/check.py)는 검증 단계까지 가기 전의 예외, 다른 커널, 바뀐 텐서와 실행 방식의 차이를 확인한다. GPU 진단은 이미 얻은 SDPA 출력을 검증에만 쓰므로 여기서 나온 시간으로 성능을 비교하지 않는다. 두 패치 조합은 이 프로젝트에서만 시험했다.

## 어떤 차이를 찾는가

[0.19.1의 검증부](https://github.com/huggingface/kernels/blob/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f/kernels/src/kernels/_internals/cli/benchmark.py#L531)와 [개발판 검증부](https://github.com/huggingface/kernels/blob/0ff339e9ce37e9a02003ae7c2543e74c691fb80e/kernels/src/kernels/_internals/cli/benchmark.py#L518)는 `torch.allclose`에 절대 허용오차 `0.01`을 준다. BF16의 1과 그 다음 표현 가능한 수 1.0078125는 이 검사를 통과한다. 무손실 커널에서 찾고 싶은 차이 중 하나다.

```python
import torch

a = torch.tensor(1.0, dtype=torch.bfloat16)
b = torch.tensor(1.0078125, dtype=torch.bfloat16)
assert torch.allclose(a, b, atol=0.01)
assert a.view(torch.int16).item() == 0x3F80
assert b.view(torch.int16).item() == 0x3F81
```

제안한 변경은 `Benchmark` 하위 클래스에서 `bitwise_verification = True`를 지정할 때만 사용한다. 모양·자료형·장치가 같아야 한다. 각 원소에 길이 1인 차원을 추가하고 부호와 켤레 뷰를 해석해 바이트로 본 뒤 비교한다. 물리적 배치가 달라도 논리적 위치가 같으면 비교할 수 있다. 부호가 다른 0은 다르고 같은 비트의 NaN은 같다. 양자화 텐서, 희소 텐서, 중첩 텐서는 지원하지 않는다. `verify_*`가 없는 경우와 기존 클래스의 기본 비교 방식은 유지한다.

## Qwen 4에서 확인한 범위

코드는 [검사 당시 커밋](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/4b197f6a199a26d4bb29253d64149bacf0e4c057/kernels)에 있다. 네 패키지 모두 기본 CLI에서도 준비 단계에 비트를 직접 대조한다. 참조 계산의 시간을 재는 `verify_*` 안에서는 비교와 동기화를 추가로 실행하지 않는다. 이 경로는 측정용이다. 모델이 답을 생성할 때 기준값을 다시 계산하지 않는다.

| CLI | 패치 | CPU 벤치마크 테스트 | GB10 검증 통과 | 워크로드별 반복 |
| --- | --- | ---: | ---: | ---: |
| [0.19.1](https://github.com/huggingface/kernels/tree/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f) | 없음 | 별도 실행 없음 | 13/13 | 25 |
| 같은 리비전 | 적용 | 6/6 | 13/13 | 5 |
| [0.20.0-dev0](https://github.com/huggingface/kernels/tree/0ff339e9ce37e9a02003ae7c2543e74c691fb80e) | 적용 | 32/32, 4건 제외 | 13/13 | 5 |

신규 테스트만 적용했을 때 두 버전 모두 한 단계 차이에 대한 실패가 발생하지 않아 회귀 검사가 실패했다. 패치를 전부 적용하자 두 버전 모두 새 검사를 통과했다. 개발판의 CPU 실행은 CUDA 전용 3건과 선택 의존성 `datasets` 검사 1건을 건너뛰었다. GB10과 `datasets 5.2.0`, `pyarrow 26.0.1`을 갖춘 별도 환경에서는 **0.19.1의 6개와 개발판의 36개가 모두 통과**했다. 두 소스에서 바꾼 Python 파일 세 개씩은 해당 프로젝트가 지정한 Ruff 0.15.10의 포맷과 린트 검사를 통과했다.

처음에는 패키지 준비 단계가 그래디언트를 켠 채로 GB10 경로를 요청해 어텐션과 지수 압축 투영이 거부됐다. 해당 준비 함수를 추론 모드로 실행하도록 고친 뒤 네 패키지를 다시 빌드해 세 환경의 39개 실행을 모두 새로 측정했다. 추론용 경로의 실행 조건은 유지했다.

- GB10, PyTorch `2.14.1+cu130`에서 RMSNormGated 2개, 어텐션과 그룹 선택 3개, 라우팅 전문가 4개, 초안 4개를 실행했다. W1·W3·W4·W8은 각각 같은 방식으로 양자화한 독립 구현과 대조한다. 양자화하기 전 BF16과의 일치는 무손실 경로에서 검사한다.
- 기록 파일에 CLI와 커널 소스, 패치와 벤치마크의 SHA-256, 각 워크로드의 검증 여부·반복 수·타이밍 방식·호스트 평균 시간을 남겼다. 모두 eager 방식이지만 CLI 리비전에 따라 참조 계산 시간과 분산을 수집하는 방식이 다르다. 짧은 실행을 패키지 호환성과 정확성 확인에 사용했다. 추론 속도는 [실제 40층 모델 교차 측정](../reports/qwen4-gb10/rust.md)을 따른다.

### 새 투영과 W4 출력층을 포함한 재검사

[커널을 빌드한 커밋](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/ce78fa87153ca2577fe4eee8e6b8589afabf6a58/kernels) · [추가 워크로드](../kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py) · [CLI별 기록](../reports/qwen4-gb10/gb10-01/hf-projections.json)

원래의 13개에 다음 6개를 추가했다. Qwen 4의 모델 파일을 받지 않고도 동일한 차원과 저장 형식으로 실행할 수 있다. 0.19.1 기본 환경과 두 패치 환경에서 각각 19개, 총 **57건 모두 통과**했다. 앞의 39건과 중복되는 시험은 서로 독립인 사례로 세지 않는다.

| 시험 | 합성 입력과 참조 계산 | 검증 대상 |
| --- | --- | --- |
| `LinearAttention.qkv3`, `qkv16` | 3개 또는 16개 위치의 입력을 1개씩 8,192행 행렬에 투영한다. 0과 지수 예외를 섞었다. | 선형 어텐션의 모든 QKV 출력 비트 |
| `SharedProjection.gate3` | 3개 위치에서 게이트와 업을 별도로 투영하고 SiLU와 곱을 적용한다. 라우터에 같은 입력을 준다. | 곱과 256개 라우터 점수 |
| `SharedProjection.kv8`, `index8` | 8개 위치에서 K와 V, 인덱스 128행 또는 640행을 각각 계산한다. | 두 결과를 연결한 BF16 텐서 |
| `FirstMaximum.screen4` | 어휘 248,320개 전체를 한 위치씩 투영한다. 일부러 만든 두 동점과 한 난수 입력에서 종료 토큰 두 개의 허용 여부를 바꾼다. | 남긴 점수의 원본 비트와 수, 여섯 개의 첫 최댓값 ID |

출력층은 후보를 거를 때만 W4A8을 사용한다. 동점에서 가장 작은 어휘 번호를 선택해야 한다. 첫 입력은 허용 조건과 관계없이 128, 두 번째 입력은 종료 토큰을 허용하면 248044, 금지하면 10을 반환해야 한다. CLI에는 두 경우의 ID를 전달하고 준비 단계에서 남긴 점수 비트도 따로 확인한다. 탈락한 후보의 점수는 반환하지 않는다. 원본 패키지 검증을 위해 연결이나 인덱스 선택까지 포함한 시간은 전체 모델의 속도 측정과 분리한다.

[네 패키지를 함께 쓰는 예제](../kernels/gb10-qwen4-lowbit/CARD.md#sharing-projections-across-verification-positions)도 GB10에서 별도 실행했다. 합성 입력 ID `[1, 2, 3]`으로 실제 Qwen4-35B-A3B를 호출했다. 예제의 ID 전용 경로에서 생성한 32개 토큰이 별도 Transformers 실행과 같았다. 전체 로짓을 요청해 다시 실행했을 때에도 ID와 7,946,240개 FP32 로짓의 비트가 일치했다. 이 입력은 API 검증에만 사용했다.

[검사 명령](../kernels/gb10-qwen4-lowbit/README.md#네-패키지의-cuda-rust-조합으로-확인하기)은 이 입력의 ID와 전체 로짓을 SHA-256으로 확인한다. 같은 GB10에서 `--rust-mtp7`과 개별 옵션 조합으로 두 질문을 실행했을 때 요청별로 시간을 제외한 24개 필드가 모두 같았다. 한국어·영어 각각 64개 토큰의 ID와 텍스트는 초안 없이 실행한 `lossless-plus`와도 일치했다. 이 두 질문에서는 별도의 원본 로짓 비교를 수행하지 않았다.

[새 개발판의 로컬 기록 38건](hf-benchmark-reader.md)은 기본 CLI와 비트 검사 수정안을 같은 커널에 각각 적용한 추가 실험이다. Hub 형식의 파일을 다시 읽는 데 필요한 변경도 별도 패치로 분리했다.

### QKV와 Z의 동시 계산, 질의와 출력 투영

[25개 워크로드의 측정 기록](../reports/qwen4-gb10/gb10-01/hf-attention.json) · [전체 모델 대조 실험](../reports/qwen4-gb10/rust.md)

[303da51](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/303da51c1885a7b925cd4c3b08a75cafd8e96e0a)에서 네 패키지에 대한 세 환경의 검증 **75/75건**이 통과했다. 추가한 `AttentionProjection` 여섯 사례는 다음과 같다. 같은 커널과 검증 기준을 [Hub 형식](hf-benchmark-reader.md)으로도 따로 검사했다.

| 함수 | 위치 수 | 확인한 출력 |
| --- | --- | --- |
| `joint3`, `joint7`, `joint16` | 3, 7, 16 | 한 번에 투영한 QKV와 Z를 각각 투영한 두 텐서와 비교 |
| `query3` | 3 | 희소 어텐션의 질의 투영 |
| `output1`, `output8` | 1, 8 | 입력 차원 4,096인 출력 투영 |

시드 745에서 합성한 가중치에 0과 큰 지수 차이를 넣고, 한 위치씩 호출한 `F.linear`와 BF16 비트를 대조했다. 기본 CLI에서도 준비 단계의 원시 비트 검사를 거친다. 기본 CLI 자체의 허용 오차는 그대로다. CLI가 한 텐서를 받으므로 결합 시험에서는 양쪽 모두 결과를 `torch.cat`으로 연결한다. 여기에 쓴 시간도 평균에 들어간다. 모델은 두 텐서를 그대로 쓰므로 전체 모델 추론 속도는 위 대조 실험에서 확인한다.

### 벡터 읽기와 64개 슬롯의 전문가 배정

[빌드 소스](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/a3f534148e7b4a35f3cd734cae123a001da64863/kernels) · [37개 작업의 세 환경 측정](../reports/qwen4-gb10/gb10-01/hf-vectors.json) · [Hub 지원 CLI 두 환경](../reports/qwen4-gb10/gb10-01/hf-vectors-hub.json) · [코드](../kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py)

기존 25개에 다음 12개를 더했다. 같은 장치에서 0.19.1 원본과 두 버전의 비트 검사 패치로 **111/111건**이 통과했다. [JSONL 지원 리비전](hf-benchmark-reader.md)에서 별도로 실행한 원본과 패치도 74/74건이 통과했다. 모두 합성 입력으로 실행했다. 전체 모델의 속도 및 출력은 [별도 실험](../reports/qwen4-gb10/vectors-plan.md)에서 비교한다.

| 추가한 작업 | 수 | 기준과 대조한 내용 |
| --- | ---: | --- |
| `AttentionProjection`의 벡터 읽기 | 6 | QKV와 Z 2·7·16위치, 희소 쿼리 3위치, 선형 출력 1위치, 희소 출력 8위치의 BF16 비트 |
| `PairedExperts`의 게이트·업과 다운 | 4 | 전체 256개 전문가 중 일곱 위치가 각각 여덟 개를 사용한다. 두 가지 지수 공유 배치에서 각각 56개 출력을 원본 BF16 `bmm`과 대조한다. |
| `LiveRows`의 처리 중인 행 배정 | 2 | 64개 중 22개만 남은 경우와 마지막 한 개만 남은 경우다. 호스트에서 독립적으로 작성한 표와 512 × 9개의 정수 전체를 대조한다. |

두 마스크 모두 첫 행을 제외하고 64번째 행은 남긴다. 한 전문가를 아홉 번 이상 선택했을 때는 새 작업으로 나뉘는지도 확인한다. 배정은 정수 배열 전체를, 실수 투영은 BF16 형상과 비트를 준비 단계에서도 확인한다. 준비 시간과 `verify_*` 실행 시간은 커널 벤치마크 수치에 합치지 않는다.

위 커밋에서 네 패키지를 빌드해 아래의 절차를 실행한다. 추출 시 `--projections` 대신 `--vectors`를 사용하고 Hub 지원 실행에는 `--hub-format`도 함께 사용한다. 기록 검사는 다음 명령으로 가능하다.

```bash
python3 -BES docs/check_hf_benchmark.py --git --vectors
python3 -BES docs/check_hf_benchmark.py --git --vectors --hub-format
```

### 넓은 투영과 순환 부호화의 경계

[측정 소스](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/42df56a96c07d2b470c61d124ec16a71e65d8735/kernels) · [CLI 세 환경의 147건](../reports/qwen4-gb10/gb10-01/hf-panels.json) · [JSONL을 지원하는 개발판의 98건](../reports/qwen4-gb10/gb10-01/hf-panels-hub.json) · [CUDA 그래프 재생 검사](../kernels/gb10-qwen4-lowbit/tests/test_hf_replay.py)

네 패키지의 기존 37개 작업에 다음 12개를 더했다. 하나의 GB10에서 0.19.1 원본과 비트 검사 패치를 적용한 0.19.1 및 개발판의 **147/147건**, 다른 개발판의 원본 및 패치 적용본 **98/98건**이 통과했다. CLI의 `verified`가 비트 일치를 뜻하는 것은 패치와 해당 옵션을 함께 썼을 때다. 추가한 각 작업은 준비 단계에서도 직접 형상과 비트 또는 정수 결과를 비교한다.

| 작업 | 수 | 검사 대상 |
| --- | ---: | --- |
| `AttentionProjection` | 4 | 17개와 32개 위치에서 QKV와 Z의 결합 및 희소 어텐션 질의 투영 |
| `LiveRows` | 2 | 64개 슬롯의 부분 마스크와 128개 슬롯 전체에서 전문가 ID와 모든 원래 위치, 빈 칸을 포함한 33개 필드 |
| `FirstMaximum` | 2 | 16개와 32개 위치에서 남은 BF16 점수와 후보 수, 동점일 때의 첫 ID, 종료 토큰 허용·금지 |
| `TiledExperts` | 2 | 한 전문가를 33개 위치가 선택했을 때 32+1로 분리되는 게이트·업과 다운 투영. 각 264개 출력 행을 독립 BF16 행렬곱과 대조 |
| `CyclicPaths` | 2 | W2와 W3에서 4,096개 경로의 131,072개 기호를 각각 비교. 부호가 다른 배율과 모든 비용이 같은 경로를 섞어 동점 순서도 확인 |

가중치와 입력은 합성했다. 여기서의 측정은 패키지의 실행과 기록 검증을 위한 것이다. 같은 모델로 측정한 [어텐션 입력](../reports/qwen4-gb10/attention-panels.md), [전문가 공유](../reports/qwen4-gb10/tiled-experts.md), [출력 후보](../reports/qwen4-gb10/panels.md)와 [오프라인 순환 인코더](../reports/qwen4-gb10/ring-pairs.md)의 속도는 별도로 보고했다. 순환 인코더는 체크포인트 변환 때만 사용한다.

위 소스로 빌드하고 아래 추출 명령에서 `--panels`를 사용한다. JSONL 지원 환경에서는 `--hub-format`도 함께 지정한다.

```bash
python3 -BES docs/check_hf_benchmark.py --git --panels
python3 -BES docs/check_hf_benchmark.py --git --panels --hub-format
```

## 재현

패치는 별도 소스 사본에서만 시험했다. 개발판 테스트 전체를 실행하려면 최신 PyArrow를 지원하는 `datasets` 5 이상과 CUDA 환경이 필요하다. 각 리비전의 [개발 환경](https://github.com/huggingface/kernels/blob/0ff339e9ce37e9a02003ae7c2543e74c691fb80e/CONTRIBUTING.md)에 해당 소스에서 빌드한 확장과 PyTorch가 필요하다. `KREW_REPO`는 이 저장소의 절대 경로다. 다음은 `huggingface/kernels`의 별도 작업 디렉터리에서 실행한다.

```bash
patch="$KREW_REPO/docs/benchmark-bitwise.diff"
git apply --check "$patch"
git apply --include=kernels/tests/test_cli_benchmark.py "$patch"
(cd kernels && CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_cli_benchmark.py -k bitwise)
# 위의 신규 검사에서 실패를 확인한 뒤 나머지 변경을 적용한다.
git apply --exclude=kernels/tests/test_cli_benchmark.py "$patch"
(cd kernels && CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_cli_benchmark.py)
(cd kernels && python -m pytest -q tests/test_cli_benchmark.py)
```

25개는 [303da51](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/303da51c1885a7b925cd4c3b08a75cafd8e96e0a), 19개는 [확장 실험 커밋](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/ce78fa87153ca2577fe4eee8e6b8589afabf6a58), 13개는 [초기 실험 커밋](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/4b197f6a199a26d4bb29253d64149bacf0e4c057)을 쓴다. 검사기는 이 PR의 최신 버전을 쓴다. `BUILD_ROOT`는 측정할 커밋의 소스 사본 경로다. 각 시점의 네 커널은 같은 커밋의 [빌드 절차](../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)를 따른다. 아래 명령을 `stable`, `hf-src`, `hf-next` 순으로 해당 CLI 환경에서 실행한다. `RUN`은 새 디렉터리의 절대 경로다. CLI가 로컬 패키지를 불러오도록 별도 작업 폴더에 빌드 결과를 복사한다.

```bash
iterations=5
if [ "$CASE" = stable ]; then iterations=25; fi
for pkg in gb10-rmsnorm-gated gb10-qwen4-attention gb10-binary-draft gb10-qwen4-lowbit
do
    target="$RUN/$CASE/$pkg"
    mkdir -p "$target"
    cp -r "$BUILD_ROOT/kernels/$pkg/build" "$target/package"
    (cd "$target" && HF_HUB_OFFLINE=1 kernels benchmark ./package \
        --iterations "$iterations" --warmup 5 --json >timing.json) || exit 1
done
```

```bash
# 공개 기록을 오프라인으로 검사한다. --git은 측정 시점의 소스가 있을 때만 사용한다.
python3 -BES "$KREW_REPO/docs/check_hf_benchmark.py" --git
python3 -BES "$KREW_REPO/docs/check_hf_benchmark.py" --projections --git
python3 -BES "$KREW_REPO/docs/check_hf_benchmark.py" --attention --git
python3 -BES "$KREW_REPO/docs/test_hf_benchmark.py"
# 확장 실험에서 만든 새 결과를 별도 파일에 보관한다. 25개는 --projections를 --attention으로 바꾸고, 13개는 옵션을 뺀다.
python3 -BES "$KREW_REPO/docs/check_hf_benchmark.py" --projections --runs "$RUN" \
    --write --output "$RUN/checked.json" --git
```

## 상위 프로젝트에 제안할 내용

[기여 안내](https://github.com/huggingface/kernels/blob/0ff339e9ce37e9a02003ae7c2543e74c691fb80e/CONTRIBUTING.md#open-an-issue-first)에 따라 변경 범위를 이슈에서 먼저 논의할 수 있도록 작성한 초안이다. 아래 영어 문장은 이 실험의 요구사항을 재현할 수 있게 정리한 제안이다. 외부 이슈나 PR은 제출하지 않았다.

> **Should Benchmark support opt-in bitwise verification?**
>
> On GB10 we test kernels that must reproduce BF16 outputs exactly. The current CLI accepts 1.0 versus 1.0078125. Moving a stricter comparison into a timed reference also changes the measurement. Would a class attribute be a suitable way to request an exact comparison before timing? Would you prefer a comparison hook?
>
> This investigation and local prototype used an AI coding assistant. A focused reproduction prompt is “Add an opt-in bitwise check to kernels benchmark. Keep the current allclose behavior by default. Compare logical elements outside the timer, cover one BF16 ULP, signed zero, NaN payloads and noncontiguous views, and demonstrate that default workloads still pass.”

## 모든 BF16 패턴과 한 비트 오류 검사

[입력 생성과 오류 주입](check_hf_bitwise.py)으로 BF16의 65,536개 표현을 한 배열에 넣었다. 별도 저장소의 복사본은 통과하고, 전치된 배열에서 원소 하나의 비트 하나만 뒤집은 496건은 모두 거부했다. [세 버전에서 함께 사용한 수정안과 재현 명령](hf-patches.md)에 CPU와 GB10의 검사 범위를 정리했다.

### 원소가 한 개여도 간격이 1이 아닌 경우

[BF16 무손실 압축기](../reports/qwen4-gb10/lossless-import.md)의 예외 태그 2·3·4블록 검사 중에 발견했다. `tags[1::3]`의 원소가 하나만 남아 있으면 PyTorch는 간격 3인 텐서도 연속이라고 본다. 이때 `contiguous().reshape(-1).view(torch.uint8)`를 호출하면 마지막 축의 간격이 1이어야 한다는 예외가 발생한다. 배열의 값은 정확해도 검사 도중에 멈춘다.

비교 수정안에서는 `unsqueeze(-1)`로 너비 1인 축을 추가한 다음 바이트로 읽는다. [추가 검사](check_hf_bitwise.py)는 위 세 경우에서 별도 메모리의 정답과 양방향으로 비교한다. CPU와 GB10 양쪽에서 32비트 부호 있는 각 태그의 비트를 하나씩 바꾼 96건을 모두 검출했다. 기존 BF16 전수 검사와 구분한다.

## 4비트 출력층에서 반올림 시점까지 확인하기

[GB10 원자료](../reports/qwen4-gb10/gb10-01/hf-affine.json) · [오프라인 검사](check_hf_affine.py) · [워크로드](../kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py) · [재생 테스트](../kernels/gb10-qwen4-lowbit/tests/test_hf_replay.py) · [전체 모델과 탈락 행 검사](../reports/qwen4-gb10/affine-head.md)

**근사 점수가 정확해도 반올림을 늦추면 다른 토큰을 고를 수 있다.** `AffineMaximum`은 정규화된 가상 W4 출력층 248,320행에 이 상황을 만들었다. 첫 위치에서 ID 128의 FP32 점수는 128, ID 129의 점수는 128.25다. FP32에서 고르면 129가 앞선다. 두 수를 먼저 BF16으로 반올림하면 128로 같아져 더 작은 ID 128을 골라야 한다. 두 번째 위치에서는 EOS 두 개가 동점이다. EOS를 허용하면 248044, 둘 다 가리면 10이 답이다.

이 검사는 같은 버퍼에 돌려주는 정수 ID 두 줄을 대조한다. 검증용 가중치는 4비트 코드를 레인별로 재배치하기 전에 별도로 복원했다. 실행 준비 시 이 텐서의 선형 투영을 전체 CUDA Rust 투영과 비교하고 남은 모든 점수의 BF16 비트와 후보 수까지 검사했다. 그래프 재생 테스트는 출력 메모리를 덮어쓴 후 새 입력과 0 입력으로 다시 실행한다. 탈락 행을 −∞로 채운 내부 배열은 반환 계약에 포함되지 않는다.

| 방식과 위치 수 | 0.19.1 실행 평균 μs | 개발판 기준 / 커널 μs | 비트 검사 수정판 기준 / 커널 μs |
|---|---:|---:|---:|
| 별도 색인 2 | 1456.2 | 1534.7 / 1357.2 | 1528.9 / 1352.2 |
| 별도 색인 4 | 1523.8 | 1645.4 / 1405.8 | 1592.9 / 1410.0 |
| 별도 색인 8 | 1660.3 | 1982.7 / 1563.2 | 1989.2 / 1556.7 |
| 직접 읽기 2 | 1876.0 | 1522.0 / 1793.9 | 1504.6 / 1782.1 |
| 직접 읽기 4 | 1932.1 | 1575.3 / 1859.8 | 1582.0 / 1857.5 |
| 직접 읽기 8 | 2136.5 | 1983.6 / 2030.0 | 1873.9 / 2025.5 |

기준은 같은 W4의 전체 어휘 투영과 두 종료 정책의 토큰 선택이다. 세 실행 모두 예열 5회, 측정 25회로 133개 워크로드를 통과했다. 0.19.1은 즉시 실행 벽시계 평균, [개발판](https://github.com/huggingface/kernels/tree/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01)과 같은 소스에 [비트 비교 패치](benchmark-bitwise.diff)를 적용한 로컬 판은 CUDA 그래프 장치 시간의 중앙값이다. 0.19.1에서는 별도 기준 시간이 없어 속도비를 계산하지 않는다. 여섯 개의 새 사례에서는 개발판과 수정판 모두 별도 색인이 전체 투영보다 빠르고, 직접 읽기는 느렸다. 합성 입력의 커널 시간만으로 실제 생성 시간을 대체할 수 없다.

이 결과의 용도는 커널 패키지에서 잘못된 선택을 검출할 수 있는지 확인하는 것이다. 세 버전에서 통과했다는 사실만으로 각 버전의 기본 비교가 단일 비트 차이를 검출한다는 결론을 내릴 수는 없다. [마스킹된 오류를 따로 주입하는 실험](hf-benchmark-output.md)과 함께 본다.

```bash
python3 -BES docs/check_hf_affine.py
python3 -BES docs/test_hf_affine.py
```

## 0에 가장 가까운 BF16 결과가 실제로 달랐을 때

[전체 모델과 반올림 분석](../reports/qwen4-gb10/gate-round.md) · [재현 절차](underflow/README.md) · [원자료](../reports/qwen4-gb10/gb10-01/hf-underflow.json) · [독립 검산](check_hf_underflow.py)

실제 GB10 게이트 투영의 이전 커널과 반올림을 고친 커널에 같은 극소수 입력을 넣었다. 출력에 사후 오류를 주입하지 않았다. 1행과 16행을 각각 투영한 뒤 이어 붙여 실행당 47,872개 BF16을 검사했다. 기존 단일 행에서만 폭 1,152의 384개, 폭 1,664의 555개가 달랐다. 16행 대조군과 수정본은 모두 일치했다. 비교 대상은 매 행을 세 부분으로 나눈 PyTorch 기준값이다. 오프라인 검산에서 정수 산술로 입력과 양쪽 결과를 재구성해 바이트 해시가 같은지도 확인했다.

| CLI | 기존 커널, 옵션 끔 | 기존 커널, 켬 | 수정 커널, 끔 | 수정 커널, 켬 |
|---|---|---|---|---|
| 0.19.1 | 통과 | 통과 | 통과 | 통과 |
| [개발판 8d5cd42](https://github.com/huggingface/kernels/commit/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b) | 통과 | 통과 | 통과 | 통과 |
| 같은 개발판에 [수정안 하나](benchmark-bitwise.diff) 적용 | 통과 | **실패** | 통과 | 통과 |

`bitwise_verification`은 여기서 시험한 두 배포 코드에서는 읽지 않는 클래스 속성이다. 로컬 수정안이 이를 읽을 때만 오류가 재현된 기존 커널을 거부했다. 첫 줄과 두 번째 줄의 통과는 당시의 수치 허용 오차와 일치한다. 이 비교는 정밀도 계약의 차이를 보여 준다. 반복 2회의 CLI 실행 시간으로 속도를 평가하지 않았다.
