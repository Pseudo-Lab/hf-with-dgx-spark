# 상위 128개에 없는 ID가 검증을 통과한 이유

[모델 없는 영문 재현 예제](verify-indices/README.md) · [정수 비교 수정안](benchmark-integer.diff) · [32회 판정 기록](../reports/qwen4-gb10/gb10-01/hf-integer.json) · [오프라인 검사](verify-indices/check.py)

**후보 하나가 명백히 틀렸는데도 검증을 통과했다.** Qwen 4와 같은 크기의 BF16 점수 248,320개를 만들었다. ID 200000부터 200127까지는 1~128점이고 ID 199999는 0.5점이다. 다른 점수는 모두 0이다. `torch.topk(128, sorted=False)`에서 128위인 200000을 129위인 199999로 바꿨다. 상위 128개의 구성원이 바뀌었다. 경계의 점수가 달라 [동점에서 순서가 바뀌는 문제](https://docs.pytorch.org/docs/2.14/generated/torch.topk.html)로 설명할 수 없다.

두 출력은 별개 텐서다. [기준 함수가 값을 덮어쓰는 사례](hf-benchmark-output.md)와는 발생 원인이 다르다. 오류는 [시험용 Python 커널](verify-indices/torch-universal/__init__.py)에만 넣었다. 실제 GB10 Rust 커널에서 이 오류가 관찰됐다는 의미는 없다.

## 실제 명령으로 비교한 네 경우

[0.19.1](https://github.com/huggingface/kernels/blob/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f/kernels/src/kernels/_internals/cli/benchmark.py)과 [개발판 9f1bae5](https://github.com/huggingface/kernels/blob/9f1bae569e546733c50e822c883962b1c8e71ba3/kernels/src/kernels/_internals/cli/benchmark.py#L511-L520)에서 각각 원본과 수정본을 실행했다.

| 입력과 결함 | 기본 판정, CPU·GB10 | 수정 판정, CPU·GB10 |
| --- | --- | --- |
| 128위 대신 129위 ID | 통과 | 거부 |
| ID 200000과 200001의 위치 교환 | 통과 | 거부 |
| 작은 ID 0과 1의 위치 교환 | 거부 | 거부 |
| 정상 결과 | 통과 | 통과 |

판정 한 칸마다 두 버전과 두 장치의 결과가 일치했다. 순서만 바꾼 경우에는 **인덱스 순서까지 동일해야 하는 사용처**를 가정했다. PyTorch 전체 버전에서 같은 동점 순서를 약속하지 않는다. 순서에 무관한 연산의 검증에서는 먼저 각 결과의 순서를 정규화할 수 있다.

## 허용 오차와 정수 비교

[PyTorch 2.14의 비교 규칙](https://docs.pytorch.org/docs/2.14/generated/torch.allclose.html)은 절대 허용 오차와 기준값 크기에 비례하는 항을 더한다. 기존 실행기가 지정하는 절대 허용 오차는 0.01이고 기본 상대 허용 오차는 0.00001이다. 200000에서는 차이가 2.01까지 허용되므로 한 칸 차이를 놓친다.

정수와 불리언에는 dtype 일치와 [`torch.equal`](https://docs.pytorch.org/docs/2.14/generated/torch.equal.html)을 함께 요구했다. 부동소수점과 복소수에는 기존 허용 오차를 유지했다. [선택적 비트 검사](hf-benchmark-bits.md)는 BF16의 부호 있는 0과 NaN 페이로드까지 구별해야 할 때를 다룬다. 이번 수정안은 같은 비교 코드를 건드려 13개 조합에 포함하지 않고 **개발판 원본에 독립적으로** 적용했다.

## 독립 재현

설치된 CLI에는 처음 두 줄을 쓴다. `--live`는 실제 실행 파일을 호출한다. 마지막 두 줄은 Python 표준 라이브러리로 저장된 결과와 그 검사기를 확인한다.

```bash
INDEX_CASE=outside HF_HUB_OFFLINE=1 kernels benchmark ./docs/verify-indices --warmup 1 --iterations 2 --json
python3 -BES docs/verify-indices/check.py --live
python3 -BES docs/verify-indices/check.py
python3 -BES docs/verify-indices/test_checks.py
```

개발판 9f1bae5의 별도 작업 복사본에서 `KREW`를 이 저장소의 절대 경로로 정한다. 해당 개발판의 테스트 환경에서 다음 명령을 실행한다. 수정한 CLI의 네 가지 판정도 확인하려면 그 개발판을 import하도록 구성한 환경에서 `python3 -BES "$KREW/docs/verify-indices/check.py" --live --fixed`를 쓴다.

```bash
git apply --check "$KREW/docs/benchmark-integer.diff"
git apply --include=kernels/tests/test_cli_benchmark.py "$KREW/docs/benchmark-integer.diff"
python -m pytest -q kernels/tests/test_cli_benchmark.py -k 'swapped_indices or accepts_matching_outputs'
git apply --exclude=kernels/tests/test_cli_benchmark.py "$KREW/docs/benchmark-integer.diff"
python -m pytest -q kernels/tests/test_cli_benchmark{,_hub}.py
```

수정 전에는 추가한 여섯 테스트 중 INT32·INT64 교환을 탐지하는 두 건이 실패했다. 수정 후 CPU에서 45건이 통과하고 CUDA 전용 세 건은 제외됐다. GB10에서는 48건이 통과했다. 0.19.1에는 독립된 설치 복사본에서 실행부 한 파일만 적용했다. 외부 이슈나 PR은 아직 제출하지 않았다.
