# 모델 없이 Qwen 4의 초안 검색 커널 검증하기

[전체 모델의 속도와 비트 검사](../reports/qwen4-gb10/draft-index.md) · [벤치마크](../kernels/gb10-binary-draft/benchmarks/benchmark.py) · [66개 결과의 전체 표본](../reports/qwen4-gb10/gb10-01/hf-shortlist.json) · [검사기](check_hf_draft.py)

**상위 128개를 선택하는 CUDA Rust 커널이 전체 어휘 248,320행에서 2.93배 빨랐다.** 1비트 부호와 그룹별 크기로 점수를 만들고 두 후보를 가린 뒤 선택까지 하면 353.48μs에서 325.24μs로 줄었다. 첫 연산을 포함하면 차이가 작아진다.

이 표에서는 Qwen 4와 같은 크기의 임의 입력을 쓴다. 모델을 내려받거나 Hub에 접속하지 않는다. GB10의 커널 호출만 측정하므로 이 배율을 그대로 추론 속도에 적용할 수 없다.

## 같은 패키지로 CLI 세 가지 비교

| 행 수 | 점수만 | 선택만 | 결합(μs) | 결합 배속 | 호스트 포함(μs) | 정수 수정본 | 비트 검사본 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15,296 | 1.39× | 4.55× | 44.48 → 14.42 | 3.08× | 45.18 → 15.79 | 3.08× | 3.10× |
| 23,488 | 1.27× | 2.88× | 34.15 → 16.26 | 2.10× | 35.11 → 17.21 | 2.10× | 2.10× |
| 39,840 | 1.45× | 2.99× | 41.22 → 19.80 | 2.08× | 41.69 → 20.26 | 2.07× | 2.07× |
| 72,480 | 1.41× | 3.08× | 62.39 → 32.40 | 1.93× | 62.54 → 32.92 | 1.44× | 1.79× |
| 248,320 | 1.03× | 2.93× | 353.48 → 325.24 | 1.09× | 355.91 → 325.13 | 1.09× | 1.11× |

- 점수만 비교할 때는 같은 W1A8의 기존 CUDA Rust 배치와 단일 입력을 위한 새 배치를 썼다. 선택만 비교할 때는 동일한 BF16 점수에 PyTorch CUDA의 `topk(128, sorted=False)`와 `select128`을 각각 실행했다. 결합 시간은 두 가지 변경을 모두 넣고 두 위치를 가리는 연산까지 넣어 따로 측정했다.
- 왼쪽 다섯 결과 열에는 [기본 개발판 9f1bae5](https://github.com/huggingface/kernels/tree/9f1bae569e546733c50e822c883962b1c8e71ba3)의 측정값을 썼다. 호스트 포함 시간 외에는 장치 시간이다. 각 시간은 준비 5번 뒤 표본 17개의 중앙값이다. 배속은 각각의 중앙값끼리 나눈 값이다. GPU, CUDA 13.0, PyTorch 2.14.1+cu130과 [빌드 커밋](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/bd4ec4cbd3f25c6408ee446c879e03b10a057879/kernels/gb10-binary-draft)은 같다.
- 마지막 두 열은 각각 [정수 비교 수정안](hf-benchmark-indices.md)과 [비트 검사 포함 13개 수정안](hf-patches.md)에서 잰 결합 배속이다. 세 번의 실행은 순서를 바꾸지 않았다. 특히 72,480행의 장치 배속은 1.44~1.93으로 변동했다. 이 표로 검증 로직 자체의 시간 차이를 추론할 수 없다.
- 같은 데이터를 그래프로 반복 실행하므로 일부 가중치를 장치 캐시에서 다시 읽을 수 있다. 실제 Qwen 4의 출력층에서 호출 사이에 192MiB의 별도 버퍼를 갱신하는 [별도 측정](../reports/qwen4-gb10/draft-index.md)도 함께 본다. 캐시 적중률을 직접 계측하지는 않았다.

## 틀린 인덱스가 통과하는 것을 막는 방법

기본 CLI의 상대 오차가 큰 정수 ID에서 1만큼의 차이를 허용한다. 패키지는 타이밍 측정을 시작하기 전에 자체적으로 출력 크기, 자료형, 장치와 바이트를 검사한다. 각각 기존 검색기가 만든 BF16 점수와 PyTorch의 **순서까지 포함한 INT64 인덱스**를 비교한다. 이 기준 검사는 실제 모델 생성 경로에 포함되지 않는다.

각 실행기의 22개 결과 중 18개가 새 `Shortlist`이며 전부 CUDA 그래프로 측정됐다. 다섯 크기에서 세 연산씩 시험했고 전체 크기에서 동점 257개, 부호 있는 0, NaN 127개와 양의 무한대 세 개도 시험했다. 나머지 네 건은 기존 `DraftSearch`의 일반 실행이다. 표준 출력과 별도 JSON Lines 기록이 22건씩 모두 같았다. 패키지의 60개 테스트도 통과했다.

[PyTorch CUDA 구현](https://github.com/pytorch/pytorch/blob/5c4886908584029761b579af026dcfb627c84070/aten/src/ATen/native/cuda/TensorTopK.cu#L1229-L1260)은 특정 커밋에 고정했다. [동점 인덱스의 일반 계약](https://docs.pytorch.org/docs/2.14/generated/torch.topk.html)에 의존해 다른 PyTorch 빌드의 정렬까지 보장할 수 없다.

## 실행

저장소 루트에서 Python 표준 라이브러리로 수치와 검사 코드를 확인한다. 이력이 없다면 `--git`을 생략한다.

```bash
python3 -BES docs/check_hf_draft.py --git
python3 -BES docs/test_hf_draft.py
```

새로 측정할 때에는 [패키지 빌드](../kernels/gb10-binary-draft/README.md#빌드)를 마치고 위의 개발판을 import하는 환경에서 실행한다. 처음 실행하는 빈 작업 폴더로 결과를 보낸다. `--output`은 기존 파일에 덧붙일 수 있다.

```bash
cd kernels/gb10-binary-draft
result=$(mktemp -d)
HF_HUB_OFFLINE=1 kernels benchmark ./build --iterations 17 --warmup 5 --json \
    --output "$result/records.jsonl" >"$result/timing.jsonl"
```

각 수정본도 별도 환경에서 같은 빌드와 같은 명령을 쓴다. 검증 도구는 두 출력, 장치와 PyTorch 정보, 소스 해시, 각 시간 표본 수, 중앙값과 가속 비율을 확인한다. 공개한 기록에는 각 실행기의 해시와 표본을 저장했다.
