# BigCodeBench로 비교한 Qwen 4 단일 요청

[Magnitude의 공개 표](https://magnitude.dev/benchmarks)는 128GB DGX Spark와 내부 SSD에서 Qwen 4 35B A3B의 **디코딩 162토큰/초**를 보고한다. 가중치는 RadixArk ModelOpt NVFP4, 디스크 크기는 44GB, 초안 모델은 DFlash 2다. 4k 코드 대화 한 개를 처리하고 프롬프트 캐시를 끈 조건이다. 공개 표에는 측정한 문제 번호, 프롬프트의 토큰 ID, 생성한 길이와 개별 시간이 없어 그 수치의 재현 여부를 판정할 수 없다.

## 측정할 입력을 고정한 방법

[0.3.20의 대화 구성 코드](https://github.com/magnitudedev/magnitude/blob/85dcc5a8670583b4e03d831deba66f7184b13335/inference/evaluation/fixtures/src/magnitude_fixtures/bigcodebench.py)와 [길이 선택 규칙](https://github.com/magnitudedev/magnitude/blob/85dcc5a8670583b4e03d831deba66f7184b13335/inference/evaluation/fixtures/src/magnitude_fixtures/session.py)을 참고했다. [BigCodeBench v0.1.4](https://huggingface.co/datasets/bigcode/bigcodebench/tree/b74c0d0bf70d2c0bc459be537895cca163007f1a/data)의 끝에서 네 문제를 택했다. 한 번에 한 문제씩 독립적으로 실행하기 위한 네 입력이다.

| 마지막 문제 | 앞선 문답 수 | 실제 입력 | 마지막 정답 포함 | 문답 하나 더 포함 |
| --- | ---: | ---: | ---: | ---: |
| 1139 | 13 | 3,804 | 3,953 | 4,170 |
| 1138 | 13 | 3,811 | 3,867 | 4,253 |
| 1137 | 13 | 3,845 | 4,059 | 4,390 |
| 1136 | 13 | 3,893 | 4,078 | 4,322 |

길이의 단위는 [원본 Qwen 4](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)의 토큰이다. `enable_thinking=False`로 시스템 메시지와 마지막 정답까지 넣은 대화가 4,096토큰을 넘지 않는 한도에서 직전 문답을 최근 것부터 추가한다. 실제 추론 때는 **마지막 정답을 빼고** 답변 시작 표시를 붙인다. 네 입력은 총 15,353토큰이고 생성 상한은 각각 1,024토큰이다. 문제마다 앞선 예시들이 서로 겹치므로 독립적인 코드 정답률 표본으로 해석할 수 없다. 생성한 코드는 실행하지 않는다.

## 재검사

[입력별 해시와 환경](gb10-01/code4k/inputs.json)에는 문제나 정답 본문을 넣지 않았다. [검사 코드](../../kernels/gb10-qwen4-lowbit/code4k.py)는 원본 파일의 SHA-256, 대화 메시지와 토큰 ID의 해시, 전후 길이를 대조한다. [경계 검사](../../kernels/gb10-qwen4-lowbit/test_code4k.py)는 길이가 딱 맞는 경우, 잘못된 번호, 변조, 실제 요청에 마지막 정답이 들어가는 회귀를 확인한다.

저장소 루트에서 앞의 두 명령은 CPU와 표준 라이브러리만 필요하다. 입력을 다시 만들려면 `CKPT`를 `tokenizer-compat`가 있는 원본 스냅샷으로, `DATA`를 다운로드 폴더로 지정한다. 재생성에는 Transformers와 PyArrow 22.0.0을 사용했다.

```sh
cd kernels/gb10-qwen4-lowbit
python -BES code4k.py
python -BES test_code4k.py
hf download bigcode/bigcodebench data/v0.1.4-00000-of-00001.parquet \
  --repo-type dataset --revision b74c0d0bf70d2c0bc459be537895cca163007f1a --local-dir "$DATA"
HF_HUB_OFFLINE=1 python -B code4k.py --rebuild "$CKPT" "$DATA"
```

## 출력이 같은 구간에서 측정한 속도

**원본 BF16과 같은 결과로 디코딩 13.22 → 118.86토큰/초(8.99배)**, 입력 처리를 포함하면 10.31 → 54.44토큰/초(5.28배)였다. 무손실 압축, 그래프 재생과 초안 검증을 결합한 효과다. 무손실 목표 모델을 고정하면 DFlash 2의 BF16 초안을 CUDA Rust 저비트 초안으로 바꾼 효과는 디코딩 +2.93%, 전체 +0.97%다.

양자화도 허용하면 W3가 디코딩 221.68토큰/초, Channel4가 첫 토큰을 포함한 전체 76.15토큰/초로 각 지표에서 가장 빨랐다. 두 경로는 원본과 다른 길이와 내용을 생성했다. W3와 Channel4의 디코딩 수치는 [Magnitude에서 보고한 162](https://magnitude.dev/benchmarks)보다 각각 36.84%, 34.08% 높다. 입력을 구성한 규칙은 유사하지만 양자화, 반복 횟수, 종료 길이와 실행 엔진이 달라 상대 시스템에 대한 성능 우위로 해석하지 않는다.

| 목표 모델 | 생성 방식 | 디코딩(토큰/초) | 첫 토큰(초) | 전체(토큰/초) | 네 건 합계(초) | 검증 블록 | 채택한 제안 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformers BF16 | 직접 생성 | 13.22 | 2.942 | 10.31 | 52.188 | – | – |
| 무손실 | 직접 생성 | 37.95 | 1.342 | 27.66 | 19.448 | – | – |
| 무손실 | MTP 7과 접미사 | 116.08 | 1.334 | 54.10 | 9.945 | 91 | 443 |
| 무손실 | DFlash 2 BF16 | 115.47 | 1.337 | 53.91 | 9.979 | 90 | 444 |
| 무손실 | DFlash 2 CUDA Rust | 118.86 | 1.346 | 54.44 | 9.883 | 90 | 444 |
| Channel4 | 직접 생성 | 61.28 | 1.149 | 40.35 | 13.259 | – | – |
| Channel4 | MTP 7과 접미사 | 189.26 | 1.140 | 72.53 | 7.377 | 94 | 437 |
| Channel4 | DFlash 2 BF16 | 201.57 | 1.148 | 73.97 | 7.232 | 87 | 444 |
| Channel4 | DFlash 2 CUDA Rust | 217.21 | 1.143 | 76.15 | 7.026 | 86 | 445 |
| W3 | 직접 생성 | 62.34 | 1.221 | 40.40 | 13.713 | – | – |
| W3 | MTP 7과 접미사 | 187.97 | 1.226 | 70.66 | 7.841 | 98 | 452 |
| W3 | DFlash 2 BF16 | 202.88 | 1.225 | 72.66 | 7.625 | 91 | 459 |
| W3 | DFlash 2 CUDA Rust | 221.68 | 1.228 | 74.81 | 7.406 | 90 | 460 |

실행 로그에서 Transformers는 `causal_conv1d`와 `flash-linear-attention`의 선택적 고속 경로를 쓰지 못해 PyTorch 구현을 사용했다. 원본 대비 수치에는 이 영향도 들어 있다. 입력마다 첫 토큰부터 마지막 토큰까지의 구간으로 디코딩 속도를 구하며, 각 분자에서 첫 토큰 하나를 뺀다. 전체 속도는 입력 처리부터 생성 함수 반환까지를 포함한다. 네 입력의 토큰 합계를 해당 시간 합계로 나눴다. 첫 토큰은 네 건의 중앙값이다. 사전 검증 후 원본은 한 번, 최적화 경로는 정순과 역순으로 한 번씩 측정해 요청별 시간 중앙값을 사용했다. 각 방식 안에서 요청 순서를 바꿨고 방식 간 순서는 고정했다. 수 퍼센트 차이는 재측정에서 바뀔 수 있다. 모델 로딩, 그래프 준비, 증거용 원본 계산과 해시 비교는 제외했다.

### 입력별 디코딩 속도

원본 열은 Transformers 직접 실행이다. 나머지 열은 각 목표 모델에 같은 CUDA Rust 방식으로 DFlash 2를 연결한 결과다. 단위는 토큰/초다.

| 문제 | 원본 | 무손실 | Channel4 | W3 |
| ---: | ---: | ---: | ---: | ---: |
| 1139 | 13.19 | 130.00 | 237.23 | 235.51 |
| 1138 | 13.20 | 103.75 | 183.93 | 204.30 |
| 1137 | 13.24 | 119.52 | 218.52 | 213.82 |
| 1136 | 13.24 | 115.14 | 214.25 | 225.76 |

## 비트 비교와 답변 차이

각 목표 모델에서 직접 생성과 세 가지 초안 검증 경로가 생성한 **모든 ID, 전 어휘 FP32 로짓과 최종 캐시 일곱 종류의 바이트 해시**를 대조했다. 모든 경로가 각자의 목표와 일치했다. 무손실 경로는 원본과도 일치했다. 원본의 그리디 점수는 로짓의 정수 뷰와 같았다. 최적화된 생성 중에 PyTorch로 로짓을 다시 계산하는 과정은 없다. 별도 검증에서 각 위치의 최대 로짓 ID를 확인했고, 시간 측정 때는 각 결과의 ID와 최적화 경로의 최종 캐시를 다시 대조했다.

| 목표 | 원본과 동일한 답변 | 생성 토큰 | 검증한 로짓 | 캐시 원소 | 문제 순서대로 생성한 길이 |
| --- | ---: | ---: | ---: | ---: | --- |
| Transformers BF16 | 4/4 | 538 | 133,596,160 | 234,951,040 | 146 · 53 · 160 · 179 |
| 무손실 | 4/4 | 538 | 133,596,160 | 234,951,040 | 146 · 53 · 160 · 179 |
| Channel4 | 2/4 | 535 | 132,851,200 | 234,919,040 | 139 · 57 · 160 · 179 |
| W3 | 1/4 | 554 | 137,569,280 | 235,120,000 | 139 · 57 · 179 · 179 |

네 문제 모두 종료 토큰으로 끝났다. 각 답변에서 파이썬 구문 분석이 가능한 `task_func`를 확인했다. 코드를 실행하거나 채점하지 않았으므로 정답률을 뜻하지 않는다. 한 문제의 답이 다른 문제의 예시로도 들어가 독립적인 평가에는 부적합하다. [별도 450문항 비교](holdout.md)와 함께 읽는 것이 좋다.

## 재현 자료

[집계](gb10-01/code4k/summary.json) · [원본](gb10-01/code4k/reference.json) · [무손실](gb10-01/code4k/lossless-plus.json) · [Channel4](gb10-01/code4k/channel4.json) · [W3](gb10-01/code4k/ring-mid.json) · [전체 실행](../../kernels/gb10-qwen4-lowbit/code4k_run.py) · [검사](../../kernels/gb10-qwen4-lowbit/code4k_check.py)

입력 재구성 뒤 `kernels/gb10-qwen4-lowbit`에서 실행한다. `PRIVATE`는 기존 W3와 Channel4 체크포인트 디렉터리, `DFLASH`는 DFlash 2 스냅샷, `RUN`은 새 측정 폴더다. [준비 절차](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)를 먼저 따른다. 처음 두 명령만 실행하면 하드웨어 없이 커밋된 기록을 검사할 수 있다.

```sh
python -BES code4k_check.py --git
python -BES test_code4k_check.py
for profile in reference lossless-plus channel4 ring-mid
do
  HF_HUB_OFFLINE=1 python -Bu code4k_run.py "$CKPT" "$DATA" "$PRIVATE" "$DFLASH" "$RUN" "$profile"
done
python -BES code4k_check.py "$RUN" --git --write
```

## 초안의 여러 위치를 함께 검증할 때 W3 입력 읽기

[CUDA Rust에서 입력을 네 쌍씩 읽는 원리](w3-routes.md#동시-요청-8개의-입력을-벡터로-읽기) · [실행](../../kernels/gb10-qwen4-lowbit/vector_draft_run.py) · [회차별 기록](gb10-01/vector-draft/result.json) · [집계](gb10-01/vector-draft/summary.json)

한 번에 한 요청을 처리하면서 목표 모델이 초안의 여러 위치를 검증할 때에도 16바이트 단위 입력 읽기를 적용할 수 있다. 위와 같은 BigCodeBench 대화 네 건을 W3 모델에 넣었다. 같은 초안 방식에서 기존 → 벡터 → 벡터 → 기존 순서로 잰 결과다.

| 초안 방식 | 디코딩 토큰/초 | 디코딩 변화 | 첫 토큰 포함 토큰/초 | 전체 변화 | 첫 토큰 중앙값(초) |
|---|---:|---:|---:|---:|---:|
| MTP 7과 접미사 | 187.63 → 189.69 | +1.10% | 70.03 → 70.21 | +0.25% | 1.243 → 1.245 |
| DFlash 2 CUDA Rust | 221.35 → **224.94** | +1.62% | 74.42 → **74.95** | +0.71% | 1.238 → 1.235 |

첫 토큰까지의 시간이 전체에서 큰 비중을 차지했다. DFlash 2의 네 요청 합계는 7.444초에서 7.392초로 약 52ms 줄었다. 디코딩 변화는 앞뒤 두 쌍에서 각각 +1.76%, +1.48%였다. 일부 회차에 CPU 빌드와 검사가 진행됐고 입력은 네 개뿐이라 이 차이를 일반적인 코드 생성 속도 차이로 확대하기 어렵다.

MTP는 검증 폭 2~8과 16에서, DFlash 2는 2·3·4·6·8에서 40개 층의 호출 순서를 확인했다. 두 경로의 검증 횟수와 채택 수는 각각 98회·452개와 90회·460개로 입력 읽기를 바꾸기 전후가 같았다. 따로 검사한 554개 생성 토큰과 FP32 로짓 137,569,280개, 최종 상태가 동일한 W3의 단일 토큰 실행과 일치했다. 코드의 실행 결과나 정답률을 비교한 시험은 아니다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES vector_draft_check.py --git
python3 -BES test_vector_draft_check.py
```
