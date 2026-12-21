# GB10 한 대에서 Qwen 4 서버를 비교할 때

[갱신한 80건의 입력 처리와 코드 생성 비교](#긴-입력-처리와-코드-생성의-비교-기준) · [입력 길이별 비교 화면](gb10-01/spark-update/compare.html)

## 첫 비교에 사용한 75건

[공개 원자료](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df) · [75개 기록 요약](gb10-01/spark-panel/receipts.json) · [필터로 비교하기](gb10-01/spark-panel/explore.html) · [같은 장비에서 측정한 기록](matchup.md) · [GPUwerk의 32개 요청](gpuwerk.md)

**동시 요청 8개에서 한 대로 472.37토큰/초를 처리한 [Flux Engine 1.3.3 기록](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-theapathy-flux-v133)을 비교 목표로 삼는다.** 제출된 세 실행은 469.30~479.31토큰/초였다. 세 라운드 24개 스트림의 첫 토큰 시간 중앙값은 0.347초였다. 별도의 과제 12개 중 11개를 통과했다. 가중치 경로는 정밀도를 낮췄고 KV는 BF16으로 신고했다. 제출자는 Rust와 CUDA를 사용한다고 밝혔다. 이 수치는 외부 서버에서 측정했다.

같은 비교 ID로 대상 모델을 원래 정밀도로 유지하고 KV도 BF16이라고 신고한 대표 기록은 [SparkQwen strict 0.9.3](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-sparkqwen-strict-093)이다. 동시 요청 1개와 8개에서 각각 85.80, 242.41토큰/초였고 과제는 9개 통과했다. 표의 정밀도만으로 PyTorch와 모든 비트가 같은지는 알 수 없다. Qwen4-35B-A3B라는 이름 안에도 체크포인트, 변환, 추론 방식이 다르다.

![동시 요청 한 개와 여덟 개의 코드 작성 속도, 실제 범위와 품질을 나란히 놓은 16개 제출 기록](gb10-01/spark-panel/speed.svg)

[Flux의 제출 설명](https://github.com/Enntity/sparkmodelbench/blob/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-theapathy-flux-v133/entry.json)에 따르면 [NVFP4 체크포인트](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid)를 읽은 뒤 프리필과 문서 확률 평가에는 NVFP4 전문가를, 디코딩과 초안 검증에는 별도 3.25비트 QTIP 전문가를 쓴다. 이 경로의 NLL은 실제 생성 단계에서 사용한 QTIP 모델의 점수로 해석할 수 없다. [같은 문서에서 각 가중치를 고정한 실험](spark-fidelity.md)은 이 문제를 구분한다.

Tessera 0.8.0 제출에 쓰인 배포판과 후속 v2는 같은 이름으로 3.5비트를 표시한다. [두 버전의 전문가 10,240개를 확인한 결과](spark-widths.md) 제출판은 층 단위로 폭을 정했고, v2는 같은 층에서도 전문가와 투영별로 폭을 달리했다.

## 같은 조건으로 읽을 수 있는 범위

[Enntity의 SparkModelBench](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df)에서 2026년 12월 4~17일의 Qwen4-35B-A3B 기록을 전부 가져왔다. Alex Ellis와 OpenFaaS가 공개한 [RigMark](https://github.com/alexellis/rigmark/tree/946394fa53db83a6865f6e3ae56594e1c299fb2a)와 [RigMark Quality](https://github.com/Enntity/rigmark-quality/tree/452be9d2a9bb19c1085b8048991f6263df9f1b5f)를 사용한다. SparkModelBench의 커밋은 여러 개다. 같은 조건을 골라내기 위해 [프로토콜](https://github.com/Enntity/sparkmodelbench/blob/839c139320598b365c2b540d5b9be23ae1c181df/protocol.json)과 RigMark 커밋을 대조했다. 이 표는 공개한 수치의 재검산이다. 제삼자의 서버에서 나온 응답을 우리 장비에서 다시 생성하거나 코드 과제를 다시 채점하지 않았다.

1. DGX Spark 두 대를 사용한 8건은 따로 본다. 한 대의 67건은 패키지 38개와 실행기 표기 22종에서 나왔다. 실험 분기나 같은 구현의 여러 버전이 들어 있다.
2. 한 대에서 기본 비교 ID `sparkmodelbench-v1`을 사용한 33건 중 각 스트림의 시간과 사용량을 확인할 수 있는 기록은 31건이다. 비교 ID는 요청에 삽입하는 문자열과 입력 토큰에 영향을 준다.
3. 각 패키지에서 원 사이트가 대표로 고른 기록(`is_current_best`)만 남기면 16건이다. 모두 단일 요청 출력 검사 15개를 통과했다. 이 선택은 패키지마다 가장 빠른 버전을 고르는 방법과 다르다. 게시 뒤 집계 방식이나 대표 기록이 바뀌어도 아래 커밋을 기준으로 다시 만들 수 있다.
4. 전체 75건 중 71건은 **852라운드, 3,195개 스트림**의 길이와 시간을 확인했다. 세 건은 동시 요청의 요약만 있다. [Vade 0.3.1 preview](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-vade-v031-nvfp4-preview)는 다른 실행 ID에서 가져온 요약이므로 기본 비교에서 뺐다. 메타데이터 차이와 요약의 유무를 검사한다.

## 평균 속도와 품질을 한 숫자로 합치지 않는 이유

- 이전 버전까지 포함해 8개 요청에서 제일 높은 중앙값은 [ALDRISE 8.0](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-aldrise-v80)의 498.29토큰/초다. 단일 코드 출력은 5개 중 4개가 검사를 통과했고 별도 과제는 9개가 통과했다. 8.1은 423.57토큰/초로 낮아졌지만 출력 검사를 모두 통과했고 과제 하나를 더 맞혔다.
- 단일 요청의 디코딩은 다섯 번씩 코드를 작성하고 산문과 구조화된 데이터를 생성한다. 상한은 8,192토큰이다. [Hibana fast](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-prestonlogan-v180-hibana-fast)는 각각 294.68, 139.91, 601.05토큰/초다. 비교 ID가 다르고 아래 256토큰 작업과 길이도 다르다.
- 별도 과제 12개는 코드, 문서 이해와 지시 준수 등을 검사한다. 짧은 문서의 NLL은 46개에서 24,205토큰, 긴 문서는 1개에서 31,466토큰을 채점했다. 각 입력의 첫 32토큰은 제외했다. 원본 텍스트의 다음 토큰에 높은 확률을 줄수록 NLL이 낮다. 한 대의 기록에서 짧은 문서까지 평가한 것은 50건, 두 구간 모두 평가한 것은 45건이다. 누락값을 0점으로 대체하지 않는다.
- `native`는 대상 모델의 연산 정밀도, `bf16`·`fp8`·`exact` 등은 장기 보관하는 KV에 대한 분류다. 예를 들어 `native` 7건 중 2건은 FP8 KV다. `reduced`에는 비트 수와 방식이 다른 구현이 들어간다. 어떤 정밀도든 별도 대조 없이는 비트 일치로 간주하지 않는다.

## 공통 조건의 코드 요청 16건

[동시성 시험](https://github.com/alexellis/rigmark/blob/946394fa53db83a6865f6e3ae56594e1c299fb2a/PROTOCOL.md#concurrency)은 각 라운드에 요청을 함께 시작한다. 처리량은 모든 스트림의 생성량을 전체 경과 시간으로 나눈 값이다. 한 요청에 고유한 문자열을 넣고 256토큰을 생성하며 요청 수마다 세 라운드를 돈다. 속도 단위는 토큰/초다. **1·2·4·8개 열은 세 라운드의 중앙값**이다. 첫 토큰은 동시 요청 8개에서 총 24개 스트림의 중앙값이다. 직렬 요청, 스케줄링 방식이 다른 대기열, 반복 재사용 실험과 속도비를 계산하지 않는다.

<!-- public-spark-start -->
| 공개 실행 ID | 대상 / KV | 1개 | 2개 | 4개 | 8개 | 8개 범위 | 첫 토큰 초 | 과제 | 짧은 NLL | 긴 NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [theapathy-flux-v133](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-theapathy-flux-v133) | reduced / bf16 | 168.79 | 226.02 | 316.03 | 472.37 | 469.30~479.31 | 0.347 | 11/12 | 1.3201 | 0.6205 |
| [swift-getaway](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-swift-getaway) | reduced / fp8 | 154.17 | 207.72 | 304.23 | 424.84 | 418.84~424.86 | 0.637 | 9/12 | 1.3228 | 0.6179 |
| [aldrise-v81](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-aldrise-v81) | reduced / fp8 | 181.26 | 222.39 | 307.01 | 423.57 | 417.49~452.92 | 0.577 | 10/12 | 1.3248 | 0.6205 |
| [sparkqwen-spark-093](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-sparkqwen-spark-093) | reduced / bf16 | 155.76 | 221.23 | 288.85 | 423.14 | 407.87~455.86 | 0.373 | 10/12 | 1.3238 | 0.6167 |
| [lex4-v3-mma21](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-lex4-v3-mma21) | reduced / fp8 | 118.70 | 226.68 | 286.36 | 372.21 | 369.18~388.75 | 0.318 | 10/12 | 1.3264 | 0.6164 |
| [kindlingai-tessera-v080-bit350](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-kindlingai-tessera-v080-bit350) | reduced / fp8 | 129.30 | 178.11 | 291.08 | 369.12 | 367.35~399.86 | 0.773 | 9/12 | 1.3142 | 0.6080 |
| [brane-cuda-v7](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-brane-cuda-v7) | reduced / bf16 | 147.62 | 208.74 | 277.86 | 347.86 | 337.61~361.06 | 0.569 | 10/12 | 1.3291 | 0.6153 |
| [rad-v077](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-rad-v077) | reduced / fp16 | 132.22 | 169.88 | 238.17 | 344.17 | 338.58~358.69 | 0.330 | 11/12 | 1.3288 | 0.6165 |
| [atlas-pr483-maplepaladin73](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-atlas-pr483-maplepaladin73) | reduced / bf16 | 112.60 | 164.49 | 204.49 | 277.13 | 276.52~298.36 | 0.566 | 9/12 | 1.3234 | 0.6138 |
| [sparkqwen-strict-093](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-sparkqwen-strict-093) | native / bf16 | 85.80 | 108.11 | 168.18 | 242.41 | 225.19~248.20 | 0.494 | 9/12 | 1.3167 | 0.6071 |
| [diffbot-vllm](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-diffbot-vllm) | reduced / nvfp4 | 89.81 | 125.97 | 192.57 | 237.49 | 231.34~251.02 | 0.365 | 10/12 | 1.3221 | 0.6104 |
| [tortoise-v0119](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-tortoise-v0119) | reduced / fp8 | 108.53 | 100.71 | 144.55 | 225.73 | 219.33~251.31 | 0.442 | 10/12 | 1.3289 | 0.6178 |
| [nosia-v3](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-nosia-v3) | reduced / fp8 | 134.89 | 175.51 | 238.20 | 225.26 | 222.46~229.88 | 2.183 | 11/12 | 1.3330 | 0.6276 |
| [runtimenotes-vllm-dflash](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-runtimenotes-vllm-dflash) | native / fp8 | 58.93 | 93.51 | 122.26 | 182.19 | 174.51~184.87 | 0.399 | 10/12 | 1.3165 | 0.6077 |
| [runtimenotes-vllm-mtp](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-runtimenotes-vllm-mtp) | native / fp8 | 56.27 | 81.59 | 121.33 | 175.40 | 170.97~175.92 | 0.401 | 9/12 | 1.3165 | 0.6079 |
| [coolcrisys-llamacpp](https://github.com/Enntity/sparkmodelbench/tree/839c139320598b365c2b540d5b9be23ae1c181df/leaderboard/runs/qwen4-35b-a3b-coolcrisys-llamacpp) | reduced / int8 | 59.77 | 92.37 | 125.04 | 126.20 | 124.39~132.30 | 4.388 | 9/12 | — | — |
<!-- public-spark-end -->

## 재현과 검증

[필터 화면](gb10-01/spark-panel/explore.html)은 저장소를 내려받아 브라우저에서 열면 된다. 별도 서버나 네트워크 연결 없이 동작한다. 원자료 링크를 따라갈 때만 GitHub가 필요하다. 전체 75개 제출의 날짜, 패키지, 장비 대수, 모델과 KV 분류, 속도와 품질을 [요약 파일](gb10-01/spark-panel/receipts.json)에 보관했다. 생성된 답변과 원본 문서는 복제하지 않았다.

`kernels/gb10-qwen4-lowbit`에서 Python 표준 라이브러리로 요약 검증, 표와 그림 대조를 실행한다.

```bash
python -BES spark_receipts.py
python -BES spark_panel.py
```

원 사이트의 파일에서도 다시 계산하려면 아래와 같이 일반 파일만 읽는다. 원격의 스크립트는 실행하지 않는다. 인덱스, 프로토콜, 모든 관련 제출 파일의 SHA-256, 라운드별 처리량과 스트림별 중앙값, 원 사이트의 반올림과 시간 해상도를 확인한다. 공개 분석 코드는 자체 구현했다. 원 프로젝트의 [저작자와 라이선스](https://github.com/Enntity/sparkmodelbench/blob/839c139320598b365c2b540d5b9be23ae1c181df/NOTICE)를 참고한다.

```bash
git clone --bare --no-checkout https://github.com/Enntity/sparkmodelbench.git "$HOME/sparkmodelbench.git"
python -BES spark_receipts.py --repo "$HOME/sparkmodelbench.git"
```

[코드 작성 45건의 로컬 결과와 공개 서버 비교](spark-local.md#45개-요청의-실행-결과)과 [세 가지 양자화 방식의 문서별 확률 비교](spark-fidelity.md)에서는 원래 가중치와 동일해야 하는 항목과 같은 양자화 내에서 비교할 항목을 구분한다.

## 긴 입력 처리와 코드 생성의 비교 기준

[입력 길이와 동시 요청 수로 비교하기](gb10-01/spark-update/compare.html) · [추가된 측정과 캐시 기록](gb10-01/spark-update/increment.json) · [원자료](https://github.com/Enntity/sparkmodelbench/tree/a0ecc1c19817b3f444268a8fc01eaf3f0803851c) · [검산 코드](../../kernels/gb10-qwen4-lowbit/spark_update.py)

**긴 입력을 처음 읽을 때는 ALDRISE가 가장 빨랐고, 8개 요청에 코드를 생성할 때는 Flux가 가장 빨랐다.** 32,768토큰의 긴 입력과 8개 코드 요청은 각각 독립된 실험이다. 열별로 가장 높은 값이 다른 시스템에서 나왔다.

| 한 대에서 실행한 대표 사례 | 가중치와 KV | 32,768 입력 토큰/초 | 첫 토큰 초 | 캐시를 쓴 재요청 초 | 코드 1개 / 8개 토큰/초 | 과제 |
|---|---|---:|---:|---:|---:|---:|
| [ALDRISE 8.1](https://github.com/Enntity/sparkmodelbench/blob/a0ecc1c19817b3f444268a8fc01eaf3f0803851c/leaderboard/runs/qwen4-35b-a3b-aldrise-v81/entry.json) | NVFP4·QTIP / FP8 | 15,662.90 | 2.092 | 0.005 | 181.26 / 423.57 | 10/12 |
| [Flux 1.3.3](https://github.com/Enntity/sparkmodelbench/blob/a0ecc1c19817b3f444268a8fc01eaf3f0803851c/leaderboard/runs/qwen4-35b-a3b-theapathy-flux-v133/entry.json) | NVFP4·QTIP / BF16 | 11,863.90 | 2.762 | 0.023 | 168.79 / 472.37 | 11/12 |
| [Sparkles 3.4.0](https://github.com/Enntity/sparkmodelbench/blob/a0ecc1c19817b3f444268a8fc01eaf3f0803851c/leaderboard/runs/qwen4-35b-a3b-sparkles-v340-dgx-spark-tp1/entry.json) | Q4GB10 H2 등 / NVFP4 | 8,685.12 | 3.773 | 0.022 | 141.44 / 372.50 | 10/12 |
| [SparkQwen strict 0.9.3](https://github.com/Enntity/sparkmodelbench/blob/a0ecc1c19817b3f444268a8fc01eaf3f0803851c/leaderboard/runs/qwen4-35b-a3b-sparkqwen-strict-093/entry.json) | 공식 FP8 / BF16 | 5,257.11 | 6.233 | 0.026 | 85.80 / 242.41 | 9/12 |
| [Runtime Notes vLLM MTP](https://github.com/Enntity/sparkmodelbench/blob/a0ecc1c19817b3f444268a8fc01eaf3f0803851c/leaderboard/runs/qwen4-35b-a3b-runtimenotes-vllm-mtp-20261221/entry.json) | 공식 FP8 / FP8 | 4,040.32 | 8.110 | 0.274 | 57.16 / 178.67 | 9/12 |

기존 75건에서 5건을 추가했다. 기존 실행은 한 건의 대표 여부만 바뀌었다. 공개된 80건 중 72건은 장비 한 대, 8건은 두 대다. 한 대에서 공통 비교 ID를 사용하고 요청별 기록과 출력 검사 15건을 모두 갖춘 패키지 대표는 17건이다. 이 중 14건에서 각 길이의 첫 요청 세 번 모두 캐시 재사용이 0으로 기록됐다. 위 표는 두 속도 지표의 선두와 신규 대표 두 건, 공식 FP8 가중치와 BF16 KV를 함께 사용한 예를 보여 준다.

- 8,192·32,768토큰 입력의 첫 요청과 재요청이 모두 있는 기록은 총 134쌍이고 그중 122쌍은 첫 요청에 캐시를 쓰지 않았다고 확인할 수 있다. [측정 규칙](https://github.com/Enntity/sparkmodelbench/blob/a0ecc1c19817b3f444268a8fc01eaf3f0803851c/run.py#L96-L111)에 따라 세 번의 중앙값을 사용했다. 공개된 입력 길이와 토큰/초로 계산한 시간이 첫 토큰 시간의 반올림 범위 안에 있는지 확인했다. 재요청은 예를 들어 Sparkles가 32,767토큰을, ALDRISE가 32,768토큰을 재사용했다.
- 코드 생성은 요청마다 256토큰을 보내는 데 걸린 전체 시간으로 계산한다. 세 번의 처리량 중앙값을 사용한다. 추가된 Sparkles 제출 중 [3.1.0](https://github.com/Enntity/sparkmodelbench/blob/a0ecc1c19817b3f444268a8fc01eaf3f0803851c/leaderboard/runs/qwen4-35b-a3b-sparkles-v310-dgx-spark-tp1/entry.json)은 384.67토큰/초였지만 출력 검사가 14/15라 기본 목록에서 제외했다. 화면에서 ‘1대 · 전체’를 선택하면 확인할 수 있다. 12개 별도 과제는 출력 검사와 구별한다.
- `native`는 제출한 체크포인트의 원래 정밀도를 뜻한다. 위 표의 두 `native` 사례는 공식 FP8 모델이다. ALDRISE와 Flux는 프리필과 디코딩의 전문가 가중치 형식도 다르다. 위의 어떤 기록으로도 BF16 원본과 출력 비트가 일치한다고 판단할 수 없다.
- [KREW에서 측정한 32,257토큰 표](grouped-query.md#어텐션-타일과-deltanet-스캔을-함께-적용한-전체-모델)는 BF16 4,800, W3 4,947토큰/초였다. 입력 내용, 길이, 서버 경계가 달라 이 표에 합산하지 않았다. [같은 공개 코드 요청으로 측정한 별도 실험](spark-local.md)도 참고할 수 있다.

```bash
# kernels/gb10-qwen4-lowbit 에서 로컬 검산
python3 -BES spark_update.py
python3 -BES test_spark_update.py

# 선택 사항. 외부 코드를 실행하지 않고 Git 개체와 직접 대조한다.
git clone --bare https://github.com/Enntity/sparkmodelbench.git "$BARE"
python3 -BES spark_update.py --repo "$BARE"
```

## 같은 공개 입력으로 재본 첫 토큰 시간

[실행한 코드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/f517ec2ae33363e690e1016283e460446fcb142a) · [계산표](gb10-01/hf-cold/summary.json) · BF16 [정순](gb10-01/hf-cold/3-staged.json) / [역순](gb10-01/hf-cold/4-staged.json) · W3 [정순](gb10-01/hf-cold/0-w3.json) / [역순](gb10-01/hf-cold/7-w3.json) · [검산](../../docs/check_hf_cold.py)

**첫 토큰을 받을 때까지 걸린 HTTP 시간은 32,768토큰에서 BF16 7.013 → 6.952초, W3 6.859 → 6.786초였다.** 두 길이에서 BF16은 12쌍 모두, W3는 12쌍 중 10쌍에서 개선됐다. 장치 입력으로 직접 호출했을 때는 두 모델 모두 12쌍 전부 빨랐다.

| 가중치 | 입력 토큰 | 경계 | 기준 ms | 변경 ms | 변경 후 입력 토큰/초 | 합산 처리량 변화 | 더 빨랐던 쌍 |
|---|---:|---|---:|---:|---:|---:|---:|
| BF16 | 8,192 | GPU 입력 | 1,674.65 | 1,661.17 | 4,931.48 | +0.76% | 6/6 |
| BF16 | 8,192 | HTTP | 1,680.33 | 1,664.23 | 4,922.39 | +0.94% | 6/6 |
| BF16 | 32,768 | GPU 입력 | 7,007.89 | 6,941.71 | 4,720.46 | +1.15% | 6/6 |
| BF16 | 32,768 | HTTP | 7,012.78 | 6,951.67 | 4,713.69 | +0.79% | 6/6 |
| W3 | 8,192 | GPU 입력 | 1,553.77 | 1,531.18 | 5,350.12 | +2.03% | 6/6 |
| W3 | 8,192 | HTTP | 1,551.83 | 1,542.92 | 5,309.43 | +0.68% | 5/6 |
| W3 | 32,768 | GPU 입력 | 6,849.67 | 6,764.47 | 4,844.14 | +1.56% | 6/6 |
| W3 | 32,768 | HTTP | 6,858.51 | 6,785.85 | 4,828.87 | +0.91% | 5/6 |

- [RigMark의 생성 규칙](https://github.com/alexellis/rigmark/blob/946394fa53db83a6865f6e3ae56594e1c299fb2a/bench.py#L488-L585)과 [SparkModelBench의 설정](https://github.com/Enntity/sparkmodelbench/blob/a0ecc1c19817b3f444268a8fc01eaf3f0803851c/run.py#L96-L111)을 사용했다. `sparkmodelbench-v1`로 입력 길이마다 다른 접두사 세 개를 만들고 29토큰 단위를 반복해 정확한 길이에서 잘랐다. 입력 122,880개 ID의 해시를 고정했다. 각 요청을 시작할 때 KV와 순환 상태를 새로 만든다.
- [어텐션과 DeltaNet 네 조합](grouped-query.md#어텐션-타일과-deltanet-스캔을-함께-적용한-전체-모델) 중 A와 D를 같은 프로세스에서 실행했다. A는 그룹 어텐션과 기존 스캔, D는 `--qsa-prompt-tiles auto --delta-head-order`다. 각 모델의 두 번째 프로세스에서 순서와 입력 순열을 뒤집었다. 한 정책당 어텐션 10개 층과 DeltaNet 30개 층의 실제 호출 횟수도 검사했다.
- GPU 입력은 미리 올린 ID로 생성 호출 전후를 동기화한 벽시계다. HTTP는 한 번에 한 요청씩 같은 기기의 스트리밍 서버에 토큰 ID를 보내 첫 텍스트가 도착할 때까지 측정했다. 각 행의 시간과 초당 입력량은 각각 6회 중앙값, 처리량 변화는 같은 입력들의 기준 시간 합을 변경 시간 합으로 나눈 값에서 1을 뺐다. 둘 다 모델 로드, 최초 경로 검사와 별도 대조 실행을 제외했다.
- 각 정밀도에서 정책과 프로세스를 바꿔도 여섯 프롬프트의 첫 토큰, 전체 어휘 FP32 로짓 1,489,920개, 캐시 1,398,386,880개 원소와 전문가 라우팅의 해시가 일치했다. 시간 측정에서도 첫 토큰 ID와 HTTP 본문을 점검했다. BF16과 W3는 서로 다른 모델이다. 첫 단계만으로 긴 답변의 품질을 평가할 수 없다.

**공개 기록과의 차이**를 보려면 위의 32,768토큰 HTTP 행을 사용한다. [ALDRISE 8.1](https://github.com/Enntity/sparkmodelbench/blob/a0ecc1c19817b3f444268a8fc01eaf3f0803851c/leaderboard/runs/qwen4-35b-a3b-aldrise-v81/entry.json)의 입력 처리량 15,662.90토큰/초는 여기서 측정한 W3 4,828.87토큰/초의 3.24배다. [공식 FP8을 사용한 SparkQwen strict](https://github.com/Enntity/sparkmodelbench/blob/a0ecc1c19817b3f444268a8fc01eaf3f0803851c/leaderboard/runs/qwen4-35b-a3b-sparkqwen-strict-093/entry.json)는 5,257.11토큰/초였다. 측정한 가중치, KV 형식과 서버가 다르다. 공개 요청은 최대 8토큰을 허용한다. KREW 측정은 용량 32,768에 맞춰 첫 토큰 한 개로 종료했다. 공식 제출이나 공개 모델과의 비트 동등성 검증은 하지 않았다.

```bash
# 위 빌드의 로컬 HF 패키지 네 개와 grouped-query 실험의 입력 자료를 준비한다.
python3 -BES docs/check_hf_cold.py --git
python3 -BES docs/test_hf_cold.py
git clone --bare https://github.com/alexellis/rigmark.git "$RIG"
for i in 0 3 4 7; do
    extra=()
    if [[ $i == 0 || $i == 7 ]]; then extra=(--cached "$PRIV/ring-mid.safetensors"); fi
    python3 -PBu docs/check_hf_cold.py --repo "$RIG" --measure "$i" --git \
        --root "$CKPT" --fixtures "$FIXTURES" --inputs "$INPUTS" --folder "$NEW" "${extra[@]}"
done
python3 -BES docs/check_hf_cold.py --repo "$RIG" --folder "$NEW" --inputs "$INPUTS" --git --write
```
