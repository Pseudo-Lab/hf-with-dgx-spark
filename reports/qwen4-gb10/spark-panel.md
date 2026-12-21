# GB10 한 대에서 Qwen 4 서버를 비교할 때

[같은 장비에서 비교한 속도와 정답](competition.md) · [82건의 입력 처리와 코드 생성 비교](gb10-01/spark-82/compare.html) · [동시 8요청에서 바뀐 비교 기준](#동시-8요청에서-바뀐-비교-기준) · [Sparkles 두 버전의 차이](#sparkles-두-버전에서-첫-입력과-코드-생성-비교) · [이전 80건의 측정 기준](#긴-입력-처리와-코드-생성의-비교-기준)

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

## Sparkles 두 버전에서 첫 입력과 코드 생성 비교

[전체 81건에서 길이·동시 요청·캐시로 찾기](gb10-01/spark-81/compare.html) · [추가 원자료](gb10-01/spark-81/sparkles.json) · [공개 측정 카드](https://github.com/Enntity/sparkmodelbench/blob/033f3dcb7e21161c78c01c9caf0c7f9f17b0bc9a/leaderboard/runs/qwen4-35b-a3b-sparkles-v360-dgx-spark-tp1/CARD.md) · [집계 코드](../../kernels/gb10-qwen4-lowbit/spark_followup.py)

[새 제출 3.6.0](https://github.com/Enntity/sparkmodelbench/blob/033f3dcb7e21161c78c01c9caf0c7f9f17b0bc9a/leaderboard/runs/qwen4-35b-a3b-sparkles-v360-dgx-spark-tp1/entry.json)은 DGX Spark 한 대에서 NVFP4와 3.67비트 전문가를 함께 유지하고 PLE에는 FP8, KV 캐시에는 NVFP4를 쓴다. 입력 처리에는 Gated DeltaNet과 잔차 혼합을 결합한 경로를, 생성에는 DFlash2와 접미사 제안을 사용한다. 이 기록을 앞선 **같은 패키지의 3.4.0**과 대조했다. 아래는 외부의 공개 수치를 재집계한 결과다.

| 공개 설정 | 8,192토큰 첫 요청 (토큰/초) | 32,768토큰 첫 요청 (토큰/초) | 32,768토큰 첫 응답 (초) | 재요청 (초) |
|---|---:|---:|---:|---:|
| [3.4.0](https://github.com/Enntity/sparkmodelbench/blob/033f3dcb7e21161c78c01c9caf0c7f9f17b0bc9a/leaderboard/runs/qwen4-35b-a3b-sparkles-v340-dgx-spark-tp1/CARD.md) | 8,940.66 | 8,685.12 | 3.773 | 0.022 |
| [3.6.0](https://github.com/Enntity/sparkmodelbench/blob/033f3dcb7e21161c78c01c9caf0c7f9f17b0bc9a/leaderboard/runs/qwen4-35b-a3b-sparkles-v360-dgx-spark-tp1/CARD.md) | 9,095.73 | 8,812.81 | 3.718 | 0.022 |

32,768토큰에서 처음 읽을 때의 처리량은 1.47% 늘었다. 두 버전 모두 세 번의 첫 요청은 캐시 0토큰, 세 번의 재요청은 32,767토큰 재사용으로 보고했다. KREW의 같은 입력과 비교할 때는 첫 요청만 사용한다.

| 동시 코드 요청 | 3.4.0 토큰/초 | 3.6.0 토큰/초 | 처리량 변화 | 첫 토큰 중앙값 (초) |
|---:|---:|---:|---:|---:|
| 1 | 141.44 | 143.09 | +1.17% | 0.132 → 0.116 |
| 2 | 194.79 | 210.64 | +8.14% | 0.151 → 0.128 |
| 4 | 294.45 | 303.58 | +3.10% | 0.184 → 0.163 |
| 8 | 372.50 | 395.66 | +6.22% | 0.238 → 0.214 |

8개 요청은 각 256토큰을 받도록 했다. 3회의 합산 처리량 범위는 370.86~376.19에서 391.16~403.31토큰/초가 됐다. 별도의 출력 검사에서 둘 다 15/15를 통과했고, 별도 과제에서 통과한 10/12개의 번호와 두 음의 로그 확률 값이 같았다. **생성 토큰열이 동일하다는 근거로 사용할 수 없다.** 예를 들어 길이를 고정하지 않은 코드 디코딩 평가에서는 생성량이 5,797개와 6,099개로 달랐다.

앞선 80건에서 3.4.0의 대표 표시만 해제하고 3.6.0 한 건을 더하면 새 공개 인덱스를 재현할 수 있다. 첫 요청과 재요청 136쌍 중 첫 요청 캐시가 세 번 모두 0인 것은 124쌍이다. 대표 17건을 고르는 규칙은 유지했다. 화면의 ‘새 기록 6건’은 최초의 75건과 비교한 개수다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES spark_followup.py
python3 -BES test_spark_update.py
# 위 명령으로 받은 bare 저장소에 새 커밋이 있다면 원자료까지 확인
python3 -BES spark_followup.py --repo "$BARE"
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

## 긴 프롬프트의 전문가 작업을 128행으로 넓힌 결과

**32,768토큰 입력의 HTTP 첫 응답은 BF16 6.943→6.843초(+1.47%), W3 6.779→6.637초(+2.17%)였다.** 괄호는 같은 6건의 시간 합으로 계산한 입력 처리량 변화다. HTTP에서 전체 24쌍 중 128행은 24쌍, 96행은 12쌍이 기존 64행보다 빨랐다.

| 정밀도 | 입력 토큰 | 측정 구간 | 64행 ms | 96행 ms | 128행 ms | 64→128 처리량 | 128행 우세 | 128행 입력 토큰/초 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| BF16 | 8,192 | GPU 입력 | 1,658.42 | 1,674.75 | 1,638.50 | +0.92% | 6/6 | 4,999.71 |
| BF16 | 8,192 | HTTP | 1,659.51 | 1,674.16 | 1,644.13 | +0.94% | 6/6 | 4,982.56 |
| BF16 | 32,768 | GPU 입력 | 6,936.48 | 6,955.40 | 6,828.35 | +1.52% | 6/6 | 4,798.81 |
| BF16 | 32,768 | HTTP | 6,943.35 | 6,971.07 | 6,842.53 | +1.47% | 6/6 | 4,788.87 |
| W3 | 8,192 | GPU 입력 | 1,526.82 | 1,497.50 | 1,487.67 | +2.57% | 6/6 | 5,506.61 |
| W3 | 8,192 | HTTP | 1,534.43 | 1,504.70 | 1,492.33 | +2.86% | 6/6 | 5,489.41 |
| W3 | 32,768 | GPU 입력 | 6,769.55 | 6,686.13 | 6,626.92 | +2.25% | 6/6 | 4,944.68 |
| W3 | 32,768 | HTTP | 6,779.16 | 6,699.95 | 6,637.12 | +2.17% | 6/6 | 4,937.08 |

[측정 소스](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/15253800dffb02102db7e5044de79d76d37905b0)와 [전체 기록](gb10-01/hf-token-rows/summary.json)에서 비교한 기준은 위 실험의 D다. 같은 QSA 타일, DeltaNet 순서와 양자화 설정에서 [CUDA Rust 전문가 투영](hf-prefill.md#한-번-푼-전문가-가중치를-몇-행까지-함께-쓸-수-있나)의 작업 크기만 바꿨다. 한 요청씩 KV 재사용 없이 보냈다. [W3 정순](gb10-01/hf-token-rows/0-w3.json)과 [BF16 정순](gb10-01/hf-token-rows/3-staged.json)에서는 64·96·128행, [BF16 역순](gb10-01/hf-token-rows/4-staged.json)과 [W3 역순](gb10-01/hf-token-rows/7-w3.json)에서는 작업 크기와 입력 순서를 뒤집었다. 시간과 토큰/초는 각각 6회의 중앙값이다. GPU 입력은 이미 기기에 올린 ID에서 시작하는 동기화된 벽시계다. HTTP는 로컬 클라이언트가 첫 텍스트를 받는 시점까지다.

| 정밀도 | 입력 토큰 | 전문가 64행 ms | 전문가 96행 ms | 전문가 128행 ms | 상향 64 → 128 ms | 하향 64 → 128 ms |
|---|---:|---:|---:|---:|---:|---:|
| BF16 | 8,192 | 424.76 | 442.78 | 407.41 | 229.44 → 217.83 | 134.17 → 127.91 |
| BF16 | 32,768 | 1,321.63 | 1,338.09 | 1,210.85 | 683.42 → 610.80 | 410.29 → 373.90 |
| W3 | 8,192 | 344.66 | 315.61 | 304.83 | 183.36 → 150.28 | 101.67 → 94.53 |
| W3 | 32,768 | 1,217.62 | 1,126.84 | 1,062.04 | 638.00 → 505.64 | 349.55 → 334.07 |

두 번째 표는 별도 검증 실행에서 CUDA 이벤트로 잰 40개 층 합계의 중앙값이다. 전문가 전체 시간은 정렬, 두 투영, 결과 결합을 포함한다. 각 경계에서 다시 계산한 중앙값이므로 열끼리 정확히 더해지지 않는다. W3의 상향에는 원래 토큰 위치를 구하는 작업도 들어간다. 이 구간의 단축분 전체가 첫 응답 시간으로 이어지지는 않는다.

각 가중치에서 6개 입력의 첫 토큰, 전체 어휘 FP32 로짓 1,489,920개와 캐시 1,398,386,880개 원소, 40개 층의 라우팅 해시가 64행 및 이전 실행과 같았다. 새 설정이 상향과 하향에 각각 40회 쓰였는지도 확인했다. 1회성 모델 준비, 길이별 최초 경로 검사, 해시 계산과 이벤트 계측은 첫 번째 표에서 제외했다. 전체 답변을 끝까지 디코딩하는 시간은 별도로 검증한다.

검산은 `python3 -BES docs/check_hf_token_rows.py --git`과 `python3 -BES docs/test_hf_token_rows.py`로 한다. 실제 실행은 위의 `check_hf_cold.py` 명령에서 파일명만 `check_hf_token_rows.py`로 바꾼다. `INPUTS`에 `hf-cold`의 기록도 있어야 한다.

## 첫 토큰까지 GPU에서 가장 오래 실행한 커널

32,768토큰을 128행씩 처리했을 때 희소 어텐션의 Q·K 내적, 소프트맥스와 V 누적은 BF16 1,277.94ms(19.16%), W3 1,317.13ms(20.11%)를 차지했다. 괄호는 프로파일러가 기록한 GPU 커널 시간 합에서의 비중이다. 128행과 64행의 차이를 볼 때는 같은 가중치에서 전문가 투영 두 개를 함께 비교한다.

| 정밀도 | 입력 토큰 | 전문가 64행 ms | 전문가 128행 ms | 절약 ms | QSA ms | DeltaNet 스캔 ms | 전체 합 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 8,192 | 279.13 | 254.27 | 24.86 | 109.49 | 126.25 | 1,560.12 |
| BF16 | 32,768 | 1,011.46 | 903.61 | 107.84 | 1,277.94 | 496.27 | 6,668.60 |
| W3 | 8,192 | 249.21 | 208.24 | 40.97 | 109.90 | 124.71 | 1,440.30 |
| W3 | 32,768 | 951.75 | 810.40 | 141.34 | 1,317.13 | 498.22 | 6,548.15 |

마지막 세 열은 128행 조건이다. 전문가에는 40층 상향 40회와 하향 40회, QSA에는 두 길이에서 각각 `attend_bands` 또는 `attend_pairs` 10회, 스캔에는 `delta_scan_heads` 30회만 세었다. 토큰 선택 마스크 생성, 입력 정렬 등 다른 커널은 전체 합에 포함한다. 다음은 32,768토큰에서 두 가중치가 공유하는 주요 커널이다.

| 128행 설정의 커널 | BF16 ms | 비중 | W3 ms | 비중 |
|---|---:|---:|---:|---:|
| `attend_pairs` | 1,277.94 | 19.16% | 1,317.13 | 20.11% |
| `residual_norm` | 613.86 | 9.21% | 622.09 | 9.50% |
| `delta_scan_heads` | 496.27 | 7.44% | 498.22 | 7.61% |
| `fused_delta_panels` | 438.31 | 6.57% | 433.33 | 6.62% |
| `prompt_mix32` | 300.50 | 4.51% | 308.89 | 4.72% |
| `prompt_heads` | 328.18 | 4.92% | 315.18 | 4.81% |

[측정한 코드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/b996b0d6909ad2936cac09a486fb878b6a474143/docs) · [상위 24개와 호출 수](gb10-01/hf-long-profile/summary.json)

W3는 64→128, BF16은 128→64 순서로 재생했다. 각 설정에서 같은 모델의 앞선 로짓, 캐시, 라우팅과 실행 경로를 먼저 검산했다. 프로파일러로 첫 토큰까지 두 번 측정하고 두 토큰 ID도 대조했다. 표는 CUDA 커널 시간 합의 산술평균이다. 여러 스트림의 실행이 겹칠 수 있고 호스트 대기와 계측 부담이 있어, 앞의 HTTP 지연에서 이 시간을 직접 빼거나 이 합을 토큰/초로 환산할 수 없다.

저장된 자료는 `python3 -BES docs/profile_hf_long.py --git`과 `python3 -BES docs/test_hf_long_profile.py`로 검산한다. 다시 측정하려면 위의 `check_hf_cold.py` 명령에서 파일명을 `profile_hf_long.py`로 바꾸고 `i`를 0과 3으로 한정한다. `INPUTS`에는 `hf-token-rows` 기록도 준비한다.

## 외부 구현에서 출력이 같다는 말의 범위

[공개 제출 기록](https://github.com/Enntity/sparkmodelbench/tree/a0ecc1c19817b3f444268a8fc01eaf3f0803851c/leaderboard/runs)과 배포자가 공개한 설정을 대조했다. 아래 입력 처리량은 32,768토큰에서 첫 응답까지 걸린 시간을 기준으로 한다. 서버, 요청 길이 제한, 양자화와 하드웨어 설정이 달라 순위를 매기지 않았다. KREW 이외의 구현은 공개 결과를 인용했다.

| 구현 | 입력 토큰/초 | 무엇과 대조했나 |
|---|---:|---|
| KREW BF16 128행 | 4,788.87 | 같은 무손실 BF16 64행 경로에서 첫 토큰, 로짓, 캐시, 라우팅 |
| KREW W3 128행 | 4,937.08 | 같은 W3 64행 경로에서 위의 네 항목 |
| [SparkQwen strict 0.9.3](https://github.com/Enntity/sparkmodelbench/blob/a0ecc1c19817b3f444268a8fc01eaf3f0803851c/leaderboard/runs/qwen4-35b-a3b-sparkqwen-strict-093/entry.json) | 5,257.11 | 공식 FP8 체크포인트와 BF16 KV를 쓴 제출. KREW와 비트 대조 없음 |
| [ALDRISE 8.1](https://github.com/Enntity/sparkmodelbench/blob/a0ecc1c19817b3f444268a8fc01eaf3f0803851c/leaderboard/runs/qwen4-35b-a3b-aldrise-v81/entry.json) | 15,662.90 | 배포자의 품질·검색·디코딩 검사. KREW와 비트 대조 없음 |

KREW W3와 비교하면 SparkQwen strict의 공개 수치는 1.06배, ALDRISE는 3.17배다. [ALDRISE의 설명](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121/blob/f9893504a4c2414986477fd3695422f895b598c6/README.md#L32)은 입력 처리 시 토큰당 전문가를 8개 선택하고, 생성 검증 시 사고 구간에서만 12개를 선택한다고 밝힌다. 공개 설정은 입력 처리의 전문가 가중치에 NVFP4를 사용하고, 다른 투영에는 FP8과 일부 NVFP4를 사용한다. KV는 FP8이다. KREW가 같은 속도를 내려면 W3의 첫 응답 지연을 약 6.64초에서 2.09초로 줄여야 한다. 지금의 약 68.5%에 해당하는 시간을 더 줄여야 하므로 한 단계의 투영 개선으로는 부족하다.

같은 GB10에서도 비트 검사 기준은 다르다.

- [Strata의 실험](https://github.com/Niko1221/Strata/issues/8751)은 GGUF `UD-Q4_K_XL`에서 전용 버퍼와 int8 타일 변경을 함께 적용했다. 한 번에 한 요청을 보낸 조건에서 32K 입력의 개선은 3.2%였고 15개 첫 로짓 벡터와 657개 생성 토큰이 일치했다. [고정 순서로 4개 요청을 다시 실행한 결과](https://github.com/Niko1221/Strata/issues/8751#issuecomment-7511539665)에서는 전용 버퍼를 쓰면 2건이 달라졌다. 타일만 바꾼 경우 384개 ID가 일치했고 단일 요청의 32K 개선은 2.1%였다. 이 수치는 Strata의 변경 전후 비교다.
- [Hyperflare FP8 C32의 기록](https://huggingface.co/deorbit/Qwen4-35B-A3B-FP8-FLARE-GB10-C32/blob/99431d5c0e17e449957f4a36e7384e9393c4eec7/README.md#L24)은 32개 동시 요청에서 합계 469 출력 토큰/초를 보고했다. 첫 표식은 31개만 맞았고 표식이 맞은 답변도 숫자를 틀릴 수 있었다. 응답 시작, 완성 답변의 정답, 모든 위치의 로짓 일치는 서로 다른 검사다.
- KREW의 128행은 긴 단일 요청의 프리필에 한정했다. [여러 요청을 함께 처리한 실험](community.md)과 적용 경로가 다르다. 단일 요청의 일치 여부로 여러 요청을 섞어 처리할 때까지 동등성이 유지된다고 판단하지 않는다.

## 동시 8요청에서 바뀐 비교 기준

[82건의 입력 길이와 동시 요청 수를 바꿔 비교](gb10-01/spark-82/compare.html) · [추가한 측정값](gb10-01/spark-82/alssndr0.json) · [비교 계산](gb10-01/spark-82/summary.json) · [집계 코드](../../kernels/gb10-qwen4-lowbit/spark_vllm.py)

**동시 요청이 늘면 가장 빠른 설정이 달라졌다.** 공개 기록 82건 중 DGX Spark 한 대, 공통 프로토콜, 패키지별 대표 실행, 세 라운드의 원시 시간, 생성 검사 15개 통과를 모두 충족한 설정은 18개다. [추가된 Alssndr0 vLLM 실행](https://github.com/Enntity/sparkmodelbench/blob/553efb6311599680b8360e5da9fa9331cb9fd1b4/leaderboard/runs/qwen4-35b-a3b-alssndr0-vllm-5f0f086/CARD.md)은 동시 8개에서 합산 **482.22토큰/초**로 이 집단에서 첫째였다. 같은 구현이 1개에서는 6위였다. 과거 버전과 두 대를 연결한 설정도 비교 화면에서 따로 찾을 수 있다.

| 동시 요청 | Alssndr0 합산 토큰/초 | 세 라운드 범위 | 순위 | 첫 토큰 초 | 공통 조건에서 가장 빨랐던 설정 | 토큰/초 |
|---:|---:|---:|---:|---:|---|---:|
| 1 | 145.267 | 139.116~154.741 | 6/18 | 0.112 | [ALDRISE 8.1](https://github.com/Enntity/sparkmodelbench/blob/553efb6311599680b8360e5da9fa9331cb9fd1b4/leaderboard/runs/qwen4-35b-a3b-aldrise-v81/CARD.md) | 181.263 |
| 2 | 223.085 | 218.062~237.017 | 3/18 | 0.135 | [Lex4 MMA21](https://github.com/Enntity/sparkmodelbench/blob/553efb6311599680b8360e5da9fa9331cb9fd1b4/leaderboard/runs/qwen4-35b-a3b-lex4-v3-mma21/CARD.md) | 226.680 |
| 4 | 308.523 | 287.767~345.315 | 2/18 | 0.184 | [Flux 1.3.3](https://github.com/Enntity/sparkmodelbench/blob/553efb6311599680b8360e5da9fa9331cb9fd1b4/leaderboard/runs/qwen4-35b-a3b-theapathy-flux-v133/CARD.md) | 316.033 |
| 8 | 482.223 | 460.269~509.485 | 1/18 | 0.298 | [Alssndr0 5f0f086](https://github.com/Enntity/sparkmodelbench/blob/553efb6311599680b8360e5da9fa9331cb9fd1b4/leaderboard/runs/qwen4-35b-a3b-alssndr0-vllm-5f0f086/entry.json) | 482.223 |

- [세 라운드 원자료](https://github.com/Enntity/sparkmodelbench/blob/553efb6311599680b8360e5da9fa9331cb9fd1b4/leaderboard/runs/qwen4-35b-a3b-alssndr0-vllm-5f0f086/concurrency.json)에서 매 요청이 출력한 256토큰을 모두 더해 라운드 전체 시간으로 나누고 세 값의 중앙값을 썼다. 8개일 때 2,048토큰을 4.020초, 4.450초, 4.247초에 각각 받았다. [Flux의 472.372토큰/초](https://github.com/Enntity/sparkmodelbench/blob/553efb6311599680b8360e5da9fa9331cb9fd1b4/leaderboard/runs/qwen4-35b-a3b-theapathy-flux-v133/concurrency.json)와 비교하면 중앙값은 2.09% 높지만 두 구현의 관측 범위가 겹친다. 공통 프로토콜의 입력 길이는 두 설정 모두 45개가 순서대로 같았다.
- [별도의 과제](https://github.com/Enntity/sparkmodelbench/blob/553efb6311599680b8360e5da9fa9331cb9fd1b4/leaderboard/runs/qwen4-35b-a3b-alssndr0-vllm-5f0f086/result.json)는 Alssndr0가 9/12, [Flux](https://github.com/Enntity/sparkmodelbench/blob/553efb6311599680b8360e5da9fa9331cb9fd1b4/leaderboard/runs/qwen4-35b-a3b-theapathy-flux-v133/result.json)가 11/12였다. 짧은 자료의 평균 음의 로그 가능도(NLL)는 각각 1.320239와 1.320063, 긴 자료는 0.610116과 0.620538이었다. 이 검사나 생성 검사 15개의 통과만으로 BF16과 토큰·로짓·캐시가 일치한다고 볼 수 없다.
- 첫 요청에서 캐시 재사용량이 세 번 모두 0인 15개 중 Alssndr0의 입력 처리량은 8,192토큰에서 7,844.25토큰/초, 32,768토큰에서 7,967.85토큰/초로 둘 다 7위였다. [32,768토큰 첫 응답](https://github.com/Enntity/sparkmodelbench/blob/553efb6311599680b8360e5da9fa9331cb9fd1b4/leaderboard/runs/qwen4-35b-a3b-alssndr0-vllm-5f0f086/prefill-32768.json)은 **4.113초**였다. 재요청의 0.130초는 32,256토큰이 캐시에 있었다. [우리 GB10에서 같은 공개 입력을 새로 처리](value-panels.md#같은-공개-입력으로-측정한-첫-응답-속도)한 HTTP 첫 응답은 무손실 BF16 6.463초, W3 6.217초였다. 정밀도와 서버 설정, 집계 방식이 다르다.
- [실행 환경](https://github.com/Enntity/sparkmodelbench/blob/553efb6311599680b8360e5da9fa9331cb9fd1b4/leaderboard/runs/qwen4-35b-a3b-alssndr0-vllm-5f0f086/result.json)은 라우팅 전문가 NVFP4, 일부 선형층과 어휘 출력 INT8, KV 캐시 NVFP4, 동적 DFlash2다. [이전 Alssndr0 실행](https://github.com/Enntity/sparkmodelbench/blob/553efb6311599680b8360e5da9fa9331cb9fd1b4/leaderboard/runs/qwen4-35b-a3b-alssndr0-vllm/result.json)은 비교 ID가 달라 순위에 넣지 않았다. 같은 패키지의 대표 표시만 교체하고, 기존 81건의 측정값을 그대로 보존했다. 이 자료로 특정 저비트 형식이나 초안 모델 한 가지의 기여도를 추정할 수 없다.

[앞 절](#재현과-검증)의 저장소를 업데이트하면 로컬에 저장된 수치와 원 자료를 직접 대조할 수 있다. 외부 구현이나 모델을 실행하지 않는다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES spark_vllm.py
python3 -BES test_spark_vllm.py
# 선택 사항. 앞 절의 bare 저장소가 있을 때만 실행한다.
git --git-dir="$BARE" fetch --no-tags origin 553efb6311599680b8360e5da9fa9331cb9fd1b4
python3 -BES spark_vllm.py --repo "$BARE"
```
