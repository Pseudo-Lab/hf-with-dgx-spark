# GB10 한 대에서 Qwen 4 서버를 비교할 때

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
