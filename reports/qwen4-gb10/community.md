# 한 대의 GB10에서 비교한 Qwen 4의 속도와 품질

[측정표](gb10-01/community/summary.csv) · [반복별 범위와 채점](gb10-01/community/summary.json) · [파일과 실제 가중치 비트 수](gb10-01/community/footprint.json) · [외부 구현 재현](../../kernels/gb10-qwen4-lowbit/COMMUNITY.md) · [KREW 실험](lowbit.md)

**같은 GB10에서 일반 생성 속도와 원본 출력의 일치 여부를 따로 측정했다.** 원본 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)의 비트 보존을 확인한 경로는 KREW의 `lossless-plus`다. 압축률을 더 올린 후보들은 속도가 높아도 품질 손실이 있다. 공개 모델과 겨룰 때는 가장 빠른 작업 종류, 동시 요청 처리량, 한 요청의 디코딩 속도를 구분했다.

## 짧은 질문과 긴 코드에서 일반 생성

한 대의 NVIDIA GB10, 드라이버 580.196.07에서 40개 디코더 층을 모두 실행했다. 모든 행에 같은 정수 ID를 넣었다. 생각 모드 해제, greedy, 배치 1, 초안 없음, 매번 새 문맥에서 128토큰을 생성한 세 번의 중앙값이다. 아래 두 속도는 초당 토큰 수다. 디코딩 시간은 첫 토큰을 제외한다. 호출 전체는 첫 토큰과 동기화, 서버 사용 시 루프백 HTTP 왕복까지 포함한다.

| 구현과 가중치 | 텍스트 실효 비트 | 49 입력 디코딩 | 847 입력 디코딩 | 49 입력 호출 전체 | 847 입력 호출 전체 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Transformers 원본](gb10-01/lowbit/reference.json) | 16.000 | 12.68 | 12.45 | 12.48 | 11.51 |
| [KREW 무손실](gb10-01/lowbit/lossless-plus.json) | 12.376 | 30.33 | 29.95 | 29.36 | 26.53 |
| [KREW balanced](gb10-01/lowbit/balanced.json) | 3.903 | 27.32 | 27.33 | 26.93 | 25.20 |
| [KREW extended](gb10-01/lowbit/extended.json) | 3.868 | 54.72 | 54.15 | 52.64 | 45.82 |
| [KREW compact-fast](gb10-01/lowbit/compact-fast.json) | 3.486 | 55.45 | 54.65 | 53.37 | 46.06 |
| [llama.cpp Q2_K](gb10-01/community/gguf-q2.json) | 4.014 | 51.58 | 51.39 | 49.81 | 44.01 |
| [llama.cpp Q4_K_M](gb10-01/community/gguf-q4.json) | 4.739 | 48.62 | 48.03 | 46.91 | 41.32 |

`compact-fast`의 49토큰 입력 디코딩은 공개 Q4_K_M보다 14.0%, Q2_K보다 7.5% 빨랐다. 847토큰에서는 각각 13.8%, 6.3%였다. 모델별로 생성한 내용이 달라 다른 전문가를 선택할 수 있다. 런타임과 정밀도, 메모리 배치가 모두 달라 이 차이를 커널 하나의 가속률로 해석할 수 없다.

### 이름의 비트 수와 실제 비용

비교 분모는 동일한 텍스트 파라미터 55,518,065,792개다. KREW의 전체 모델 수치에서 시각 모듈 446,571,248개와 정수 버퍼 35개를 제외했다. GGUF는 샤드의 텐서별 바이트를 합산했다. 표에는 모델 가중치와 압축 메타데이터가 들어간다. 파일 헤더, 초안 모델, 실행 버퍼, KV 캐시와 CUDA 그래프는 별도 비용이다. 실제 실행 메모리는 [전체 모델 보고서](lowbit.md#저장-크기와-실행-메모리)에서 확인할 수 있다.

- [ggml-org 원본 파일](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06)의 `Q2_K`는 전문가 게이트와 업 투영이 Q2_K, 다운 투영은 Q4_K, n-gram 표는 IQ4_NL, 출력 헤드는 Q8_0이다. 텐서 총량은 27.85 GB다. 파일의 중요도 행렬 메타데이터에는 `Qwen4-35B-A3B-calibration-v6.txt`, 80개 항목과 544개 청크가 기록돼 있다.
- `Q4_K_M`은 32.89 GB다. 첫 샤드에서 같은 메타데이터를 찾지 못했다. 제작 시 캘리브레이션 사용 여부는 미확인이다.
- KREW 저비트 세 후보는 예제 입력과 활성값 없이 가중치 자체 통계만 사용했다. 텍스트 가중치는 `compact-fast` 24.19 GB, `extended` 26.84 GB, `balanced` 27.08 GB다. 시각 모듈을 포함한 전체 모델 기준은 각각 3.586, 3.964, 3.999비트다.

## 같은 정답과 같은 정수 토큰열에서 본 차이

| 경로 | KMMLU 첫 토큰 /250 | 생성한 답 /250 | JSON /32 | PPL ↓ | 원본 최상위 토큰 일치 | 평균 KL ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 원본과 무손실 | 147 | 151 | 21 | 7.543 | 100% | 0 |
| KREW balanced | 128 | 136 | 12 | 7.707 | 85.14% | 0.203 |
| KREW extended | 74 | 134 | 19 | 8.131 | 82.35% | 0.264 |
| KREW compact-fast | 86 | 130 | 17 | 8.239 | 80.59% | 0.323 |
| [llama.cpp Q2_K](gb10-01/community/q2-ppl.json) | 103 | 132 | 12 | 7.920 | 82.40% | 0.265 |
| [llama.cpp Q4_K_M](gb10-01/community/q4-ppl.json) | 126 | 144 | 19 | 7.577 | 90.50% | 0.084 |

**Q4_K_M의 정답 수가 KREW 저비트 세 후보보다 높았다.** Q4_K_M에서 맞힌 한국어 문제 중 `compact-fast`가 놓친 문항이 23개였고 반대로 맞힌 문항이 9개였다. Q2_K와 `compact-fast`의 순차이는 2개지만, 서로 다른 쪽에서만 맞힌 문항은 각각 22개와 20개다. 이 고정 세트에서 같은 정답 수에 근접해도 개별 답이 같다고 볼 수 없다.

[한국어 5과목](https://huggingface.co/datasets/HAERAE-HUB/KMMLU/tree/d61b3f19e552c576bf5960dd24289763edc36a88)은 32토큰 이내 첫 줄에 적힌 선택지를 [동일하게 채점](../../kernels/gb10-qwen4-lowbit/grading.py)했다. JSON은 48토큰 이내에 완결된 정확한 배열만 인정했다. PPL과 최상위 일치율은 [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)의 같은 정수 ID와 같은 블록 경계에서 297,047개 위치를 비교했다. KL은 1,280개 위치에서 전체 어휘에 대해 원본에서 후보 방향으로 계산했다. [GGUF 로짓 어댑터](../../kernels/gb10-qwen4-lowbit/teacher.cpp)는 샘플링 없이 위치별 FP32 로짓을 꺼낸다. GGUF와의 차이에는 런타임 및 반올림 방식의 영향도 포함된다.

두 입력에서 GGUF Q4_K_M의 처음 25개와 16개 생성 ID는 원본과 같았다. Q2_K는 모두 첫 한 개만 같았다. 같은 모델끼리 세 번씩 실행한 결과는 각 입력에서 반복 간 동일했다. 다른 요청의 접두사를 재사용하지 않았다.

## 공개 문항으로 시험한 단일 요청

[GPUwerk 공개 코드](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/bench.py.txt)에서 코드 4개, 산문 4개, JSON 2개와 추론 2개만 읽어 고정한 요청 식별자를 붙였다. 기본 생각 모드로 문항당 두 차례, 각 512토큰까지 측정했다. 두 GGUF와 KREW의 두 경로에서 24건 모두 토큰화된 입력까지 일치했다. 각 실행에서 24건 모두 출력 한도에 도달했다. 이 시험에서는 완성된 답의 품질을 측정하지 않았다.

| 같은 장비, 생각 모드 | 첫 응답 중앙값 (ms) | 디코딩 중앙값 (토큰/초) | 전체 출력 합 / 전체 시간 합 (토큰/초) |
| --- | ---: | ---: | ---: |
| [KREW 무손실](gb10-01/community/public-lossless-plus.json) | 200.6 | 30.11 | 29.81 |
| [KREW compact-fast](gb10-01/community/public-compact-fast.json) | 120.3 | 54.69 | 53.96 |
| llama.cpp Q2_K | 171.3 | 52.52 | 51.57 |
| llama.cpp Q4_K_M | 180.2 | 49.49 | 48.66 |

각 질문의 두 요청에서 디코딩 속도 비율을 구해 기하평균했다. 12개 질문 각각에서 `compact-fast`가 Q4_K_M보다 빨랐고 질문별 비율의 중앙값은 1.102배였다. KREW는 프로세스 안에서 CPU가 첫 토큰을 받은 시각, llama.cpp는 로컬 HTTP 스트림에서 텍스트를 처음 받은 시각을 기준으로 삼는다. 시작 지연에는 전송과 텍스트 변환의 차이가 포함된다. 이 네 경로는 모두 초안 없는 생성이다.

## 다른 장비에서 발표된 결과를 읽는 방법

아래는 각 제작자가 공개한 수치다. 위 두 입력을 사용한 측정과 섞어 순위를 매기지 않았다.

| 출처 | 단일 GB10에서 보고한 생성 속도 | 수치를 읽을 때 고려할 조건 |
| --- | --- | --- |
| [GPUwerk](https://gpuwerk.com/blog/qwen4-35b-a3b-dgx-spark/) | Q4_K_M 54.6, MTP 3 사용 시 64.4 | 한 요청, 생각 모드, 영어 12문항, 최대 512토큰 |
| [NVIDIA 포럼의 vLLM 측정](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-single-spark-native-vllm-nvfp4-c1-60-4-71-5-101-5-tps-base-mtp-dflash/391496) | NVFP4 일반 60.4, MTP 71.5, DFlash 101.5 | 별도 압축본과 런타임 설정 |
| [sxuff](https://github.com/sxuff/qwen4-35b-a3b-single-spark) | NVFP4와 DFlash2 조합 99.64 | 프롬프트 4개 각각의 중앙값을 평균 |
| [Hibana 기반 실험](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-at-149-tok-s-on-one-dgx-spark-new-fast-mode-hibana-3-bit-experts/391396) | 에이전트 대화 149 | GPTQ 3비트 전문가와 DFlash2를 사용한 빠른 모드 |
| [ZOFAR-LAB](https://huggingface.co/ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4) | 일반 62.1, DFlash2 사용 시 코드 181.5~183.1, 수학 233.1~253.4 | 캘리브레이션한 K4, FP8 KV, 2,200 MHz 제한. 수학의 한 번당 처리 길이가 코드보다 길다. |

여러 사용자 처리량은 단일 사용자의 응답 속도와 다른 지표다. 예를 들어 [동시 요청 10개에서 353.6토큰/초를 기록한 vLLM 실험](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-on-one-dgx-spark-354-tok-s-at-c10-106-tok-s-100k-with-anti-loop-sampling-on-stock-vllm-image-dflash2-rust-frontend/391684)은 단일 요청에서 약 96토큰/초를 보고했다. 초안을 채택하며 원본과 동일하다고 말할 때는 어떤 가중치, 샘플링 규칙과 실행 경로를 기준으로 삼았는지도 확인해야 한다.

## 재현 범위

[고정한 llama.cpp](https://github.com/ggml-org/llama.cpp/tree/84bfd4ac407f18f337ba0ec67afac53b8b383d81)는 SM 12.1, Flash Attention 활성, 모든 레이어 GPU 오프로드 요청, 단일 슬롯, 문맥 한도 8,192와 배치·마이크로배치 2,048을 사용했다. [원본 비교](lowbit.md)는 전용 커널에서 검증한 2,048 캐시 위치 안으로 제한했다. 모든 고정 길이 요청은 이 두 한도 안에 있다. 각 엔진에서 모델 로드와 예열 시간을 제외했고, GPU 클록을 고정하지 않았다. 세 번의 짧은 반복은 같은 장비의 실행 변동을 기술하는 용도다.
