# 한 대의 GB10에서 비교한 Qwen 4의 속도와 품질

[공개 서버 기록 80건에서 긴 입력과 코드 생성 비교하기](spark-panel.md#긴-입력-처리와-코드-생성의-비교-기준) · [비교 화면](gb10-01/spark-update/compare.html)

[8건의 입력 투영과 상태 갱신을 공유했을 때 첫 응답과 두 번째 이벤트의 지연](#요청-8건의-투영과-상태-갱신을-한-번에-처리하면)

[TensorFold의 산문·코드·추론 질문을 같은 길이로 재현](#tensorfold의-세-요청을-같은-길이로-실행한-결과)한 단일 HTTP 요청에서 무손실 MTP7은 첫 응답 포함 68.82토큰/초를 기록했다.

[Swift Qwen4가 푼 Python 164문항 재채점과 생성 속도](humaneval.md)

[같은 450문항으로 비교한 KREW, Bloomery, qwengine 등 18개 설정](bloomery.md) · [설정 두 개의 속도와 정답을 대조하는 오프라인 화면](compare.html)

[Dell GB10의 vLLM FP8 350건과 KREW HTTP 284건의 속도·대기시간](#요청이-늘-때-합산-속도와-대기시간) · [공개 3비트 파일의 크기와 KREW의 가중치 예산](file-budgets.md) · [GPUwerk의 동시 요청 2,160건](gpuwerk.md) · [Haki0x TensorFold FP8의 공개 240개 묶음 검산](context.md) · [같은 GB10에서의 통합 비교](matchup.md) · [GSQ-RCO 세 버전과 W3](gsq.md) · [새 검증 경로](stream.md) · [측정표](gb10-01/community/summary.csv) · [반복별 범위와 채점](gb10-01/community/summary.json) · [파일과 실제 가중치 비트 수](gb10-01/community/footprint.json) · [외부 구현 재현](../../kernels/gb10-qwen4-lowbit/COMMUNITY.md) · [KREW 실험](lowbit.md)

**같은 GB10에서 일반 생성 속도와 원본 출력의 일치 여부를 따로 측정했다.** 원본 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)의 비트 보존을 확인한 경로는 KREW의 `lossless-plus`다. 압축률을 더 올린 후보들은 속도가 높아도 품질 손실이 있다. 공개 모델과 겨룰 때는 가장 빠른 작업 종류, 동시 요청 처리량, 한 요청의 디코딩 속도를 구분했다.

[LocalAI가 공개한 GB10 실행 24개 재집계](localai.md)에는 512~16,384토큰의 입력, 두 버전의 응답 해시와 캐시 사용 여부를 담았다. 독립 실행과 상태 재사용을 구분했다. [같은 입력으로 KREW와 비교](localai.md#같은-입력을-gb10에서-직접-처리한-결과)하면 동시 요청 8개에서 공개 개발판 147.63토큰/초, BF16 무손실 111.74토큰/초, W3 191.05토큰/초였다.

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

## 같은 Q4_K_M에 초안을 붙인 결과

llama.cpp의 본체 세 파일을 그대로 두고 초안만 바꿨다. MTP의 최대 길이는 3, 최소 확률은 0.3이다. 일반 MTP는 Q8_0 파일을 사용했다. 경량형은 그 파일의 **출력 행렬만 Q2_K로 재양자화**했다. DFlash2는 별도의 Q8_0 파일과 최대 길이 7, 최소 확률 0을 사용했다. 추가 크기는 초안 파일의 십진 GB다.

| 같은 본체, 한 요청 | 추가 GB | 짧은 질문 디코딩 | 코드 디코딩 | 공개 24건 첫 응답 (ms) | 공개 디코딩 | 공개 전체 | 더 빠른 질문 / 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [초안 없음](gb10-01/community/gguf-q4.json) | 0.000 | 48.62 | 48.03 | 180.2 | 49.49 | 48.66 | 기준 |
| [MTP 3](gb10-01/community/gguf-mtp.json) | 2.007 | 70.82 | 66.89 | 205.4 | 66.98 | 65.76 | 12 |
| [MTP 3, 초안 출력층 Q2_K](gb10-01/community/gguf-head.json) | 1.633 | 86.76 | 77.08 | 205.0 | 79.90 | 74.94 | 12 |
| [DFlash2 7](gb10-01/community/gguf-dflash.json) | 0.431 | 49.78 | 55.52 | 201.8 | 55.32 | 58.39 | 12 |

속도 단위는 토큰/초다. 공개 디코딩은 24건 중앙값이고 공개 전체는 첫 응답을 포함해 전체 출력 수를 총 호출 시간으로 나눴다. 마지막 열은 초안 없는 Q4_K_M 대비 디코딩 배율의 기하평균이 1을 넘은 질문 수다. 한 질문의 두 요청을 묶었다. 초안 출력층을 줄인 MTP의 질문별 배율 중앙값은 1.57배였다.

| 초안 | 채택 / 제안, 짧은 질문 | 채택 / 제안, 코드 | 본체와 ID가 같은 고정 길이 출력 / 6 | 한국어 출력 일치 / 250 | 한국어 정답 / 250 | JSON 출력 일치 / 32 | JSON 정답 / 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MTP 3 | 234 / 423 | 228 / 417 | 0 | 216 | 145 | 25 | 20 |
| MTP 3, 초안 출력층 Q2_K | 239 / 392 | 224 / 422 | 0 | 214 | 145 | 25 | 20 |
| DFlash2 7 | 171 / 1428 | 195 / 1269 | 0 | 216 | 145 | 28 | 19 |

- 한국어는 최대 32토큰 답변의 첫 줄을 채점했다. 초안 없는 Q4_K_M의 정답은 144개다. 세 방식 모두 틀린 답 하나를 맞혔고 기존 정답을 잃지 않았다. 첫 토큰만 채점하면 넷 모두 126개다. JSON은 원래 19개였다. MTP 두 방식은 각각 2개를 고치고 1개를 잃었고 DFlash2는 1개씩 바뀌었다. 이 정도 변화로 일반적인 품질 향상을 주장하기 어렵다.
- 128토큰 고정 길이에서는 **초안 없는 Q4_K_M과 완전히 같은 출력이 세 방식 모두 없었다**. 일반 MTP의 최초 차이는 짧은 질문의 93번째, 코드의 60번째 토큰이었다. 경량 MTP는 같은 설정으로 반복한 세 번의 토큰열도 두 입력 모두 일정하지 않았다. 일반 MTP와 DFlash2는 각각의 설정 안에서 같은 출력을 반복했다.
- 채택 수는 고정 길이 3회에 대해 서버가 기록한 합이다. DFlash2는 이 조건에서 제안 2,697개 중 366개만 채택했다. 초안 가중치 외에도 검증 배치, 캐시 갱신, 반올림과 토큰 선택 경로가 달라질 수 있다. 출력 차이를 특정 연산의 탓으로 단정할 자료는 없다. 다른 엔진의 DFlash2 속도로 일반화할 수도 없다.

## 같은 장비에서 실행한 NVFP4와 3비트 전문가

**가장 높은 전체 처리량은 Hibana fast W3의 초당 164.32토큰이었다.** 이 설정은 별도 GPTQ 전문가와 라우팅 예산, 초안 어휘 제한, n-gram, DFlash2를 함께 사용한다. 공개된 사전 양자화 가중치를 사용했으며 KREW의 캘리브레이션 없는 압축 실험과 구분했다. 전체 디코더를 실행하더라도 원본 가중치와 계산 경로가 다르다. [가중치 리비전과 바이트 수](matchup.md#nvfp4와-w3-파일이-담고-있는-비트-수)도 비교했다.

| 엔진과 설정 | 첫 토큰 중앙값 (ms) | 디코딩 중앙값 (토큰/초) | 전체 (토큰/초) | 한국어 / 250 | JSON / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Hibana NVFP4](gb10-01/community/hibana-0.json) | 92.39 | 29.42 | 29.27 | 136 | 19 |
| [Hibana NVFP4와 DFlash2](gb10-01/community/hibana-7.json) | 85.87 | 57.95 | 63.30 | 137 | 18 |
| [Hibana fast W3](gb10-01/community/hibana-fast-12.json) | 66.29 | 157.99 | 164.32 | 130 | 15 |
| [vLLM NVFP4](gb10-01/community/vllm-0.json) | 77.11 | 32.77 | 32.67 | 144 | 23 |
| [vLLM NVFP4와 DFlash2](gb10-01/community/vllm-7.json) | 113.20 | 55.65 | 59.86 | 151 | 20 |

위 속도는 같은 GPUwerk 24요청이다. 다섯 경로 모두 요청마다 512토큰을 출력했다. 전체 처리량은 첫 토큰까지 포함해 12,288을 24회 호출 시간의 합으로 나눈 값이다. 요청별 디코딩 중앙값과 집계 방식이 달라 어느 쪽도 더 클 수 있다. [KREW의 무손실 CUDA Rust 교차 실험](rust.md#초안-검색만-바꾼-전체-모델-비교)은 같은 입력을 네 번씩 돌려 첫 토큰 포함 61.10토큰/초를 얻었다. 후속 실험이므로 통합표의 초기 KREW 실행과 따로 표시했다.

### 초안을 켜도 같은 답이 나왔는가

두 런타임에서 각자의 NVFP4 대상에 일곱 후보를 제안했다. 같은 요청끼리 출력 길이, 토큰 ID 해시와 종료 사유가 모두 일치한 것은 **두 엔진 모두 0/24**였다. 별도로 128토큰을 고정 생성한 여섯 번의 비교에서도 전부 달랐다. Hibana의 `exact`는 런타임 옵션의 이름이다. 이 결과만으로 DFlash2의 수학적 성질이나 개별 커널의 반올림 하나를 원인으로 특정할 수 없다. 특히 vLLM은 초안이 없어도 동일한 입력을 세 번 반복했을 때 고정 길이 두 문항 모두 생성 결과가 달랐다.

| 엔진 | 과제 | 생성 ID가 같은 문항 | 정답 → 오답 | 오답 → 정답 | 양측 정확 McNemar p |
| --- | --- | ---: | ---: | ---: | ---: |
| Hibana | 한국어 | 190/250 | 1 | 2 | 1.000 |
| Hibana | JSON | 24/32 | 2 | 1 | 1.000 |
| vLLM | 한국어 | 181/250 | 5 | 12 | 0.143 |
| vLLM | JSON | 22/32 | 4 | 1 | 0.375 |

한국어는 첫 줄의 선택지, JSON은 구조와 내용을 채점했다. 생성 문자열이 바뀌어도 채점 결과는 같을 수 있다. 관찰된 네 비교 모두 이 표본으로 개선이나 저하를 확정하기 어렵다. 품질 동등성을 입증한 것도 아니다. 원문과 정답을 다시 읽어 다섯 설정의 1,410개 출력을 [재채점](../../kernels/gb10-qwen4-lowbit/regrade.py)했다. [집계 JSON](gb10-01/community/summary.json)의 `vs_no_draft`에서 전환 수와 ID 일치를 확인할 수 있다.

### 시간 검산

[오프라인 실행기](../../kernels/gb10-qwen4-lowbit/engines.py)는 전체 호출을 `perf_counter_ns`로 잰다. 고정한 vLLM 컨테이너의 `v1/metrics/stats.py`는 앞단의 `time.time()`으로 첫 토큰 지연을, 엔진 내부의 단조 시계로 첫 토큰부터 마지막 토큰까지를 잰다. 두 구간의 경계가 일치하지 않아 합산 시 일부가 겹칠 수 있다. 원본 수치를 보정하지 않았다.

공개 24회와 짧은 별도 시험 6회에서 두 구간의 합이 호출 시간보다 1µs 넘게 긴 경우는 vLLM 기본 19/30건, DFlash2 11/30건이었다. 최대 초과는 각각 1.1125ms 미만, 0.9114ms 미만이었다. [검사기](../../kernels/gb10-qwen4-lowbit/quick_suite.py)는 관찰 후 이 두 구성에만 합산 초과를 2ms까지 허용한다. 개별 구간은 전체 이하여야 한다. 단일 시계로 잰 호출 전체 시간에는 이 한도를 적용하거나 더하지 않는다.

## veloGB10의 초안과 출력 문자열

[공식 v0.8.6](https://github.com/sf-stav/veloGB10/releases/tag/v0.8.6) 실행 파일로 다섯 설정을 직접 측정했다. [입력·가중치·서버 옵션](../../kernels/gb10-qwen4-lowbit/VELO.md) · [집계와 정오 변화](gb10-01/velo/summary.json) · [고정 길이와 짧은 시험](gb10-01/velo/summary.csv)

**같은 veloGB10에서 원본 가중치에 DWarp를 붙이면** 공개 요청의 전체 처리량이 **22.76 → 39.21토큰/초**로 1.72배가 됐다. 세 BF16 설정은 공개 24건의 스트림 문자열 조각과 별도 282건의 완성 문자열이 모두 같았다. 각 응답의 길이와 종료 사유도 일치했다. 다음 표의 ‘같은 답’은 초안을 끈 veloGB10 BF16과의 문자열 비교다. 한국어와 JSON 채점에는 스트리밍을 끄고 받은 응답을 썼다.

| 목표 가중치와 초안 | 텍스트 실효 비트 | 디코딩 중앙값 | 첫 토큰 포함 전체 | 같은 스트림 /24 | 같은 답 /282 | 한국어 /250 | JSON /32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [BF16](gb10-01/velo/bf16.json) | 16.000 | 22.93 | 22.76 | 24 | 282 | 153 | 20 |
| [BF16 · MTP](gb10-01/velo/bf16-mtp.json) | 16.000 | 30.40 | 31.45 | 24 | 282 | 153 | 20 |
| [BF16 · DWarp](gb10-01/velo/bf16-warp.json) | 16.000 | 37.09 | 39.21 | 24 | 282 | 153 | 20 |
| [VeloQ1 3.35 · DWarp](gb10-01/velo/v335-warp.json) | 4.441 | 84.47 | 89.25 | 0 | 160 | 142 | 17 |
| [VeloQ1 2.26 · DWarp](gb10-01/velo/v226-warp.json) | 3.659 | 103.44 | 101.39 | 0 | 130 | 146 | 18 |

속도 단위는 토큰/초다. 공개 12문항에 태그 두 개씩, 각 요청에서 512토큰을 생성했다. 디코딩은 요청별 속도의 중앙값이고 전체 처리량은 12,288토큰을 첫 토큰을 포함한 시간의 합으로 나눈 값이다. 두 요약의 집계 방식이 다르다. [실효 비트 계산](matchup.md#velogb10의-저장-형식)에는 전문가 외 텍스트 가중치도 포함한다. 2.26과 3.35는 캐시 정밀도까지 바뀐다. 속도 차이를 전문가 비트 수 하나로 설명할 수 없다.

**원본 Transformers와 비교하면** veloGB10 BF16의 한국어 오답 12개가 정답으로, 정답 10개가 오답으로 바뀌었다. 2.26에서는 각각 21개와 26개가 바뀌었다. 합계만으로 답변 유지 여부를 판단하기 어렵다. JSON도 각각 2개 개선·3개 악화, 3개 개선·6개 악화였다. 이 표본으로 양자화 수준 사이의 일반적인 품질 순위를 결정할 수 없다.

서버가 출력 ID 대신 디코딩한 조각을 보낸다. 원본과 같은 입력 ID를 사용해도 조각이 일치하는 것만으로 ID나 로짓의 비트 일치를 보일 수 없다. 예를 들어 짧은 한국어 질문에서 veloGB10 BF16의 128토큰 스트림에 대체 문자 U+FFFD가 18번 나타났지만 한 번에 받은 답에는 없었다. 후자를 원본 Transformers의 전체 문자열과 대조하면 처음 51문자만 같았다. 따라서 여기서는 원본 파일을 읽은 경우에도 원본 출력 동등성을 주장하지 않는다.

## 다른 장비에서 발표된 결과를 읽는 방법

[STBLarge의 BF16 경로를 같은 24개 입력과 450문항에 적용](stbl.md)했다. 자동 MTP를 켜면 450개 응답을 그대로 유지하면서 분당 정답은 21.22개에서 36.81개로 늘었다. 종료까지 두 토큰인 179건은 모두 기본 모드가 빨랐다.

[BiltIQ가 GB10에서 공개한 수학·주문 56문항의 비교 조건](biltiq.md)에는 모델 리비전 차이와 외부 기록의 채점 기준을 정리했다.

아래는 각 제작자가 공개한 수치다. 위 두 입력을 사용한 측정과 섞어 순위를 매기지 않았다.

| 출처 | 단일 GB10에서 보고한 생성 속도 | 수치를 읽을 때 고려할 조건 |
| --- | --- | --- |
| [GPUwerk](https://gpuwerk.com/blog/qwen4-35b-a3b-dgx-spark/) | Q4_K_M 54.6, MTP 3 사용 시 64.4 | 한 요청, 생각 모드, 영어 12문항, 최대 512토큰 |
| [NVIDIA 포럼의 vLLM 측정](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-single-spark-native-vllm-nvfp4-c1-60-4-71-5-101-5-tps-base-mtp-dflash/391496) | NVFP4 일반 60.4, MTP 71.5, DFlash 101.5 | 별도 압축본과 런타임 설정 |
| [Djordje Stojanovic](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-on-a-single-dgx-spark-100-2-tok-s-c1-284-2-c10-85-0-100k-0-custom-cuda-0-0247-kld-vs-bf16/391368) | 128토큰 생성 100.2, 문맥 100K에서 85.0 | 단일 요청, NVFP4 전문가와 FP8 어텐션, DFlash2 7개. 이 실험의 RadixArk 원본 파일과 다름 |
| [Q8과 경량 MTP](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-in-q8-on-one-dgx-spark-97-tok-s-code-single-stream-150-tok-s-across-three-streams-and-the-one-tensor-that-got-us-there/391632) | 코드 97.4, 산문 44.4 | UD-Q8_K_XL, 초안 출력층 Q2_K, 3개 슬롯에 문맥 393K를 나눠 할당하고 1개 요청 |
| [Ascent GX10의 SGLang](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-in-one-click-on-a-spark-136-7-tok-s-on-math-106-5-on-code-the-full-1m-context/391154) | 코드 106.5, 수학 136.7 | NVFP4와 DFlash2, 네 번의 중앙값. 코드는 greedy, 수학은 온도 0.6 |
| [sxuff](https://github.com/sxuff/qwen4-35b-a3b-single-spark) | NVFP4와 DFlash2 조합 99.64 | 프롬프트 4개 각각의 중앙값을 평균 |
| [Hibana 기반 실험](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-at-149-tok-s-on-one-dgx-spark-new-fast-mode-hibana-3-bit-experts/391396) | 에이전트 대화 149 | GPTQ 3비트 전문가와 DFlash2를 사용한 빠른 모드 |
| [ZOFAR-LAB](https://huggingface.co/ZOFAR-LAB/Qwen4-35B-A3B-EXLR8-K4-V4) | 일반 62.1, DFlash2 사용 시 코드 181.5~183.1, 수학 233.1~253.4 | 캘리브레이션한 K4, FP8 KV, 2,200 MHz 제한. 수학의 한 번당 처리 길이가 코드보다 길다. |

여러 사용자 처리량은 단일 사용자의 응답 속도와 다른 지표다. 예를 들어 [동시 요청 10개에서 353.6토큰/초를 기록한 vLLM 실험](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-on-one-dgx-spark-354-tok-s-at-c10-106-tok-s-100k-with-anti-loop-sampling-on-stock-vllm-image-dflash2-rust-frontend/391684)은 단일 요청에서 약 96토큰/초를 보고했다. 초안을 채택하며 원본과 동일하다고 말할 때는 어떤 가중치, 샘플링 규칙과 실행 경로를 기준으로 삼았는지도 확인해야 한다.

### 입력 길이와 캐시 조건을 함께 공개한 구현

| 한 대의 GB10에서 발표한 모델 | 입력 처리(토큰/초) | 생성(토큰/초) | 측정 방법 |
| --- | --- | --- | --- |
| [Athena Engine 1.3.0](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-prefill-4260tok-s-and-65-9-tok-s-after-241k-decode-input-tokens-on-one-gb10-athena-engine-logos-1-3-0/392215) | 7,771토큰에서 4,261, 31,298토큰에서 4,194, 241,220토큰에서 3,419 | 같은 순서로 63.8, 63.9, 65.9 | 동시 요청 1, 온도 0, 256토큰 출력, 예열 뒤 캐시를 재사용하지 않은 두 번째 실행 |
| [veloGB10의 VeloQ1 3.35](https://forums.developer.nvidia.com/t/velogb10-v0-8-5-2-5-3x-faster-qwen4-prefill-on-sm121a-near-bf16-veloq1-3-35bpw-pack-tp-1-8-scaling/392112) | 8K에서 9,013, 64K에서 11,054 | C 코드 156, Python 146 | TP=1, 샘플링, DWarp-v2, KV k8v4, 접두 캐시 사용 |

[Athena가 공개한 원시 측정 설명](https://github.com/xangel82/Athena-Engine/blob/main/docs/benchmarks/data/meta.json)은 입력 처리 시간을 엔진 내부 단계로, 생성 시간을 첫 스트림 토큰에서 마지막 토큰까지로 정의한다. 전문가와 n-gram 표에는 중요도 행렬을 쓴 NVFP4, 일반 투영에는 MXFP8을 사용했다. 초안은 [KREW가 사용한 리비전](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)의 MTP를 Q8로 변환한 것이다. 초안을 바꾸기 전후 8K 입력 1개의 256개 생성 토큰이 같았다고 보고했다. 원본 BF16 모델과 로짓까지 같은지 판단할 자료는 없다.

veloGB10의 3.35는 전문가의 평균 비트 수다. 제작자 보고의 Hessian 보정, 샘플링, 접두 캐시가 결과에 관여한다. [우리 측 실측](#velogb10의-초안과-출력-문자열)은 같은 계열의 공개 압축 파일을 새 문맥에서 고정 ID로 실행했다. 텍스트 전체의 저장량은 4.441비트다. [H16](parity-model.md)의 텍스트 3.896비트와 비교할 때 분모를 맞추고, 첫 토큰 시간에는 입력 단계 밖의 비용도 들어간다는 점을 고려해야 한다.

### 공개 수치에서 ‘무손실’의 비교 대상

같은 GB10 한 대로 발표한 결과 중에는 **이미 양자화한 모델의 기본 디코더**와 출력을 비교한 경우가 있다. 원본 Qwen 4 BF16과의 비트 동등성을 의미하지 않는다. 아래 값은 각 프로젝트가 발표한 수치다. 우리 장비에서 한 번에 한 요청씩 실행한 [직접 비교](matchup.md)와 분리한다.

| 구현과 비교 대상 | 단일 요청 디코딩(토큰/초) | 측정 조건 |
| --- | ---: | --- |
| [TensorFold, Qwen FP8](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold/blob/76bb567c8d7904be8ec5d5f2b7d0bad676ad0a9e/README.md#L43-L52) | 산문 79.2, 코드 76.5 | MTP, MXFP8 선형층, FP8 KV, 출력 256개, 3회 중앙값. 선형층이 BF16인 앞선 빌드에서는 59.4, 61.1 |
| [TensorFold, RadixArk NVFP4](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/blob/d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986/README.md#L54-L76) | `lossless` 평균 96.7, 가중 74.4 | DFlash2, 생각 모드 끔. 자체 기본 NVFP4 디코딩과 48개 응답 바이트 일치. 같은 표의 `fast-plus`는 가중치도 바꿔 평균 125.4, 가중 99.9 |
| [wenzhouwu, 1-bit VQ](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/blob/a0f2c6bfa95ad34dd189d9ea2a4d8f099999341e/docs/QWEN4_TECHNICAL.md#L36-L48) | 일반 64.56 / 68.67 / 62.73, MTP 84.34 / 89.24 / 103.00 | Full K=192, 입력 48 / 512 / 2,048토큰, 256개 생성. 초안은 최대 2개, 신뢰도 임계값 0.65. 출력 비교는 128개씩 자체 일반 생성과 수행 |
| [NInfer, NVFP4 전문가와 FP8 선형층](https://github.com/Neroued/ninfer/blob/10fed7e83b7c219f5c94af41de441cf2ad24c608/docs/performance/qwen4-35b-a3b.md#L108-L130) | JSONL 251.3, C++ 편집 168.2 | 캘리브레이션한 모델과 DFlash2. 각각 출력 한도 8,192개와 4,096개. 배치가 가득 찬 1초 구간으로 산출. [75개 요청 묶음](https://github.com/Neroued/ninfer/blob/10fed7e83b7c219f5c94af41de441cf2ad24c608/docs/performance/qwen4-35b-a3b.md#L13-L18)의 동시 요청 1개 기준은 143.5 |

TensorFold 표의 평균은 각 질문 속도에 같은 가중치를 준 값이다. 가중값은 모든 출력 길이와 디코딩 시간을 합산한 값이다. [측정 코드](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/blob/d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986/tensorfold/run_suite.py)는 내용 없이 도구 호출만 나온 경우 디코딩 속도를 비운다. NInfer의 반복 형식 생성은 수치가 높아도 자유 응답에서 같은 속도를 기대하기 어렵다.

[1-bit VQ의 실제 구성](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/blob/a0f2c6bfa95ad34dd189d9ea2a4d8f099999341e/docs/QWEN4_TECHNICAL.md#L7-L16)에서 라우팅된 전문가는 4차원 코드북을 써서 가중치당 평균 2.406비트를 쓰고, 어텐션과 출력층은 Q4_K로 저장한다. 활성값으로 스케일을 정하고 보정 모듈을 학습하므로 캘리브레이션 없는 경로와 구분한다. 같은 프로젝트가 발표한 104.9~110.7토큰/초는 **다른 빌드**인 v6 K=164의 서버 결과다. [이 버전의 WikiText-2 512토큰 평가](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/blob/a0f2c6bfa95ad34dd189d9ea2a4d8f099999341e/docs/QWEN4_TECHNICAL.md#L89-L99)에서 원본 BF16과 다음 토큰 1위가 일치한 비율은 82.23%다. 이 지표만으로 정답률이나 유창성을 판단할 수는 없다.

### 1비트 VQ 배포 파일에서 확인한 전문가 크기

[공개 리비전](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/tree/a0f2c6bfa95ad34dd189d9ea2a4d8f099999341e)의 파일 목록과 텐서 헤더를 읽었다. **실제 라우팅 전문가 32,212,254,720개 가중치에는 평균 2.40668비트**가 든다. 여기에는 전문가별 FP16 코드북, 행별 배율, 4개씩 묶은 색인, 레코드 헤더와 내부 정렬을 포함했다. 텐서 사이 16바이트씩과 다음 토큰 예측용 MTP 층은 뺐다.

| 코드북 항목 | 색인 비트 / 가중치 4개 | 층 수 | 층당 바이트 | 가중치당 비트 |
|---:|---:|---:|---:|---:|
| 512 | 9 | 20 | 229,156,880 | 2.27647 |
| 1,024 | 10 | 20 | 255,371,280 | 2.53689 |
| 전체 | | 40 | 합계 9,690,563,200 | 2.40668 |

[배포 문서](https://huggingface.co/wenzhouwu/Qwen4-35B-A3B-1bit-VQ-Uncensored-GGUF/blob/a0f2c6bfa95ad34dd189d9ea2a4d8f099999341e/docs/QWEN4_TECHNICAL.md#L7-L31)의 층 유형 설명대로 전체 어텐션 10개 층에만 큰 코드북을 쓰면 평균은 2.34157비트가 된다. 파일에서는 이 10개와 함께 **GDN의 0·1·2·4·5·6·34·36·37·38번**에도 큰 코드북을 쓴다. 층 번호는 0부터 센다. 문서의 평균치는 실제 파일과 가깝다. 층별 할당을 재현할 때는 [확인한 40개 크기와 MTP](young-storage.json)를 참고한다.

[GGUF 디렉터리](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md#file-structure) 10,005,728바이트와 각 DQVL 블록의 헤더·위치표 6,160바이트, 첫 DQV4 행렬 헤더 32바이트만으로 재검산할 수 있다. [인코더의 배치](https://github.com/fodelf/YoungAi/blob/02dea96d1651e8860079393558856d69b145d66f/quant/quantize/qwen4_to_gguf_vq4.inc.c#L30-L64)와 [CUDA 판독부](https://github.com/fodelf/YoungAi/blob/02dea96d1651e8860079393558856d69b145d66f/engine/cuda/cuda_qwen4_vq4.inc.cu#L227-L258)를 참고해 41 × 256 × 3 = 31,488개 행렬의 시작 위치와 블록 끝을 대조했다. 나머지 행렬의 내용과 가중치 값은 검사하지 않았다.

모델 GGUF 12,133,591,328바이트, PLE 10,560,236,576바이트, 복원 84개와 보정 41개 파일 112,797,068바이트, 비전 893,975,008바이트를 합치면 **128개 파일 23,700,599,980바이트**다. 여기서 MTP 텐서 31개 구간 304,555,040바이트를 빼고 비전을 포함한 원본 가중치 55,964,637,040개로 나누면 약 3.3444비트다. 파일 헤더와 메타데이터가 남으므로 [KREW의 텐서 기준](quantization.md)과 차이가 있다. 이 계산으로 실행 시 메모리, 처리량이나 품질을 추정할 수 없다.

아래 [검산 스크립트](young_storage.py)는 기본 실행 시 저장된 수치를 대조한다. `--fetch`는 공개 Hub 파일 목록과 고정 리비전의 바이트 구간 83개를 다시 읽는다. 모델 코드나 설치 스크립트를 실행하지 않는다.

```bash
cd reports/qwen4-gb10
python -BES young_storage.py
python -BES test_young_storage.py
python -BES young_storage.py --fetch
```

### 단일 GB10 네 구현이 검증한 출력 범위

다음 수치는 **외부 작성자가 자신의 장비에서 발표**했다. 네 문서의 커밋과 원본을 고정하고 [11개 표 행의 값](gb10-01/public-boundaries.json)을 다시 읽어 문서 안에서 같은 조건끼리 계산했다. [같은 시스템에서 측정한 24건](expert-widths.md#같은-gb10의-공개-구현과-남은-차이)과 섞어 순위를 매기지 않는다.

| 구현 | 발표한 처리량(토큰/초) | 확인한 대상과 범위 |
|---|---|---|
| [Hibana 구성, Top-8 NVFP4](https://github.com/CharAzinabulu0079/hibana-qwen4-lossless/blob/5e9787478bb7202baf30a51697836e9d42420c5f/README.md#L15-L29) | 산문 90.8~92.3, 코드 118.9~123.6, 38K 편집 228.3 | [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)의 전문가 8개를 유지하고 완화된 후보 수락을 끈다. 1GiB PLE 캐시는 최대 절대차 0을 보고했다. 이 수치로 부호가 다른 0을 구별할 수 없고 원본 BF16 모델 전체도 검증할 수 없다. |
| [Thin Qwen, FP8과 MTP](https://github.com/piotrkosecki/thin-qwen4-gb10/blob/de0473512fc82fa77d503b2773a96ef2611d3599/README.md#L11-L23) | 산문 46.6 → 56.3, 코드 50.6 → 61.5 | [공식 FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)의 기존 MTP 대비 각각 +20.82%, +21.54%다. 첫 출력 이후, 사고 토큰 포함, 3회 중앙값이다. `Exact` 5/8은 산술·형식 정답 수다. [별도 출력 검사](https://github.com/piotrkosecki/thin-qwen4-gb10/blob/de0473512fc82fa77d503b2773a96ef2611d3599/README.md#L77)는 512토큰 응답 6개에서 텍스트 해시가 같았고 클라이언트 2개에서는 23/24개 문자열이 같았다. |
| [kern, NVFP4와 DFlash2](https://github.com/pegainfer-project/kern-qwen4-35b/blob/d0749548f2a2a2e88d5d43baf35df4e0c4857671/README.md#L16-L30) | 코드 194.0, 산문 107.2, 구조화 289.9, 동시 8개 합산 396.5 | BF16 인덱서로 상위 512개 블록 선택을 유지해도 본 어텐션 K·V는 FP8로 저장한다. [17개 입력의 로짓 검사](https://github.com/pegainfer-project/kern-qwen4-35b/blob/d0749548f2a2a2e88d5d43baf35df4e0c4857671/README.md#L106-L111)는 고정 기준에 대한 평균 KL 0.112를 보고했다. 블록 선택과 최종 로짓의 비트 일치는 각각 검사해야 한다. |
| [native vLLM, NVFP4 KV](https://github.com/sunshinejnjn/qwen4-sm121a-native/blob/990830e8ffcb6d1fc754515a7fdccafec9fdbd1a/README.md#L230-L248) | [MTP 2 → 짧은 어휘 DFlash2](https://github.com/sunshinejnjn/qwen4-sm121a-native/blob/990830e8ffcb6d1fc754515a7fdccafec9fdbd1a/README.md#L272-L283)에서 동시 1개 71.53 → 101.50, 8개 합산 234.05 → 268.60 | GPU 2,000MHz, 무작위 512토큰 입력과 256토큰 출력이다. 8개 합산은 +14.76%이나 평균 첫 토큰은 356.19 → 411.16ms(+15.43%)였다. DFlash2는 최상 실행이고 확률적 검증을 썼다. |

실험 설계에 반영한 점은 다음과 같다. [KREW의 어휘 축소](draft-vocab.md)는 초안만 바꾸고 목표 모델의 원래 어휘를 유지한다. [희소 어텐션](qsa-zero.md)은 선택한 블록뿐 아니라 출력의 음의 0까지 검사했다. [메모리에서 가중치를 읽을 때](mapped-pack.md)는 ID가 같아도 가중치와 캐시가 다른 사례가 있어 별도 해시를 확인했다. [저비트 응답 정오](expert-widths.md#같은-300점-안에서-바뀐-답) 역시 생성 비트와 구분한다.

[검산기](../../kernels/gb10-qwen4-lowbit/public_boundaries.py)는 기본적으로 로컬 값만 읽는다. 원문 대조는 선택 사항으로, 고정한 리비전의 README 네 개만 새 폴더에 내려받고 Git 파일 식별자와 수치 열을 대조한다. 외부 모델이나 프로그램은 실행하지 않는다.

```bash
python3 -BES kernels/gb10-qwen4-lowbit/public_boundaries.py
python3 -BES kernels/gb10-qwen4-lowbit/public_boundaries.py --download --readmes "$(mktemp -d)"
```

### 코드와 산문에서 초안의 효과를 구분하기

[같은 두 프롬프트의 KREW 측정](suffix-plan.md#코드와-산문에서-달랐던-속도)에서는 원본 BF16의 생성 결과를 유지한 채 각각 139.17, 77.04토큰/초를 얻었다. 코드에서만 재사용할 토큰이 나왔다. 아래의 서버 측정과 달리 한 프로세스 내에서 토큰 도착을 재고 매번 프리필을 실행했다.

| 구현과 가중치 | 코드 | 산문 | 조건 |
| --- | ---: | ---: | --- |
| [sojufx SGLang `lossless`](https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe/blob/b2820463198448c04548c8d4e5b35d40db12854c/README.md#L3-L34) | 184.9 | 79.5 | RadixArk NVFP4, DFlash2, 접두부 캐시 켬 |
| [같은 프로젝트 `fastest`](https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe/blob/b2820463198448c04548c8d4e5b35d40db12854c/README.md#L21-L34) | 259.1 | 119.6 | 선형층, 출력층과 초안 MLP에 MXFP8을 추가 적용 |
| [aktor-lab FITQ 4.00 bpw](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/f7a066d5ba6bf398207c72b2c88a0de143f73134/receipts/blackwell-fitq-rc-b2e11b03e-tree-hc-adaptive-20261209/README.md#L41-L56) | 152.01 | 105.75 | DFlash2 6비트, 반복 구간 제안 켬, GPU 클록 상한 2,200 MHz |

세 행은 모두 다른 팀이 GB10 한 대에서 한 요청씩 측정한 디코딩 토큰/초다. 앞의 두 행은 sparkDash 1.8.6에서 400토큰씩 세 번 잰 중앙값이다. `fastest`의 범위는 코드 255.8~260.2, 산문 105.7~122.8이다. 이 설정은 [초안 어휘를 248,320개에서 49,152개로 줄이고 검증 길이를 학습한 예측기로 결정](https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe/blob/b2820463198448c04548c8d4e5b35d40db12854c/README.md#L205-L218)한다. 목표 모델의 어휘는 전체를 유지한다. `lossless`의 기준은 RadixArk NVFP4다. 두 행은 측정 날짜와 여러 설정이 함께 달라 개별 커널의 이득으로 해석하기 어렵다.

마지막 행은 약 256토큰의 입력에서 최대 128토큰을 생성한 별도 시험이다. 초기 상태에서 A B B A로 교차 측정한 B 두 번의 평균이고, 대화 101.95, 구조화된 출력 166.33도 보고했다. [실행 구성](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/f7a066d5ba6bf398207c72b2c88a0de143f73134/BENCHMARKS.md#L30)에 적힌 640/640 일치는 같은 양자화 모델로 초안을 검증한 결과다. [BF16과 비교한 84개 문서의 KL 발산](https://github.com/aktor-lab/Qwen4-TensorFold-FITQ/blob/f7a066d5ba6bf398207c72b2c88a0de143f73134/README.md#L55-L64)은 이 속도 시험에 쓰인 `4067a980`이 0.02342, 이후 `1197886d`가 0.02187이다. 새 가중치의 품질 수치와 이전 가중치의 속도를 한 실행 결과로 합치지 않았다.

**같은 두 지시문의 로컬 실행.** [sparkDash 1.8.6의 문항을 고정](suffix-plan.md)하고 400토큰, 한 번에 한 요청씩 실행했다. [최대 63개를 제안](quad-suffix.md#네-구간을-연결한-결과)했을 때 반복 코드에서 226.81토큰/초, 산문에서 77.24토큰/초였다. 첫 토큰 포함 처리량은 각각 203.89, 75.24토큰/초다. 코드는 위 표의 두 SGLang 기록 사이에 있고, 산문은 둘보다 낮다. 이 실험에서는 원본 BF16 Transformers의 출력 비트를 기준으로 삼았다. 다른 서버의 토크나이저가 내놓은 ID와 답변이 일치하는지는 확인할 수 없다. 이 로컬 측정은 네 번의 디코딩 중앙값이며 요청 간 접두부 공유와 HTTP가 빠진다. 숫자가 반복되는 문항을 보면서 작성한 제안 규칙이 포함된다. [제안·채택 수를 그대로 두고 전문가 가중치를 더 많이 공유](suffix-tiles.md#전문가-가중치를-최대-32개-위치가-공유한-결과)한 후속 시험은 코드 238.00, 산문 76.42토큰/초였다. 산문은 이 공유를 한 번도 쓰지 않았다.

[단일 요청의 출력층 선별](panels.md#cuda-rust로-출력층을-선별한-결과)을 8개에서 32개 위치로 확장한 후에는 같은 코드에서 239.10 → 243.13토큰/초, 같은 산문에서 76.69 → 76.45토큰/초였다. 첫 토큰 포함 기준으로는 216.10과 74.55토큰/초다. 코드와 산문에서 이 경로를 거친 위치는 각각 304개와 16개였다. 코드의 디코딩은 위 표에서 가장 높은 259.1보다 6.2% 낮고 산문은 119.6보다 36.1% 낮다. 정밀도가 다르며 같은 ID의 생성 속도 비교는 아니다.

[최대 127개 제안을 검증](octet-suffix.md#여덟-구간을-연결한-결과)하면 코드에서 **259.66**토큰/초(257.57~262.00)였다. 위 표의 `fastest` 259.1과 범위가 겹친다. 같은 실험의 산문에서는 **76.23**토큰/초(75.41~76.94)로 119.6보다 36.3% 낮았다. 긴 제안이 문항에 따라 미치는 영향이 크고 서버 조건과 정밀도가 다르므로 이 수치만으로 구현의 순위를 정할 수 없다. 첫 토큰까지 합치면 코드 229.16, 산문 74.28토큰/초였다.

[같은 제안 이력에서 어텐션 입력만 공유](linked-attention.md#단일-요청에서-어텐션-입력을-공유한-결과)하면 코드는 **265.12 → 272.00토큰/초**, 산문은 **77.20 → 77.00토큰/초**였다. 코드의 B 범위 271.22~272.34는 공개된 `fastest`의 255.8~260.2보다 높고, 산문의 76.89~77.21은 공개된 105.7~122.8보다 낮다. 첫 토큰 포함 처리량은 코드 239.25, 산문 75.09토큰/초다. 다른 프로세스에서 측정한 위의 259.66도 이번 A와 차이가 있다. 따라서 커널 효과는 같은 프로세스에서 교차 측정한 코드의 **+2.59%**로 한정한다. 접두부 캐시, 모델 정밀도, 생성 ID, 요청 처리 방식이 다른 외부 결과는 목표 수준을 파악하는 데 썼다.

[한 답변에서 잔차 혼합까지 공유](residual-mixer.md#단일-요청에서-잔차-혼합을-공유한-결과)한 뒤 코드에서 **271.37 → 277.04토큰/초**(276.26~277.40), 산문에서 76.72 → 76.86토큰/초(76.64~77.63)였다. 첫 토큰을 포함하면 각각 243.47, 75.09토큰/초다. 공개된 `fastest`의 디코딩 수치 259.1과 119.6에 견주면 코드에서 6.9% 높고 산문에서 35.7% 낮다. 공개 구성과 접두부 캐시, 가중치 형식 및 서버 경로가 달라 이 비율에는 구현 외의 차이도 포함된다.

[PLE 계산을 결합한 측정](ple.md)에서 같은 고정 입력의 코드는 278.88 → **283.56**, 산문은 77.17 → **77.47**토큰/초였다. 첫 토큰까지 포함하면 새 경로는 각각 248.77과 75.54토큰/초다. 위 `fastest`의 공개값에 비해 코드에서 9.4% 높고 산문에서 35.2% 낮다. 실행 환경과 정밀도는 다르다.

[원문의 한 구간만 수정하는 별도 실험](prompt-lookup.md)에서는 입력 속 문장을 후보로 사용했다. [BARE의 문서 편집 실험](https://github.com/thefullctx/qwen4-35b-a3b-bare-dgx-spark/blob/69fee6076ddacb3e1f02574da1a392847437e823/README.md)도 별도의 편집 과제를 제시하지만 원문과 가중치, 초안이 달라 두 속도의 비율은 구하지 않았다.

### 같은 문항으로 재측정하기 위한 입력 고정

[입력 검사기](../../kernels/gb10-qwen4-lowbit/input_grid.py)는 [TensorFold 16문항](https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/blob/d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986/tensorfold/prompts/suite.json)과 [NInfer JSONL](https://github.com/Neroued/ninfer/blob/c64a4600f9603ab41c2455845907d754b33c495b/examples/cli/messages/scenario_structured_jsonl.json)의 파일 해시와 17개 입력의 정수 토큰열, 순서, 출력 한도를 검사한다. 원본 토크나이저에서 생각 모드를 끄고 도구 스키마까지 넣었다. 도구를 호출하거나 생성 코드를 실행하지 않는다. 16개 입력은 43~2,355토큰, JSONL은 150토큰이다. 코드와 수학은 1,024토큰, 그 밖의 12개는 512토큰, JSONL은 8,192토큰까지 생성한다.

입력별 시간은 첫 토큰 이후부터 계산하고, 요청 전체 시간도 별도로 기록한다. 내용이 있는 14문항과 도구 2문항, 반복 형식의 장문 생성은 각각 따로 본다. 외부 실행기의 템플릿 처리와 실제 입력 ID, 샘플링, 스트리밍 구간까지 일치하는지는 공개된 결과만으로 확인할 수 없다. 그래서 이 입력 고정만으로 외부 발표 대비 속도 배율을 산출하지 않는다.

```bash
# kernels/gb10-qwen4-lowbit에서 실행. CKPT는 고정한 원본 스냅샷이다.
inputs=$(mktemp -d)
curl -fLsS 'https://raw.githubusercontent.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986/tensorfold/prompts/suite.json' -o "$inputs/suite.json"
curl -fLsS 'https://raw.githubusercontent.com/Neroued/ninfer/c64a4600f9603ab41c2455845907d754b33c495b/examples/cli/messages/scenario_structured_jsonl.json' -o "$inputs/scenario_structured_jsonl.json"
python input_grid.py "$CKPT" "$inputs"
```

### 추가로 확인한 GB10 단일 요청 결과

[Chiron GB10Hybrid와 Pilcothink AutoRound](hub-weights.md)에서는 서로 다른 4비트 모델 두 개의 코드·배율·n-gram 표를 합산했다. 제작자 보고 속도와 보정 데이터를 사용한 단계도 기록했다.

| 공개 자료 | 작성자가 보고한 디코딩(토큰/초) | 조건과 비교 범위 |
|---|---:|---|
| [Basalt NVFP4의 검증 기록](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/2ceb09329200498bc1227e35885f31833518e9c1/receipts/gb10-basalt-sm121-rc-train-2564611b5f-20261212/README.md) | 산문 105.64, 코드 123.28, 대화 100.09 | 8,192 문맥, 최대 256 생성, 온도 0, DFlash2. SM 클록 2,184–2,190MHz 제한. 별도 토큰 일치 검사는 같은 양자화 모델끼리 128개를 생성했다. |
| [MiaAI FP8](https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark/blob/9d5ad0d9143afea23876a37e557eddc2b4670fc4/README.md#performance) | 산문 MTP 70.9, DFlash2 79.4 | SparkDash, 생각 모드, 온도 0.7, 상위 20개 샘플링, FP8 KV, 문맥 용량 512K. 그리디 생성과 비교할 때 샘플링 차이가 있다. |
| [Bloomery 0.4.2의 GB10 기록](https://github.com/midagedev/bloomery/blob/8eea5f177f7e311efb632b0055669174aefb9f54/docs/numbers.md) | NVFP4 기본 61.0, DFlash2 최고 153.9 | 최고치는 입력 약 2,048에 출력 64개를 생성한 경우다. DFlash2에서 한국어 수학 117.3, 영어 수학 107.5, 한국어 코드 104.0도 보고했다. |

이 수치들은 서로 다른 장비 설정과 문항에 대한 발표치다. 디코딩 방식이나 가중치가 다른 프로젝트가 ‘일치’로 표시한 경우에도 무엇을 기준으로 했는지 확인해야 한다. [같은 질문에서 BF16 원본과의 차이를 직접 확인한 결과](qwengine.md)와 구분했다.

### 디코딩 속도와 에이전트 과제 점수

[Schampuswerner가 NVIDIA 포럼에 공개한 비교](https://forums.developer.nvidia.com/t/qwen4-35b-a3b-on-one-dgx-spark-agentic-quality-vs-speed-for-vllm-nvfp4-velogb10-0-8-3-and-infernix/391526)는 문맥 길이에 따른 첫 토큰 시간과 처리량을 함께 기록했다. 아래 속도는 한 대의 Spark에서 llama-benchy로 단일 요청을 실행한 발표치다. 품질은 Werkbank 0.4.0의 과제 57개를 세 번씩 실행한 점수다.

| 엔진과 가중치 | 8K 디코딩(토큰/초) | 8K 첫 토큰(초) | 32K 디코딩(토큰/초) | 32K 첫 토큰(초) | Werkbank |
|---|---:|---:|---:|---:|---:|
| vLLM NVFP4 | 41.0 | 1.65 | 43.0 | 7.78 | 70.9 |
| veloGB10 0.8.3 Asym-TFQ5 | 65.7 | 4.69 | 61.9 | 18.09 | 58.0 |
| Infernix NVFP4-FastQ | 121.1 | 1.65 | 124.0 | 6.11 | 56.2 |

vLLM의 품질 평가는 RTX PRO 6000에서 했다. Infernix는 추론 길이 제한이 있다. 엔진 외에도 가중치, 생성 조건과 장치가 달라 점수 차이를 양자화만으로 설명할 수 없다. 이 저장소의 450문항 정답 수나 문서 반복 속도와 직접 대조할 수도 없다.

### 같은 4k 코드 대화를 만드는 조건

[Magnitude](https://magnitude.dev/benchmarks)가 DGX Spark 한 대에서 공개한 Qwen 4 NVFP4와 DFlash 2 결과는 단일 요청 디코딩 162토큰/초다. [BigCodeBench 대화 네 개](code4k.md)를 공개 코드의 규칙에 맞춰 복원했다. 마지막 모범 답안을 제외하고 실제 입력은 3,804~3,893토큰이다. 외부 측정의 원본 입력 해시와 생성 길이가 공개되지 않아 수치를 해석할 때 이 차이가 남는다.

### 같은 메모리에서 어느 층을 보호할까

[단일 GB10의 TinyGrad 구현](https://github.com/frankekn/qwen4-35b-a3b-dgx-spark-tinygrad/blob/65eb368a4b225541bbf5532f86f116f4b68f36fe/docs/BENCHMARKS.md#L387-L423)은 앞 14개 층의 라우팅 전문가에 MXFP8을 유지하고 나머지를 NVFP4로 바꿨다. 이 팀이 공개한 코드 생성은 131.79 → 169.18토큰/초였고 초안 채택 길이도 늘었다. 가중치 정밀도와 출력이 함께 바뀐 결과다. [3.734비트에서 두 위치를 비교하는 계획](depth14.md)은 층 수와 어텐션 종류까지 맞춘다.

## Picom의 일반 생성 14건과 도구 호출 2건을 분리하면

**단일 DGX Spark에서 Picom이 발표한 168.02토큰/초는 과제별 속도 14개의 산술평균이다. 중앙값은 121.09토큰/초였다.** 같은 NVFP4 모델에서도 수학 2건은 평균 257.42토큰/초, 산문 2건은 96.26토큰/초였다. JSON 두 건은 73토큰과 134토큰으로 끝났다. [200개 항목을 연속으로 출력하는 Basalt](basalt-speed.md)와 길이 및 규칙성이 달라 같은 항목으로 묶지 않았다.

[고정한 공개 리비전](https://github.com/picom-codenv/qwen4-35b-dgx-spark-sglang/tree/dc9db1e97b090a755868971b3a73b1986a5faaed) · [64개 행의 숫자와 집계](gb10-01/picom.json) · [원자료 검사](../../kernels/gb10-qwen4-lowbit/picom_check.py)

| Picom 공개 설정 | 평균 토큰/초 | 중앙값 토큰/초 | 첫 토큰 중앙값(ms) | 기준과 출력 길이가 다른 과제 |
|---|---:|---:|---:|---:|
| [비교용 SGLang, BF16 KV](https://github.com/picom-codenv/qwen4-35b-dgx-spark-sglang/blob/dc9db1e97b090a755868971b3a73b1986a5faaed/results/raw/spark_baseline_suite.log) | 94.72 | 67.32 | 145.70 | — |
| [NVFP4, BF16 KV](https://github.com/picom-codenv/qwen4-35b-dgx-spark-sglang/blob/dc9db1e97b090a755868971b3a73b1986a5faaed/results/raw/spark_p6_mega_only_bf16kv_suite.log) | 168.02 | 121.09 | 93.85 | 6/14 |
| [NVFP4, FP8 KV](https://github.com/picom-codenv/qwen4-35b-dgx-spark-sglang/blob/dc9db1e97b090a755868971b3a73b1986a5faaed/results/raw/spark_p6_mega_only_fp8kv_suite.log) | 166.99 | 122.85 | 91.60 | 7/14 |
| [NVFP4, FP4 KV](https://github.com/picom-codenv/qwen4-35b-dgx-spark-sglang/blob/dc9db1e97b090a755868971b3a73b1986a5faaed/results/raw/spark_p6_mega_only_fp4kv_suite.log) | 164.72 | 116.75 | 105.63 | 8/14 |

- 공개 기록은 각 프롬프트의 두 번 실행을 요약한다. 일반 생성 14건만으로 평균, 중앙값과 첫 토큰 중앙값을 다시 계산했다. 단일 스트림 5문항의 193토큰/초와 최고 255토큰/초는 [별도의 벤치마크](https://github.com/picom-codenv/qwen4-35b-dgx-spark-sglang/blob/dc9db1e97b090a755868971b3a73b1986a5faaed/results/summary.json)다. 과제별 횟수와 평균만 공개되어 전체 토큰 수를 전체 실행 시간으로 나눈 처리량은 구하지 않았다.
- BF16 KV에서 14건 모두 공개 기준보다 빨랐다. 과제당 출력 길이 평균은 6건에서 바뀌었다. 도구 호출 두 건에는 생성 속도 값이 없어 제외했다. 첫 토큰까지 걸린 시간은 날씨 875.45→387.95ms, 항공편 1,392.90→783.10ms였다.
- BF16은 KV 캐시의 자료형이다. [학습 과정](https://github.com/picom-codenv/qwen4-35b-dgx-spark-sglang/blob/dc9db1e97b090a755868971b3a73b1986a5faaed/README.md)에는 BF16 교사 분포로 조정한 NVFP4 가중치와 자체 학습한 DFlash2 초안, 64K 초안 후보군이 들어간다. 캘리브레이션 없는 4비트와 원본 BF16 무손실 성능은 별도로 비교해야 한다. 16/16 통과는 원 저자의 기준이다. 예를 들어 Rust는 형태만 검사했고 컴파일하지 않았다.
- 고정 리비전에 `run_suite.py`와 이 16건을 그대로 실행할 수 있는 입력 목록이 없어 KREW에서 같은 입력을 재실행할 수 없었다. 따라서 상대 순위, 같은 답변의 속도 향상, 비트 동등성은 이 표로 판단하지 않는다.

또 다른 [runbare의 GB10 측정](https://huggingface.co/tlpinney/runbare-qwen4-35b-a3b/blob/9ea016fc5a2b25c6f08dbe1572ffb638b8740d3d/README.md)에서는 EXL3 2.65bpw와 NVMe의 PLE 테이블을 사용했다. 일반 탐욕 생성 57.86토큰/초, MTP 2개 109.67, 3개 120.86을 보고했다. PLE를 끈 65.10토큰/초는 연산이 달라 제외했다. 2.65는 포맷 이름에 표시된 값이다. [전체 저장 바이트로 계산한 KREW 수치](lowbit.md)와 직접 대조하지 않았다.

```bash
# 저장소 최상위에서 실행한다. 첫 줄은 네트워크 연결 없이 실행할 수 있다.
python -BES kernels/gb10-qwen4-lowbit/picom_check.py
git clone --filter=blob:none --no-checkout https://github.com/picom-codenv/qwen4-35b-dgx-spark-sglang.git "$WORK/picom"
git -C "$WORK/picom" checkout --detach dc9db1e97b090a755868971b3a73b1986a5faaed
python -BES kernels/gb10-qwen4-lowbit/picom_check.py --source "$WORK/picom"
```

## TandemEngine의 HTTP 요청 120건을 다시 계산하면

[일반 생성 원자료](https://github.com/TandemLLM/TandemEngine/blob/abc0ebb862557a2e037c1966fe63bc5dfaf2f819/models/qwen4-35b-a3b/measurements/parallel-2026-12-04-nvfp4-greedy.json) · [샘플링 원자료](https://github.com/TandemLLM/TandemEngine/blob/abc0ebb862557a2e037c1966fe63bc5dfaf2f819/models/qwen4-35b-a3b/measurements/parallel-2026-12-04-nvfp4-sampled.json) · [측정 코드](https://github.com/TandemLLM/TandemEngine/blob/abc0ebb862557a2e037c1966fe63bc5dfaf2f819/tools/parallel_card.py) · [재계산 결과](gb10-01/tandem.json) · [검사기](../../kernels/gb10-qwen4-lowbit/tandem_check.py)

DGX Spark 한 대에서 [NVFP4 가중치](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7)와 FP8 밀집 투영을 사용한 공개 HTTP 측정이다. **8개 동시 요청에서 greedy 합산 처리량은 166.85토큰/초이고 사용자별 처리량 중앙값은 21.30토큰/초**다. 1개에서 8개로 동시 요청을 늘리면 합산은 3.17배로 오르고 사용자별 처리량은 59.5% 줄었다.

| 동시 요청 | 첫 출력 중앙값(초) | 첫 출력 이후 합산 | 요청 전체 합산 | 사용자별 중앙값 | 온도 0.7에서 전체 합산 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.110 | 53.59 | 52.59 | 52.59 | 49.84 |
| 2 | 0.223 | 77.92 | 75.51 | 37.83 | 74.25 |
| 4 | 0.423 | 121.28 | 115.89 | 29.70 | 112.56 |
| 8 | 0.852 | 178.51 | 166.85 | 21.30 | 162.14 |

- 속도 단위는 토큰/초다. 마지막 열 외에는 온도가 0이다. 동시 요청에서 각 클라이언트는 산문 256토큰을 받았다. 전체 합산은 동시에 요청을 풀어 준 시점부터 마지막 응답이 닫힐 때까지, 디코딩은 가장 이른 첫 토큰부터 가장 늦은 마지막 토큰까지의 시간으로 나눈다. 디코딩 분자에서 첫 토큰은 요청당 하나씩 뺀다.
- 세 회차의 속도 중앙값을 표에 실었다. 8개 요청의 전체 시간을 세 회 합쳐 계산하면 166.56이다. 사용자별 처리량은 각 요청이 실제로 걸린 시간으로 256을 나눈 뒤 전체 24개 값에서 중앙값을 구했다. 첫 출력 역시 요청 단위 중앙값이다. 시각은 0.1ms, 합산 속도는 소수 둘째 자리까지 기록돼 있어 각 반올림 구간의 일치 여부를 확인했다.
- 두 설정에서 각각 단일 요청 6건, 첫 토큰만 받는 긴 입력 9건, 동시 요청 45건을 계산했다. 준비 실행과 토크나이저 점검은 제외했다. 모두 캐시 적중 수 0이었으며, 동시 요청은 해당 수만큼 실제로 겹친 회차만 사용했다. 별도 단일 요청의 greedy 디코딩 중앙값은 코드 99.42, 산문 59.95였다. 32,763토큰 부근의 첫 출력 중앙값은 6.3645초, 프리필은 5,148.2토큰/초였다.
- 요청마다 시각에 따라 바뀌는 문자열을 붙여 공개 기록만으로는 정확한 입력 ID를 복원할 수 없다. [TandemEngine의 이력 설명](https://github.com/TandemLLM/TandemEngine/blob/abc0ebb862557a2e037c1966fe63bc5dfaf2f819/models/qwen4-35b-a3b/measurements/2026-12-04-long-context.json)에 따르면 두 원자료의 헤더에는 부모 커밋 `d5011b53`이 기록됐고 실행 중인 작업 트리는 `07f46fb5`에 해당한다. 이후 수정본의 측정과 구분했다. [제작자 보고서](https://tandemengine.0xbakeer.com/latest/qwen4-35b-a3b/)에 있는 초안의 128개 위치 일치는 같은 양자화 모델 내부의 검사다. 원본 Qwen BF16과의 일치나 KREW 대비 속도비를 뜻하지 않는다.

아래 첫 명령은 보관한 수치로 오프라인 검산한다. 공개 파일의 SHA-256과 추출 과정까지 확인하려면 이어지는 명령을 실행한다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES tandem_check.py
python3 -BES test_tandem_check.py
dir=$(mktemp -d)
src='https://raw.githubusercontent.com/TandemLLM/TandemEngine/abc0ebb862557a2e037c1966fe63bc5dfaf2f819/models/qwen4-35b-a3b/measurements'
for mode in greedy sampled; do
  name="parallel-2026-12-04-nvfp4-$mode.json"
  curl -fLsS "$src/$name" -o "$dir/$name"
done
python3 -BES tandem_check.py --folder "$dir"
```

## 요청이 늘 때 합산 속도와 대기시간

[jdonoso1의 GB10 보고서](https://forums.developer.nvidia.com/t/gb10-benchmark-seven-models-eight-deployments-latency-and-spanish-tool-checks/391996) · [공개 측정 파일](https://forums.developer.nvidia.com/uploads/short-url/sUBICcKZw2istIuXV0KZm6ktcyf.gz) · [공개 파일 확인 및 KREW 재집계](../../kernels/gb10-qwen4-lowbit/serving_rates.py)

**동시 상한을 1에서 50으로 올린 공개 실험에서 합산 처리량은 29.58→242.49토큰/초가 됐다. 요청 하나의 디코딩 속도는 30.67→5.08토큰/초로 낮아졌다.** 50건 조건의 첫 응답 중앙값은 1.10초지만 99백분위는 15.39초다. 동시 상한은 요청 수의 제한이며 사람이 몇 명인지는 알 수 없다.

<!-- start GB10 serving rows -->

**Dell Pro Max GB10, vLLM FP8 가중치와 BF16 KV, 무작위 채팅**

| 동시 상한 | 건수 | 건당 입력 | 건당 출력 | 평균 동시 | 합계 토큰/초 | 요청당 토큰/초 | 첫 응답 중앙값 ms | 첫 응답 p99 ms | 완료 중앙값 s | 완료 p99 s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 1,046.000 | 256 | 1.00 | 29.58 | 30.67 | 317.1 | 437.3 | 8.64 | 8.74 |
| 5 | 20 | 1,046.000 | 256 | 4.99 | 85.76 | 18.09 | 762.9 | 1,416.7 | 14.85 | 15.65 |
| 10 | 40 | 1,046.000 | 256 | 9.97 | 116.46 | 12.22 | 893.6 | 2,898.4 | 21.91 | 23.94 |
| 20 | 80 | 1,079.963 | 256 | 19.88 | 159.63 | 8.33 | 958.8 | 5,885.1 | 31.72 | 36.33 |
| 50 | 200 | 1,084.995 | 256 | 49.38 | 242.49 | 5.08 | 1,098.4 | 15,388.3 | 51.59 | 65.28 |

**DGX Spark, KREW BF16 무손실, LocalAI 입력**

| 동시 상한 | 건수 | 건당 입력 | 건당 출력 | 평균 동시 | 합계 토큰/초 | 요청당 토큰/초 | 첫 응답 중앙값 ms | 첫 응답 p99 ms | 완료 중앙값 s | 완료 p99 s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 512.000 | 128 | 1.00 | 66.95 | 82.02 | 342.3 | 347.0 | 1.90 | 2.04 |
| 4 | 24 | 512.000 | 128 | 3.77 | 113.12 | 37.74 | 944.7 | 977.4 | 4.30 | 4.93 |
| 8 | 48 | 512.000 | 128 | 7.74 | 112.71 | 18.18 | 1,459.5 | 1,983.8 | 8.22 | 11.64 |

**DGX Spark, KREW W3, LocalAI 입력 및 32건의 GPUwerk 동시 요청**

| 동시 상한 | 건수 | 건당 입력 | 건당 출력 | 평균 동시 | 합계 토큰/초 | 요청당 토큰/초 | 첫 응답 중앙값 ms | 첫 응답 p99 ms | 완료 중앙값 s | 완료 p99 s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 512.000 | 128 | 1.00 | 121.10 | 134.61 | 208.6 | 210.7 | 1.15 | 1.17 |
| 4 | 24 | 512.000 | 128 | 3.64 | 175.07 | 67.05 | 715.2 | 723.1 | 2.61 | 3.31 |
| 8 | 48 | 512.000 | 128 | 7.61 | 197.66 | 32.64 | 1,067.8 | 1,432.5 | 4.92 | 5.37 |
| 32 | 128 | 79.594 | 512 | 31.99 | 434.51 | 14.11 | 1,503.5 | 2,435.7 | 37.67 | 37.86 |

<!-- end GB10 serving rows -->

- 공개 자료의 40개 측정 중 Qwen 4 다섯 건을 골랐다. 완료 요청 350건에서 생성량을 다시 합산하고 클라이언트 지연 시간의 합을 전체 벽시계 시간으로 나눠 평균 동시 요청 수를 구했다. 입력 목표는 1,024토큰이다. 채팅 형식 적용 후 실제 집계량을 쓰면 동시 상한에 따라 평균 입력도 다르다. 공개 자료만으로는 온도, 시드, 캐시 적중 여부, 모델 커밋과 컨테이너 이미지의 정확한 버전까지 모두 확인하기 어렵다. 동시 상한마다 측정은 한 번뿐이다.
- KREW는 [LocalAI의 512토큰 입력](localai.md)으로 1·4·8개 요청을 처리했다. 1건은 MTP7, 4건은 MTP3, 8건은 MTP1이다. 32건은 [GPUwerk 입력 64개를 두 번 처리한 W3](spark-http.md)다. 짧은 입력을 사용했으며 초안 없이 생성한다. 모든 행이 동일한 입력과 실행 설정으로 측정된 것은 아니므로 이 표에서는 엔진 순위를 매기지 않는다.
- KREW의 합계는 **측정한 모든 출력 토큰 수 ÷ 모든 묶음의 경과 시간 합**이다. 요청마다 첫 텍스트와 마지막 텍스트 사이 시간을 생성 수에서 1을 뺀 값으로 나눈 뒤, 전체 중앙값의 역수로 요청당 속도를 구했다. [같은 입력끼리 대응한 표](localai.md#동시-48요청에서-mtp로-한-번에-여러-토큰-검증하기)는 각 묶음에 같은 가중치를 주고 중앙값을 써서 수치가 다르다.
- 첫 응답은 외부 자료의 클라이언트 TTFT와 KREW의 첫 비어 있지 않은 텍스트다. 요청당 속도는 외부 자료에서는 기록된 TPOT 중앙값의 역수다. 완료 시간은 양쪽 모두 클라이언트가 측정한 개별 요청의 벽시계 시간이다. 공개 TTFT는 기록된 p99를 인용하고, 공개 완료 시간과 KREW의 p99는 오름차순으로 늘어놓아 99%에 도달한 첫 값을 쓴다. 요청이 100개 미만이면 이 값은 최댓값이다.

```bash
cd kernels/gb10-qwen4-lowbit
python -BES serving_rates.py
# 원본 압축 파일에서 수치 추출까지 다시 확인할 때
RUN=$(mktemp -d)
curl --fail --location 'https://forums.developer.nvidia.com/uploads/short-url/sUBICcKZw2istIuXV0KZm6ktcyf.gz' --output "$RUN/gb10-serving.gz"
python -BES serving_rates.py --archive "$RUN/gb10-serving.gz"
```

## 재현 범위

[고정한 llama.cpp](https://github.com/ggml-org/llama.cpp/tree/84bfd4ac407f18f337ba0ec67afac53b8b383d81)는 SM 12.1, Flash Attention 활성, 모든 레이어 GPU 오프로드 요청, 단일 슬롯, 문맥 한도 8,192와 배치·마이크로배치 2,048을 사용했다. [원본 비교](lowbit.md)는 전용 커널에서 검증한 2,048 캐시 위치 안으로 제한했다. 모든 고정 길이 요청은 이 두 한도 안에 있다. 각 엔진에서 모델 로드와 예열 시간을 제외했고, GPU 클록을 고정하지 않았다. 세 번의 짧은 반복은 같은 장비의 실행 변동을 기술하는 용도다.

### 2~8비트와 작업 완료 시간

[Gezel의 645건을 시나리오별로 재계산했다](gezel.md). 같은 43개 과제에서 Q2와 Q3는 기준 Q4_K_M보다 토큰을 각각 19.06%, 10.74% 빨리 생성했다. 실패와 도구 사용 시간을 포함한 시간당 성공 건수는 Q2 23.11건, Q3 24.83건, 기준 24.26건이었다. 시나리오를 다시 뽑아 계산한 두 비율의 95% 구간은 모두 기준을 포함했다.

[SMF Works의 12월 13일 측정](https://www.smfclearinghouse.com/blog/qwen4-35b-a3b-dgx-spark-deep-dive/)도 작업에 따라 달라졌다. DGX Spark 한 대에서 공식 FP8과 TensorFold·DFlash2를 사용했다. 단일 요청의 디코딩은 532토큰 산문 입력에서 55.6토큰/초, 62토큰 코드 입력에서 71.4토큰/초였다. 31,152토큰 문서에서는 첫 토큰에 6.17초가 걸렸고 이후 61.3토큰/초였다. 12개 에이전트가 여러 종류의 작업을 섞은 결과는 합계 118.7토큰/초다. KREW의 32슬롯 고정 길이와 직접 나눠 배수를 계산하지 않았다.

## TensorFold의 세 요청을 같은 길이로 실행한 결과

**원본 Qwen 4와 같은 비트를 유지한 무손실 MTP7은 전체 68.82토큰/초**였다. 짧은 그리디 요청 세 건을 반복한 HTTP 결과다. 같은 GB10과 같은 서버에서 Transformers 원본 대비 5.06배, 무손실 직접 생성 대비 1.83배다. 직접 생성끼리 보면 TensorFold 변경 빌드보다 처리량은 8.9% 높고 첫 응답은 91.8ms 늦었다. 외부 장비와 체크포인트, 서버가 다르므로 이 차이만으로 커널의 우열을 가릴 수 없다.

| 실행 | 전체 토큰/초 | 첫 응답 평균 ms | 첫 응답 이후 토큰/초 |
|---|---:|---:|---:|
| [TensorFold EXL3 기존](gb10-01/receipt-gb10/rates.json) | 31.30 | 98.0 | 32.07 |
| [TensorFold EXL3 변경](gb10-01/receipt-gb10/rates.json) | 34.48 | 98.6 | 35.42 |
| [Transformers 원본](gb10-01/receipt-gb10/reference.json) | 13.59 | 251.0 | 13.97 |
| [KREW 무손실 직접 생성](gb10-01/receipt-gb10/lossless-plus.json) | 37.55 | 190.5 | 39.78 |
| [KREW 무손실 MTP7](gb10-01/receipt-gb10/lossless-plus.json) | 68.82 | 187.2 | 76.52 |
| [KREW W3 직접 생성](gb10-01/receipt-gb10/ring-mid.json) | 60.97 | 89.8 | 63.70 |
| [KREW W3 MTP7](gb10-01/receipt-gb10/ring-mid.json) | 123.40 | 87.9 | 134.82 |

### 질문별 전체 속도와 반복 편차

| 실행 | 산문 | 코드 | 추론 | 세 회차 전체 토큰/초 |
|---|---:|---:|---:|---:|
| Transformers 원본 | 13.59 | 13.61 | 13.58 | 13.60 / 13.58 / 13.61 |
| KREW 무손실 직접 생성 | 37.64 | 37.54 | 37.48 | 37.50 / 37.56 / 37.61 |
| KREW 무손실 MTP7 | 59.58 | 65.47 | 86.70 | 68.71 / 68.96 / 68.78 |
| KREW W3 직접 생성 | 60.84 | 61.09 | 60.99 | 60.87 / 61.02 / 61.02 |
| KREW W3 MTP7 | 104.83 | 130.00 | 141.25 | 123.31 / 123.43 / 123.45 |

각 구성에서 시간을 재기 전에 질문별로 128토큰씩 따로 생성했다. 전체 출력 ID 384개, FP32 로짓 95,354,880개, 7종 캐시 55,974,240개 원소의 비트를 대조했다. 모두 길이 상한에 도달했다. 무손실 두 구성은 Transformers 원본과 일치했다. W3 MTP7은 같은 W3의 직접 생성과 일치했다. 원본과 W3를 비교하면 세 요청 모두 생성 ID와 수신 텍스트가 달라졌다. 양자화로 달라진 출력은 [별도 품질 평가](basalt.md)에서 다룬다. 측정 중에는 기준 로짓을 다시 계산하지 않는다. 모든 요청에서 토큰 ID와 수신 텍스트 해시를 해당 기준과 비교한다.

### 측정 범위와 감사 방법

- **같은 입력을 정하는 기준**은 [공개 질문 세 개](https://github.com/cantkow/TensorFold/blob/305fc6bfc812877408ca70a6a084a65cd9cfe764/tools/receipt_prompts.json)의 원문과 토큰 수다. 산문 41개, 코드 48개, 추론 59개다. KREW는 `enable_thinking=True`와 고정한 Qwen 토크나이저를 썼다. 입력 ID, 문구, 요청 본문은 [해시로 고정](gb10-01/receipt-gb10/reference.json)했다. 상대측의 입력 ID 배열과 템플릿을 모두 대조할 수는 없다. 생각 토큰도 산출량에 포함되므로 128개를 받았다고 최종 답변이 완성됐다고 볼 수 없다.
- **TensorFold**는 [제안자가 공개한 실행 조건](https://github.com/ashhart/TensorFold/issues/10407)에서 EXL3 8bpw와 FP8 PLE를 쓰고, 초안과 TF32 GDN 실험을 껐다. [원자료](https://github.com/cantkow/TensorFold/blob/305fc6bfc812877408ca70a6a084a65cd9cfe764/docs/receipts/flashnext-cuda-gb10/perf-receipt.json)의 ABBA 전체 평균은 초당 31.410 → 35.331토큰(+12.483%)이다. 여기에는 샘플링을 쓴 64토큰 요청도 있다. 위 표는 공개된 마지막 두 회차의 개별 측정 중 그리디 3건만 뽑아 [재집계](gb10-01/receipt-gb10/rates.json)했다. 앞선 두 회차의 개별 시간은 공개 파일에 없다. 네 요청의 토큰과 텍스트는 TensorFold 두 빌드 사이에서 일치했다. 긴 로그확률 검사는 건너뛰었다. 양쪽의 전체 로짓이나 캐시를 비교할 자료는 없다.
- **KREW**는 같은 기기에서 요청을 하나씩 로컬 HTTP 스트림으로 전송했다. 설정마다 세 요청을 한 번씩 예열한 뒤 시작 순서를 순환해 9건을 측정했다. 모델 로드와 그래프 준비는 제외했다. 원본, 무손실 직접 생성, 무손실 MTP7, W3 직접 생성, W3 MTP7 순서로 실행했다. 캐시 용량은 가속 경로에서 2,048이다. MTP7은 7단계까지 초안을 제안하며 수열도 제안할 수 있다. 최종 모델은 매번 전체 어휘를 평가한다.
- **분모**는 두 가지다. 전체 처리량은 총 출력 수를 요청별 경과 시간의 합으로 나눈 값이다. ‘첫 응답 이후’ 열은 [상대측 식](https://github.com/cantkow/TensorFold/blob/305fc6bfc812877408ca70a6a084a65cd9cfe764/tools/perf_receipt.py#L118-L146)에 맞춰 처음 내용이 도착할 때까지의 시간만 분모에서 빼고 첫 토큰까지 분자에 남겼다. TensorFold 경과 시간은 반올림된 개별 속도와 첫 응답 시간으로 복원한 근삿값이다. KREW는 첫 토큰을 분자에서도 뺀 값(`remaining_tps`)과 각 회차를 [별도로 보관](gb10-01/receipt-gb10/summary.json)한다.

### 재현

[코드와 패키지 준비](../../kernels/gb10-qwen4-lowbit/README.md) 후 `kernels/gb10-qwen4-lowbit`에서 실행한다. 체크포인트는 `CKPT`, `ring-mid.safetensors`가 있는 비공개 폴더는 `PRIV`로 지정한다. 서버와 모델은 로컬에서만 실행한다. `receipt_source.py`로 외부 프로그램 실행 없이 고정 리비전의 JSON 두 개를 받아 검산한다.

```bash
WORK=$(mktemp -d)
SOURCE="$WORK/public"
RESULT="$WORK/results"
DATA=../../reports/qwen4-gb10/gb10-01
python -BES receipt_source.py "$RESULT" --source "$SOURCE" --fetch --write
python -B receipt_inputs.py "$CKPT" "$SOURCE"
for profile in reference lossless-plus ring-mid; do
    python -B receipt_http_run.py "$CKPT" "$PRIV" "$DATA" "$SOURCE" "$RESULT" "$profile"
done
python -BES receipt_http_check.py "$RESULT" --inputs "$DATA" --git --write
```

[공개 파일 추출기](../../kernels/gb10-qwen4-lowbit/receipt_source.py)는 질문 묶음과 수치 자료의 고정 해시를 확인한다. 게시자의 신원을 검증하지는 않는다. 저장된 [외부 측정치](gb10-01/receipt-gb10/external.json)와 [내부 측정치](gb10-01/receipt-gb10/summary.json)는 `python -BES receipt_http_check.py --git`으로 네트워크와 가중치 없이 확인할 수 있다.

## DGPP의 FP8 단일 장비 기록과 동시 요청 차이

**Qwen 4로 8개 요청을 동시에 처리할 때 DGPP의 전체 처리량은 203.2~275.7토큰/초다.** [프로젝트의 세부 표](https://github.com/HawkBearPig/dgpp/blob/1d6f36369c654f3bad2c228186f3a15b54274cd1/docs/benchmarks.md#L410)는 대기와 입력 처리를 포함한다. 디코딩에 든 시간만 분모로 쓰면 209.0~287.0토큰/초가 된다. [README 요약](https://github.com/HawkBearPig/dgpp/blob/1d6f36369c654f3bad2c228186f3a15b54274cd1/README.md#L71)의 197~279와는 반올림만으로 맞지 않아, [프로젝트가 우선하는 문서](https://github.com/HawkBearPig/dgpp/blob/1d6f36369c654f3bad2c228186f3a15b54274cd1/README.md#L100)의 값을 사용했다.

[측정 조건](https://github.com/HawkBearPig/dgpp/blob/1d6f36369c654f3bad2c228186f3a15b54274cd1/docs/benchmarks.md#L32)은 DGX Spark 1대, 전문가·밀집 투영·출력층과 KV에 FP8, n-gram 메모리 매핑, 8슬롯, MTP2다. [고정 기록](gb10-01/dgpp.json)에서 장비 두 대의 결과는 제외했다. [각 구간](https://github.com/HawkBearPig/dgpp/blob/1d6f36369c654f3bad2c228186f3a15b54274cd1/docs/benchmarks.md#L606)은 256토큰을 상한으로 다섯 유형을 세 번씩 측정해 유형별 중앙값의 최솟값과 최댓값을 취했다. 같은 입력을 몇 번 반복했을 때의 산포는 알 수 없다.

| 동시 요청 | 디코딩 토큰/초 | 요청 전체 토큰/초 |
|---:|---:|---:|
| 1 | 75.8~108.6 | 73.0~103.2 |
| 2 | 97.1~149.8 | 94.3~142.2 |
| 4 | 149.8~213.7 | 145.4~204.0 |
| 8 | 209.0~287.0 | 203.2~275.7 |

[한 요청의 디코딩](https://github.com/HawkBearPig/dgpp/blob/1d6f36369c654f3bad2c228186f3a15b54274cd1/docs/benchmarks.md#L706)은 산문 77.1, 코드 93.3, JSON 108.6, 수학 92.8, 대화 75.8토큰/초였다. 유형별 중앙값의 산술평균은 89.52다. 같은 토큰 수씩 만든다고 가정한 조화평균은 87.93이다. 원본 요청별 길이와 소요 시간이 공개되지 않아 실제 합산 속도는 계산하지 않았다. [초안 없는 기준](https://github.com/HawkBearPig/dgpp/blob/1d6f36369c654f3bad2c228186f3a15b54274cd1/docs/benchmarks.md#L752)은 50.8~51.0토큰/초다.

[우리의 8요청 HTTP 실험](localai.md#동시-48요청에서-mtp로-한-번에-여러-토큰-검증하기)에서는 512토큰 입력, 128토큰 출력, MTP1에서 첫 토큰을 포함한 합계가 W3 199.05, BF16 121.35토큰/초였다. 이 조건의 W3 값은 위의 8요청 범위 아래에 있다. 가중치와 초안, 길이, 요청 유형이 모두 다르므로 숫자만으로 커널 성능 순위를 정하기 어렵다. [반복 필드가 많은 긴 JSON](spark-1024.md)에서 얻은 최고 처리량도 이 표의 JSON과 별도로 본다.

### 초안을 쓰는지와 동반 요청이 있는지는 따로 검사해야 한다

[정답 수](https://github.com/HawkBearPig/dgpp/blob/1d6f36369c654f3bad2c228186f3a15b54274cd1/docs/benchmarks.md#L941)는 HumanEval 152/164, GSM8K 294/300, 스키마 추출 100/100으로 보고됐다. [답변 길이 상한으로 끝난 다섯 건](https://github.com/HawkBearPig/dgpp/blob/1d6f36369c654f3bad2c228186f3a15b54274cd1/docs/benchmarks.md#L614)은 재시도에서 맞힌 것을 정답 수에 더하지 않았다. 공개 집계에서 읽은 수치다. KREW의 450문항이나 HumanEval+ 재채점과는 문제가 다르다.

[DGPP 모델 카드](https://github.com/HawkBearPig/dgpp/blob/1d6f36369c654f3bad2c228186f3a15b54274cd1/docs/model_cards/Qwen4-35B-A3B-FP8.md#L160)에 따르면 초안을 켜고 끈 15건의 탐욕 생성 기록은 같았으나, [같은 요청을 단독으로 넣을 때와 일곱 요청 옆에 둘 때](https://github.com/HawkBearPig/dgpp/blob/1d6f36369c654f3bad2c228186f3a15b54274cd1/docs/benchmarks.md#L1058)는 달랐다. [당시 검사기](https://github.com/HawkBearPig/dgpp/blob/8ac256def4460ac3bb4bdf23da7eb61b892a2d30/scripts/serve_load.py#L340)는 텍스트와 토큰 수가 같은지 판정한다. 전체 모델이 Python 기준과 같은지는 확인하지 않았다고 명시한다. [Sparkles의 순서 실험과 KREW의 2·4슬롯 검사](sparkles.md#같은-두-요청의-자리를-바꾸면-출력이-달라질까)도 함께 볼 수 있다.

[추출 및 감사 코드](../../kernels/gb10-qwen4-lowbit/dgpp_qwen.py)는 측정에 사용한 커밋의 원본 요청 8개와 [실행 옵션](https://github.com/HawkBearPig/dgpp/blob/8ac256def4460ac3bb4bdf23da7eb61b892a2d30/scripts/serve_campaign.py#L253)을 확인한다. 외부 코드는 실행하지 않는다. 고정한 SHA-256과 일치하는 소스의 구문 트리에서 문자열 배열만 읽는다. 우리 체크포인트에 사용자 메시지 하나, thinking 끔, 생성 접두사를 적용하면 차례로 75·72·79·75·73·77·69·76토큰이다. 이는 외부 서버의 토큰 ID와 같다는 검증이 아니다.

```bash
# kernels/gb10-qwen4-lowbit 에서 오프라인 검산
python3 -BES dgpp_qwen.py
python3 -BES test_dgpp_qwen.py

# 원본과 대조하려면 빈 PEER 경로와 고정한 CKPT를 사용
base=https://raw.githubusercontent.com/HawkBearPig/dgpp
docs=1d6f36369c654f3bad2c228186f3a15b54274cd1
measured=8ac256def4460ac3bb4bdf23da7eb61b892a2d30
mkdir "$PEER"
for f in README.md docs/benchmarks.md docs/model_cards/Qwen4-35B-A3B-FP8.md; do
  curl -fsSL "$base/$docs/$f" -o "$PEER/${f##*/}"
done
for f in serve_load.py serve_campaign.py; do
  curl -fsSL "$base/$measured/scripts/$f" -o "$PEER/$f"
done
python3 -BES dgpp_qwen.py --peer "$PEER"
python -B dgpp_qwen.py --peer "$PEER" --root "$CKPT"
```

## DGPP의 요청 여덟 개를 GB10 한 대에서 함께 실행하기

**KREW에서는 W3와 BF16 각각에서 단독 실행과 동시 실행의 256개 토큰, 로짓, 마지막 캐시가 같았다.** [DGPP가 공개한 요청](https://github.com/HawkBearPig/dgpp/blob/8ac256def4460ac3bb4bdf23da7eb61b892a2d30/scripts/serve_load.py)을 한 번은 원래 순서, 한 번은 역순으로 슬롯에 넣었다. 첫 번째 요청은 앞뒤가 바뀌면서 물리적으로 0번에서 7번으로 이동한다. [두 순서의 실행 기록](gb10-01/dgpp-slots/summary.json)에서 요청별 토큰 확정 순서도 두 경우가 같았다.

| 경로 | 요청 8개 처리 시간 4회(초) | 처리량 합산(tok/s) | 4회 중앙값(tok/s) | 전체 배치의 검증 반복 수 | 첫 요청에서 검증한 횟수 |
|---|---|---:|---:|---:|---:|
| [BF16 무손실](gb10-01/dgpp-slots/lossless-plus.json) | 15.121 / 15.116 / 15.122 / 15.067 | 135.57 | 135.46 | 116 | 102 |
| [W3](gb10-01/dgpp-slots/ring-mid.json) | 8.339 / 8.311 / 8.341 / 8.352 | 245.69 | 245.56 | 120 | 96 |

- [전체 모델 실행](../../kernels/gb10-qwen4-lowbit/dgpp_slots_run.py)은 위의 로컬 템플릿에서 사용자 메시지 하나를 렌더링한 뒤 요청마다 256개씩 생성한다. 입력과 출력 토큰 수는 합쳐서 각각 596개와 2,048개다. 탐욕적 선택으로 MTP3 초안과 248,320개 어휘를 검증했다. 길이를 고정하고 EOS를 선택할 수 있게 했다. 두 모델의 여덟 요청에서 EOS가 먼저 나온 경우는 없었다.
- 먼저 각 요청을 초안 없이 하나씩 실행했다. 원본 [Transformers 검증](gb10-01/dgpp-slots/reference.json)은 0번 요청 한 건이다. 이 요청은 무손실 BF16 단독과 일치했다. 이어서 각 모델의 단독 결과에 두 순서의 동시 결과를 대조했다. 모델별로 **4,096개 ID, FP32 로짓 1,017,118,720개, 마지막 캐시 324,408,320개**에 해당한다. 1·64·128·192·256번째 위치는 추가로 최고 두 점수의 차이와 개별 해시를 남겼다.
- 값을 바꾼 W3 모델은 BF16과 여덟 요청 모두에서 생성 ID와 텍스트 해시가 달랐다. 위의 비트 검사는 각 모델의 가중치를 고정했을 때의 결과다. 내용의 우열을 채점한 검사는 아니다.
- 측정 순서는 정순 → 역순 → 역순 → 정순이다. 모델과 그래프를 준비하고 GPU 메모리에 토큰을 올린 뒤 입력 처리와 생성을 쟀다. 매회 생성 ID와 확정 이력은 그대로인지 확인했다. 모델 로드, 입력 텍스트의 토큰화, HTTP 전송, 텍스트 복원과 로짓 수집은 제외했다. 전체 처리량은 생성량 8,192개를 네 번의 경과 시간 합계로 나눴다.

W3의 245.69토큰/초는 DGPP의 공개 범위 안에 들어간다. DGPP의 203.2~275.7은 **다섯 과제의 HTTP 결과**이고 위의 측정은 **여덟 요청의 모델 내부 시간**이다. 격리 검사에 공개한 문장을 사용해도 벤치마크의 과제 구성과 서버 환경이 같아지지는 않는다. 정밀도, KV 저장, 초안 깊이도 다르다.

### 같은 조건으로 검산하기

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES dgpp_slots_check.py --git
python3 -BES test_dgpp_slots.py
# 앞 절의 PEER 디렉터리와 로컬 ring-mid.safetensors가 있는 PRIV를 사용한다.
# INPUTS는 gb10-01, NEW는 새 출력 디렉터리다.
for k in ring-mid reference lossless-plus; do
    python3 -Bu dgpp_slots_run.py "$CKPT" "$PRIV" "$INPUTS" "$NEW" "$PEER" --profile "$k"
done
python3 -BES dgpp_slots_check.py "$NEW" --inputs "$INPUTS" --git --write
```

[평가한 리비전](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/24bf8b9dfc28f16c107c859ae2ef7dedc1a26b3d)의 네 커널 패키지를 사용한다. 단독·동시 실행이 다른 입력을 쓰거나 요청 순서와 시간 기록이 맞지 않으면 [검산 코드](../../kernels/gb10-qwen4-lowbit/dgpp_slots_check.py)가 중단된다.

## DGPP 요청을 실제 HTTP 스트리밍으로 보냈을 때

**W3는 단독 110.79토큰/초, 8건 합계 246.49토큰/초를 기록했다.** 동시 처리량은 단독의 2.22배였지만 같은 0번 요청의 첫 텍스트는 104.07ms에서 463.86ms로 늦어졌다. BF16은 각각 59.15와 134.60토큰/초였다. 동시에 받는 요청이 많다고 개별 응답이 빨라지는 것은 아니다.

[시험 코드](../../kernels/gb10-qwen4-lowbit/dgpp_http_run.py) · [검산](../../kernels/gb10-qwen4-lowbit/dgpp_http_check.py) · [요약](gb10-01/dgpp-http/summary.json) · [W3](gb10-01/dgpp-http/ring-mid.json) · [BF16](gb10-01/dgpp-http/lossless-plus.json)

| 가중치 | 동시 요청 | 합계 속도 4회(토큰/초) | 전체 토큰/초 | 첫 텍스트 중앙값(ms) | 0번 첫 텍스트 중앙값(ms) | 첫 텍스트 p95(ms) | 전송 간격 p95(ms) | 최장 간격(ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| BF16 | 1 | 59.48 · 58.83 · 58.90 · 59.40 | 59.15 | 200.88 | 200.88 | 230.24 | 42.07 | 44.76 |
| BF16 | 8 | 134.56 · 133.90 · 134.69 · 135.26 | 134.60 | 821.95 | 821.31 | 1149.93 | 127.19 | 679.15 |
| W3 | 1 | 110.66 · 110.40 · 110.80 · 111.30 | 110.79 | 104.07 | 104.07 | 107.20 | 23.63 | 26.93 |
| W3 | 8 | 246.75 · 246.30 · 246.48 · 246.43 | 246.49 | 465.07 | 463.86 | 621.02 | 66.01 | 367.49 |

- **무엇을 보냈나.** [DGPP가 공개한 입력](https://github.com/HawkBearPig/dgpp/blob/8ac256def4460ac3bb4bdf23da7eb61b892a2d30/scripts/serve_load.py)에서 단독은 0번 요청(75토큰), 동시는 여덟 요청(합계 596토큰)을 사용했다. 각 요청에 생각 모드를 끄고 MTP3로 정확히 256개를 생성했다. 지정한 길이 안에 종료 토큰은 없었다. 단독과 8건의 정순을 한 번씩 예열했다. 측정은 단독 → 정순 → 역순 → 단독 → 단독 → 역순 → 정순 → 단독이었다.
- **무엇을 검증했나.** 별도의 대조 실행에서 단독과 두 순서의 동시 실행을 앞 절의 단독·동시 기록에 연결했다. 가중치별 4,352개 토큰에 걸친 ID, 로짓과 최종 캐시의 지문이 모두 일치했다. HTTP 측정에서도 가중치별 36건의 ID 9,216개, 복원한 텍스트와 요청별 사용량을 대조했다. 여덟 건을 함께 실행한 경우에는 각 검증 단계에서 확정한 토큰 수도 이전과 같았다. HTTP 시간 안에 전체 로짓을 복사하거나 기본 모델을 재실행하지 않았다.
- **어디부터 쟀나.** [클라이언트](../../kernels/gb10-qwen4-lowbit/spark_loopback.py) 스레드를 시작할 때부터 마지막 클라이언트가 끝날 때까지다. 로컬 연결, 채팅 형식 적용, 토큰화, 입력 처리, 생성, 문자열 변환, SSE 전송과 종료 처리를 포함했다. 모델과 서버의 준비 시간, 외부 네트워크는 제외했다. 전체 처리량은 생성한 수를 경과 시간의 합으로 나눴다. 첫 텍스트는 각 클라이언트가 요청을 시작한 뒤 처음으로 내용이 있는 이벤트를 읽고 해석한 시점이다. 간격은 각 클라이언트에서 내용이 있는 두 연속 이벤트의 수신 시각 차이다. 한 번에 여러 토큰이 올 수 있다. p95는 정렬 후 95% 위치를 올림했다. 단독 실행의 첫 텍스트 p95는 표본 4개의 최댓값이다.

모델 내부의 앞선 8건 실험과 비교하면 BF16은 135.57 → 134.60토큰/초, W3는 245.69 → 246.49토큰/초였다. 실행 시점과 코드 경로가 달라 이 차이를 HTTP 자체의 비용으로 해석할 수 없다. DGPP의 FP8 HTTP 8건 범위인 [203.2~275.7토큰/초](https://github.com/HawkBearPig/dgpp/blob/1d6f36369c654f3bad2c228186f3a15b54274cd1/docs/benchmarks.md#L1058)에 W3가 들어간다. DGPP가 다섯 과제에서 측정한 값과 여기서 사용한 슬롯 격리용 입력의 구성, 정밀도, 초안 조건은 서로 다르다.

### 로컬 스트리밍 재현

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES dgpp_http_check.py --git
python3 -BES test_dgpp_http.py

# 새 출력 디렉터리를 사용한다. 입력 경로는 앞 절과 같다.
for k in ring-mid lossless-plus; do
    python3 -Bu dgpp_http_run.py "$CKPT" "$PRIV" "$INPUTS" "$NEW" "$PEER" --profile "$k"
done
python3 -BES dgpp_http_check.py "$NEW" --inputs "$INPUTS" --git --write
```

[평가한 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/4d8bc09ccb49e3adc074bb15056104f88e4fde38)에서 실행한다. 서버는 루프백 주소에서 실행 중인 시험에 지정한 요청만 받고 측정 직후 종료된다. 공개 서비스로 사용할 수 있는 범용 API 서버가 아니다.

## 요청 8건의 투영과 상태 갱신을 한 번에 처리하면

**8건 전체의 입력 처리 시간을 W3에서 37.88%, 무손실 BF16에서 27.52% 줄였다.** 각 요청에서 256토큰을 끝까지 생성하면 합계 처리량 변화는 W3 +3.01%, BF16 +2.46%였다. 스트리밍에서는 첫 텍스트 뒤의 중단 시간이 크게 줄었다. 반대로 앞쪽 네 건의 첫 텍스트는 오히려 늦어졌다.

[시험 코드](../../kernels/gb10-qwen4-lowbit/dgpp_prompt_run.py) · [검산](../../kernels/gb10-qwen4-lowbit/dgpp_prompt_check.py) · [요약](gb10-01/dgpp-prompts/summary.json) · [W3 원자료](gb10-01/dgpp-prompts/ring-mid.json) · [BF16 원자료](gb10-01/dgpp-prompts/lossless-plus.json)

### 입력 처리 시간

단위는 밀리초다. 기본은 전문가 계산을 4건씩 묶는다. ‘그룹 8’은 전문가 계산만 8건으로 묶었고, ‘투영’은 어텐션 일부의 행렬 곱도 공유했다. ‘전체’는 투영과 상태 갱신을 모두 공유한 경우다. 마지막 열은 기본에서 전체 8로 바꾼 효과다.

| 가중치 | 기본 | 그룹 8 | 투영 4 | 투영 8 | 전체 4 | 전체 8 | 단축 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 1080.18 | 953.94 | 1006.01 | 847.06 | 934.87 | 782.88 | 27.52% |
| W3 | 585.38 | 539.86 | 495.39 | 437.78 | 416.93 | 363.65 | 37.88% |

### 스트리밍으로 보낸 8건의 응답

같은 실행의 기본값 대비 변화만 계산했다. ‘우세’는 같은 입력 순서끼리 짝지은 네 번 중 합계 시간이 짧았던 횟수다. 처리량 외의 시간 단위는 밀리초다. 첫 텍스트와 두 번째 텍스트는 각 요청을 보낸 시점부터 내용이 있는 첫째·둘째 이벤트를 받기까지 걸린 시간이다.

| 가중치 | 설정 | 합계 토큰/초 | 변화 | 우세 | 첫 텍스트 중앙값 | 첫 텍스트 p95 | 두 번째 중앙값 | 첫째→둘째 간격 p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 기본 | 134.86 | — | — | 825.70 | 1131.53 | 1218.74 | 689.88 |
| BF16 | 4건 공유 | 136.65 | +1.33% | 4/4 | 694.13 | 953.32 | 1031.76 | 583.27 |
| BF16 | 8건 공유 | 138.19 | +2.46% | 4/4 | 793.48 | 900.18 | 911.56 | 123.15 |
| W3 | 기본 | 244.23 | — | — | 466.14 | 621.71 | 673.27 | 363.31 |
| W3 | 4건 공유 | 250.08 | +2.39% | 4/4 | 335.52 | 449.73 | 508.22 | 282.28 |
| W3 | 8건 공유 | 251.59 | +3.01% | 4/4 | 391.31 | 396.07 | 455.97 | 71.02 |

**첫 응답만 보면 처리 순서의 영향이 크다.** 4건씩 처리할 때는 먼저 끝난 네 건의 첫 텍스트를 곧바로 내보낸다. 다음 텍스트를 보내려면 뒤 네 건도 준비돼야 한다. 8건을 한 번에 처리하면 그 대기가 줄어든다. 아래 앞·뒤 구분은 원본 문항 번호가 아니라 처리 순서에 따른다. ‘마지막’은 요청 8개 중 가장 늦은 첫 텍스트의 시간을 매번 구하고 네 번의 중앙값을 냈다. ‘최장 간격’은 모든 전송 구간에서 관측한 최댓값이다.

| 가중치 | 설정 | 앞 네 건 첫 텍스트 중앙값 | 뒤 네 건 첫 텍스트 중앙값 | 앞 네 건 첫 간격 중앙값 | 마지막 첫 텍스트 | 최장 간격 |
|---|---|---:|---:|---:|---:|---:|
| BF16 | 기본 | 553.44 | 1105.45 | 666.37 | 1107.73 | 691.37 |
| BF16 | 4건 공유 | 468.12 | 920.25 | 563.98 | 922.00 | 586.52 |
| BF16 | 8건 공유 | 791.09 | 796.26 | 120.02 | 797.92 | 133.23 |
| W3 | 기본 | 311.35 | 609.52 | 358.16 | 611.01 | 366.58 |
| W3 | 4건 공유 | 230.43 | 445.11 | 278.99 | 446.62 | 282.80 |
| W3 | 8건 공유 | 390.32 | 393.41 | 68.34 | 394.51 | 71.94 |

첫 텍스트 중앙값은 4건 공유에서 가장 짧았다. 8건 공유는 마지막 사용자의 첫 응답과 두 번째 이벤트의 중앙값이 가장 빨랐고 전체 처리량도 높았다.

PyTorch 최대 할당량은 BF16 54.70GiB, W3 30.74GiB였다. 설정마다 프로세스를 새로 띄운 결과는 아니다. 여덟 요청이 이미 모두 준비된 로컬 측정이다. 같은 호스트에서는 일부 구간에서 CPU 검사나 빌드도 진행됐다. 실시간으로 8건을 모으는 대기 비용, 동시성이 낮은 작업과 입력 길이가 크게 다른 작업에는 그대로 적용할 수 없다. [DGPP의 공개 수치](https://github.com/HawkBearPig/dgpp/blob/1d6f36369c654f3bad2c228186f3a15b54274cd1/docs/benchmarks.md#L1058)와는 과제와 정밀도가 달라 직접 순위를 매기지 않는다.

### 어떤 계산을 공유했나

[입력 처리 코드](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/concurrent_mtp.py)의 `Cohort.set_prefill_group`은 이미 준비한 8개 슬롯의 MTP3 디코더를 사용한다. 용량 2,048에 접두어 교차 실행을 끈 경우만 지원한다. 네 요청씩 두 번 처리하는 기본값은 그대로 뒀다. 실험은 앞 절과 같은 [DGPP의 공개 요청](https://github.com/HawkBearPig/dgpp/blob/8ac256def4460ac3bb4bdf23da7eb61b892a2d30/scripts/serve_load.py) 여덟 개로 진행했다. 입력 합계 596토큰에 요청당 256개를 생성한다.

- **그룹 크기**를 8로 바꾸면 전문가 가중치를 여덟 요청이 함께 읽는다. 첫 네 요청도 여덟 요청의 입력 처리가 모두 끝날 때까지 기다려야 한다.
- **투영 공유**는 [Hyper-Connection과 DeltaNet 투영](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/prefill_join.py)을 합쳐 실행한다. 입력 길이에 따라 합산 순서가 달라지는 작은 투영은 요청별로 처리한다. [출력 투영](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/prefill_cut.py)은 33~64토큰에서 512열, 65~96토큰에서 832열마다 BF16 반올림을 유지하고 97~128토큰은 분할하지 않는다.
- **상태 갱신 공유**는 [인과적 합성곱과 DeltaNet 계산](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/prefill_chunk.py)도 함께 실행한다. 캐시와 누적 위치는 요청별로 관리한다. 네 건 또는 여덟 건 모두 64토큰 단위 청크 수가 같을 때만 쓴다. 청크 수가 섞이면 투영만 공유한다. 33~128토큰을 벗어난 요청이 있으면 기존 입력 처리 방식으로 돌아간다.
- BF16 첫 실행은 [동일한 가중치를 무손실로 저장하는 벡터 형식](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/qkv.py)을 입력 검사에서 허용하지 않아 중단됐다. 전용 형식과 각 투영의 모양, 벡터화 여부, 미리 복원한 BF16 행렬을 모두 확인하도록 고쳤다. 코드 변경 전 측정은 이번 집계에서 제외했다.

### 검증과 측정 구간

각 실행 계획을 설치할 때만 합성 입력 세 묶음에서 요청별 은닉값·로짓·캐시를 검증한다. 설정을 유지하면서 처리하는 실제 요청에서는 대조군을 다시 실행하지 않는다. 실험에서는 여섯 설정의 실제 입력도 시간 측정 전에 두 순서로 다시 확인했다.

1. **입력 처리만** 잴 때 정순과 역순에서 세 번씩, 총 여섯 번의 중앙값을 구했다. CUDA를 동기화하고 첫 번째부터 마지막 요청의 입력 처리가 모두 끝날 때까지 잰 값이다. 이 구간은 설정 순서를 고정했으므로 작은 차이는 반복 측정이 필요하다.
2. **전체 생성 검증**은 HTTP에 사용할 세 설정을 정순·역순으로 실행해 가중치별 12,288개 ID, 로짓과 최종 캐시를 [독립 실행 기록](gb10-01/dgpp-slots/summary.json)과 대조했다. BF16과 W3는 서로 다른 기준을 쓴다.
3. **HTTP**는 한 설정당 한 번 예열한 뒤 기본 → 4건 공유 → 8건 공유 순서와 그 반대 순서를 두 차례씩 교대로 측정했다. 각 설정에서 요청 순서는 정순·역순·역순·정순이다. 앞 절과 같은 로컬 SSE 구간에서 모델별 24,576개 ID, 요청별 텍스트와 사용량을 검사했다. 모델 로딩, 설정 변경, 예열, 별도 검증은 처리량에 포함하지 않았다. 각 설정의 첫 텍스트와 다음 텍스트 사이 간격은 요청 32건에서 계산했다. 이벤트 하나에 여러 토큰이 담길 수 있다.

### 공유 실행 재현

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES dgpp_prompt_check.py --git
python3 -BES test_dgpp_prompt.py

# 같은 네 패키지를 빌드한 뒤 앞 절과 같은 입력과 빈 출력 폴더를 쓴다.
for k in lossless-plus ring-mid; do
    python3 -Bu dgpp_prompt_run.py "$CKPT" "$PRIV" "$INPUTS" "$NEW" "$PEER" --profile "$k"
done
python3 -BES dgpp_prompt_check.py "$NEW" --inputs "$INPUTS" --git --write
```

[평가한 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/05594f55c1572fc2c97d689321d210be78f01646)에서는 준비된 코호트에 `set_prefill_group(8, projections="chunk")`를 한 번 호출한다. BF16에는 `"bf16-chunk"`를 쓴다. `set_prefill_group(4)`로 기본 상태를 복원한다. 입력 공유는 명시적으로 선택할 때만 사용한다.

## 모델을 유지한 채 한 줄씩 요청하기

[실행 파일](../../kernels/gb10-qwen4-lowbit/generate_cohort.py)의 `--jsonl`은 4건 또는 8건을 담은 문자열 배열을 한 줄씩 받는다. 첫 줄의 요청 수를 유지해야 한다. 각 묶음의 마지막 응답까지 내보낸 뒤 다음 줄을 읽는다. [입출력 측정 코드](../../kernels/gb10-qwen4-lowbit/cohort_lines_run.py)는 앞의 8개 결과가 모두 도착해야 다음 한 줄을 보낸다. 입력이 끝나기를 기다려 한꺼번에 답하는 경우에는 검사를 통과할 수 없다.

**8건씩 6회, 프로세스 생성부터 종료까지 W3는 70.34초, BF16은 167.21초였다.** 최초 모델 준비, 가중치 형식, 생성된 길이가 다르므로 아래 두 열을 같은 품질에서의 가속 배율로 읽지 않는다.

| 한 프로세스당 48건 | [W3](gb10-01/cohort-lines/ring-mid.json) | [BF16](gb10-01/cohort-lines/lossless-plus.json) |
|---|---:|---:|
| 실제 생성한 토큰 수 | 11,342 | 11,344 |
| 최초 준비, 초 | 19.27 | 58.51 |
| 실행부터 첫 8개 응답을 모두 받기까지, 초 | 27.37 | 87.46 |
| 이후 5개 묶음 각각의 최단~최장, 초 | 8.08~8.48 | 14.86~15.94 |
| 생성 시간 합계, 초 | 49.81 | 107.13 |
| 생성 구간 처리량, 토큰/초 | 227.70 | 105.89 |
| 준비·입출력·종료 포함, 토큰/초 | 161.26 | 67.84 |

모델별로 한 번 실행했다. ‘최초 준비’는 첫 줄을 읽고 주요 모듈을 불러오는 시점부터 토크나이저, 첫 입력 인코딩, 모델, CUDA 그래프, 합성 입력 검사 준비가 끝날 때까지다. ‘생성’은 묶음마다 입력 ID로 시작해 `generate_queue`가 끝나고 CUDA를 동기화할 때까지다. ‘실행부터’와 ‘종료 포함’은 부모 프로세스에서 측정했다. 측정용 부모의 데이터 확인과 사후 검산은 제외했다. 이 수치로 단일 요청의 첫 토큰 지연을 추정할 수 없다.

- `--join-prefill 8 --projections routes`를 사용했다. 요청마다 최대 256개까지 생성했고 EOS에서 멈췄다. 공개 질문 8개만 보낸 묶음 두 개, 그중 하나를 27토큰 산수 질문으로 교체한 묶음 두 개, 61토큰 한국어 열차 질문으로 교체한 묶음 두 개다. 각각 입력 순서를 뒤집어 다시 보냈다. 27토큰이 섞이면 기존 네 건 단위 경로로 돌아간다. 61토큰이 섞이면 투영은 공유하고 상태 갱신은 분리한다.
- 각 가중치에서 **공개 질문 44건의 ID 11,264개와 텍스트**를 [별도 단독 생성](gb10-01/dgpp-slots/summary.json)과 대조했다. 두 추가 질문은 정방향과 역방향에서 같은 결과였다. 산수 답변은 9토큰, 열차 답변은 W3 30토큰, BF16 31토큰이었다. 이 CLI 시험에서는 매 단계의 로짓과 캐시를 기록하지 않았다. 앞 절의 로짓·캐시 비교는 공개 입력 8개를 사용한 별도 시험이다.

[요약](gb10-01/cohort-lines/summary.json) · [검산](../../kernels/gb10-qwen4-lowbit/cohort_lines_check.py) · [빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/35617a83fc543e93c947c01ad19add1694add7b5/kernels)

```bash
# kernels/gb10-qwen4-lowbit 에서 이전 절과 동일한 자원과 새 출력 폴더를 사용한다.
python3 -BES cohort_lines_check.py --git
python3 -BES test_generate_cohort.py
python3 -BES test_cohort_lines.py
for k in lossless-plus ring-mid; do
    python3 -Bu cohort_lines_run.py "$CKPT" "$PRIV" "$INPUTS" "$NEW" "$PEER" --profile "$k"
done
python3 -BES cohort_lines_check.py "$NEW" --inputs "$INPUTS" --git --write
```

## 길이가 다른 8개 요청의 입력 처리

**같은 W3 가중치로 8건 전체의 입력을 처리하는 시간이 570.80ms에서 334.73ms로 41.36% 줄었다.** 한 요청당 256토큰씩 생성하면 HTTP 처리량은 2.23% 늘었다. 무손실 BF16에서 입력 시간은 29.99% 줄고 HTTP 처리량은 1.59% 늘었다. 두 가중치에서 모두 요청별 단독 실행과 생성 결과가 같았다.

[결과 요약](gb10-01/ragged-cohort/summary.json) · [W3 원자료](gb10-01/ragged-cohort/ring-mid.json) · [BF16 원자료](gb10-01/ragged-cohort/lossless-plus.json) · [코드](../../kernels/gb10-qwen4-lowbit/ragged_cohort_run.py) · [상태와 반올림](../../kernels/gb10-qwen4-attention/PREFILL.md#길이가-다른-요청의-deltanet-상태-유지)

### 어디서 시간이 줄었나

DGPP 질문 4개와 직접 작성한 한국어 질문 4개를 섞었다. 한국어 문항의 주제는 태양광, 대중교통, 인쇄 기술, 바다의 염분이다. 입력 길이는 차례로 75·72·50·75·46·46·69·52토큰, 합계 485토큰이다. 64토큰 단위로 나누면 4건은 한 조각, 나머지는 두 조각이다. 이전 방식은 이 조합에서 입력 투영을 공유해도 DeltaNet 상태 계산은 요청별로 했다. 새 방식은 길이가 다른 12조각을 한 배열에 넣고 요청별 시작점과 끝을 따로 기록한다. 30개 DeltaNet 층 모두에서 이 경로를 탔는지 검사했다.

| 가중치 | 방법 | 입력 8건 중앙값, ms | 전체 생성 중앙값, 초 | 모델 토큰/초 | HTTP 토큰/초 |
|---|---|---:|---:|---:|---:|
| W3 | 기본 4건 | 570.80 | 10.480 | 195.38 | 195.29 |
| W3 | 기존 공유 8건 | 407.58 | 10.308 | 198.69 | 198.00 |
| W3 | 조각 묶기 4건 | 390.78 | 10.306 | 198.52 | 198.26 |
| W3 | 조각 묶기 8건 | **334.73** | **10.245** | **199.92** | **199.64** |
| BF16 | 기본 4건 | 1,083.74 | 22.091 | 92.72 | 93.13 |
| BF16 | 기존 공유 8건 | 803.73 | 21.871 | 93.73 | 94.61 |
| BF16 | 조각 묶기 4건 | 888.23 | 21.890 | 93.58 | 94.00 |
| BF16 | 조각 묶기 8건 | **758.74** | **21.761** | **94.16** | 94.61 |

새 DeltaNet 처리만 분리해 보려면 두 **8건** 행을 비교한다. 입력 시간이 W3에서 17.87%, BF16에서 5.60% 줄었고 각각 8쌍 모두 빨라졌다. W3에서는 HTTP 처리량도 4쌍 모두 개선됐다(+0.83%). BF16 HTTP는 2승 2패로 사실상 동률이다. 기본 설정에서 전체 생성 시간 중 입력 처리 비중은 W3 약 5.4%, BF16 약 4.9%다. 한 번의 입력 처리로 절약하는 시간은 256토큰을 생성하는 동안 반복되지 않는다.

### 첫 응답을 빨리 받아야 할 때

표의 단위는 밀리초다. 첫 텍스트까지의 시간은 각 자리에서 관찰한 값의 중앙값이다. 마지막 두 열은 각각 32건에서 구한 첫 텍스트까지의 시간과 첫 두 텍스트 사이 간격의 95백분위다. SSE 이벤트에 여러 토큰이 포함될 수 있다.

| 가중치 | 방법 | 앞 4건 첫 텍스트 | 뒤 4건 첫 텍스트 | 첫 텍스트 p95 | 첫 간격 p95 |
|---|---|---:|---:|---:|---:|
| W3 | 기본 4건 | 298.53 | 581.38 | 595.78 | 357.34 |
| W3 | 기존 공유 8건 | 413.28 | 419.41 | 513.18 | 74.68 |
| W3 | 조각 묶기 4건 | **212.57** | 412.29 | 433.54 | 277.42 |
| W3 | 조각 묶기 8건 | 349.70 | **353.39** | **357.10** | **74.45** |
| BF16 | 기본 4건 | 553.71 | 1,090.44 | 1,150.06 | 704.48 |
| BF16 | 기존 공유 8건 | 843.03 | 847.43 | 859.08 | **129.87** |
| BF16 | 조각 묶기 4건 | **466.75** | 925.94 | 1,040.63 | 611.28 |
| BF16 | 조각 묶기 8건 | 769.86 | **774.91** | **826.45** | 133.88 |

앞 네 건의 첫 텍스트가 우선이면 4건씩 조각을 묶는 편이 빨랐다. 8건 공유는 기본보다 앞 네 건이 더 기다리는 대신 뒤쪽 대기와 첫 응답의 p95가 줄었다. 짧은 입력 8건과 고정된 출력 길이를 사용한 한 장비의 결과다. 다른 모델이나 불규칙한 도착 간격에서의 순위를 뜻하지 않는다.

### 동등성 범위와 재현

- 전체 Qwen4-35B-A3B에서 MTP를 붙이기 전의 요청별 생성으로 각 가중치의 기준을 만들었다. 공개 질문 4건은 [기존 별도 실행](gb10-01/dgpp-slots/summary.json)과도 대조했다. BF16과 손실 W3 사이에 같은 답변을 요구하지 않았다.
- 설치 전에 합성 입력 세 묶음으로 새 실행 계획을 검증한다. 실험에서는 별도로 네 설정과 두 순서에서 실제 입력의 은닉값·로짓·캐시를 확인했다. 가중치마다 생성 ID 16,384개와 전체 로짓·최종 캐시가 단독 실행과 같았고, 초안 채택 순서도 기본 방식과 같았다. 일반 추론에서는 매번 기준을 다시 실행하지 않는다.
- 입력은 8회, 모델 전체 생성과 로컬 HTTP는 각각 4회씩 순서와 방법을 교대했다. HTTP는 방법별 1회 예열 뒤 가중치당 32,768개 ID와 텍스트·사용량을 확인했다. 처리량은 전체 토큰 수를 측정 시간의 합으로 나눴다. 준비와 별도 대조 검사는 시간에서 제외했다.
- [평가한 코드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/054c76d7d67dc0161b5268cffa4353105ea46b87)에서 네 패키지를 빌드하고 앞 절과 같은 환경과 빈 출력 폴더를 사용한다. `--join-prefill 8 --pack-chunks`를 선택하거나 준비된 8슬롯 작업자에 W3는 `set_prefill_group(8, projections="ragged")`, BF16은 `set_prefill_group(8, projections="bf16-ragged")`를 한 번 호출한다. 기본 설정은 그대로다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES ragged_cohort_check.py --git
python3 -BES test_ragged_cohort.py
for k in lossless-plus ring-mid; do
    python3 -Bu ragged_cohort_run.py "$CKPT" "$PRIV" "$INPUTS" "$NEW" "$PEER" --profile "$k"
done
python3 -BES ragged_cohort_check.py "$NEW" --inputs "$INPUTS" --git --write
```

[후속 실험에서 64행 조각을 끝까지 계산하고 실제 출력만 기록하는 방법](flat-delta.md)을 시험했다. 485토큰과 12조각을 그대로 사용해 스캔 출력과 이어 붙이기에 필요한 텐서 접근량을 따로 계산했다.

## 길이가 다른 입력을 여러 번 보낼 때 묶음 크기

**생성 속도 차이는 W3에서 0.53%, BF16에서 0.32%였다.** 앞 실험은 여러 입력 처리 방식을 비교했다. 여기서는 `--pack-chunks`를 양쪽 모두 켜고 한 번에 입력을 처리하는 요청 수만 4개에서 8개로 바꿨다. 출력은 항상 여덟 슬롯을 함께 사용했다. BF16의 승패는 실행 순서에 따라 뒤집혔다. 준비 시간까지 포함하면 W3도 두 번 중 한 번만 8개 묶음이 앞섰다.

[빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/096c2e0c456f472511b3aa9843481bcebd98c494/kernels) · [정방향](gb10-01/packed-lines-first/summary.json) · [역방향](gb10-01/packed-lines-second/summary.json) · [두 회차 합산](gb10-01/packed-lines-repeat.json) · [검산](../../kernels/gb10-qwen4-lowbit/cohort_lines_repeat.py)

| 가중치 | 입력 묶음 | 1회 생성 | 2회 생성 | 생성 합산 | 프로세스 전체 합산 |
|---|---:|---:|---:|---:|---:|
| W3 | 4 | 195.06 | 194.56 | 194.81 | 142.57 |
| W3 | 8 | 196.09 | 195.60 | 195.84 | 143.33 |
| BF16 | 4 | 69.49 | 74.60 | 71.95 | 52.76 |
| BF16 | 8 | 72.39 | 71.98 | 72.18 | 52.87 |

단위는 출력 토큰/초다. 매번 새 프로세스에서 여섯 줄을 차례로 처리했다. 생성 열은 작업자가 보고한 여섯 번의 생성 시간, 전체 열은 자식 프로세스를 만들기 직전부터 종료할 때까지의 벽시계를 썼다. 각 합산 열은 두 회차에서 생성한 전체 토큰 수를 두 시간의 합으로 나눴다. 첫 회차는 BF16 4 → W3 8 → W3 4 → BF16 8, 다음은 역순이다. 별도 빌드와 검사 작업을 함께 돌린 [예비 측정](gb10-01/packed-lines/summary.json)에서는 W3가 190.36 → 194.48, BF16이 75.06 → 79.22였다. 예비 측정은 응답 검증에만 포함했다.

- 한 프로세스당 앞 절의 한국어 질문 16건과 DGPP 28건을 각각 256토큰씩 생성했다. 11,264개 ID와 텍스트가 각 가중치의 독립 실행과 일치했다. 추가 질문 네 건은 기존 CLI와 비교했다. 27토큰 질문이 포함된 두 줄은 기존 네 건 처리 경로를 썼다. 이른 종료를 포함한 프로세스당 총생성량은 W3 11,342개, BF16 11,344개였다.
- 12개 프로세스의 응답 576건에서 같은 정밀도와 요청별로 출력 ID, 인쇄된 ID, 본문 해시, 토큰 수, 종료 사유가 일치했다. 4개와 8개 묶음의 속도를 비교하는 실험이다. 가중치가 다른 모델끼리 답변이 같다는 의미는 없다. 이 CLI에서는 [별도 전체 점수·상태 검사](gb10-01/ragged-cohort/summary.json)를 다시 실행하지 않는다.
- W3의 8개 묶음은 두 회차 모두 생성 속도가 0.53% 빨랐다. BF16은 첫 회차 +4.18%, 두 번째 −3.52%다. 두 회차만으로 안정적인 우위를 판단하기 어렵다.

```bash
# 앞 절에서 사용한 입력과 네 패키지를 준비하고 새 경로 NEW를 쓴다.
cd kernels/gb10-qwen4-lowbit
python3 -BES cohort_lines_repeat.py --git
python3 -BES test_cohort_lines_repeat.py
run_set() {
    folder="$NEW/$1"
    shift
    for key in "$@"; do
        python3 -Bu cohort_lines_run.py "$CKPT" "$PRIV" "$INPUTS" "$folder" "$PEER" \
            --profile "${key%-*}" --packed "${key##*-}"
    done
    python3 -BES cohort_lines_check.py "$folder" --inputs "$INPUTS" --packed --git --write
}
run_set packed-lines lossless-plus-8 ring-mid-4 ring-mid-8 lossless-plus-4
run_set packed-lines-first lossless-plus-4 ring-mid-8 ring-mid-4 lossless-plus-8
run_set packed-lines-second lossless-plus-8 ring-mid-4 ring-mid-8 lossless-plus-4
python3 -BES cohort_lines_repeat.py "$NEW" --inputs "$INPUTS" --git --write
```

## 공개 NVFP4와 같은 입력으로 비교한 단일 요청

Pentatonic Labs가 공개한 첫 코드와 일반 글을 같은 길이로 보냈다. 코드와 일반 글 순으로 공개 NVFP4의 단일 요청 기록은 94 / 79토큰/초다. 같은 텍스트를 로컬 HTTP로 보낸 결과는 BF16 104.65 / 65.64, W3 179.81 / 117.09토큰/초였다. [실행을 두 번 시작해 비교한 결과와 저장 비트 수](spark-lengths.md)를 함께 확인할 수 있다.
