# 같은 GB10에서 Qwen 4의 속도와 답을 비교하면

**원본 출력을 보존하며 빨라진 것은 확인했다. 세계 최고 속도나 독점적인 기술 우위를 뒷받침할 비교 자료는 부족하다.** 이 결론은 GB10 한 대에서 실행한 Qwen4-35B-A3B 텍스트 40층에 한정한다. 아래에는 같은 장비에서 직접 돌린 결과와 다른 사람이 공개한 실험을 구분했다.

| 질문 | 확인한 범위 |
|---|---|
| BF16 답변을 그대로 얻을 수 있나 | [450개 요청](answer-time.md)에서 생성 ID 27,589개와 모든 위치의 전 어휘 FP32 로짓 6,850,900,480개에 대한 지문이 같았다. 총시간은 **2,295.32 → 400.34초**, 처리량이 5.73배가 됐다. |
| 모델의 마지막 상태도 확인했나 | [다른 과목 1,000문항](new-subjects.md)은 ID·로짓·마지막 캐시를 모두 대조했다. 정답은 628개로 같았고 총시간은 **736.44 → 325.10초**였다. |
| 다른 BF16 구현보다 빠른가 | [GPUwerk 공개 질문 24건](public-panel.md)의 첫 토큰 포함 처리량은 KREW 66.53, veloGB10 BF16·DWarp 39.21토큰/초였다. KREW는 두 번, 상대는 한 번 측정했다. 상대의 생성 ID는 제공되지 않았다. |
| 더 빠른 저비트 구현이 있나 | 같은 24건에서 Hibana fast W3는 **164.32토큰/초**였다. 한 문장도 원본과 생성 ID 전체가 같지 않았다. 정답을 맞혔는지는 아래의 별도 시험에서 평가했다. |

출력 검사는 특정 체크포인트·환경·입력과 탐욕 디코딩 조건의 결과다. 양자화 모델에서는 같은 양자화 가중치로 실행한 기준을 사용한다. 디코더와 초안, 커널을 함께 바꾼 효과를 개별 커널의 속도 향상으로 해석할 수 없다. [추가 CUDA Rust 투영의 기여분](rust.md)은 디코딩 기준 +1.83%였다.

## 같은 450문항에서 누가 더 빨리 정답을 냈나

한국어 객관식 250개와 같은 수학 문제 100개를 한국어·영어로 한 번씩 풀렸다. 순차 요청의 총시간에는 틀린 답변도 넣었다. 생성 길이와 종료 시점이 바뀌므로 처리량을 볼 때에는 정답 수와 걸린 시간을 같이 본다.

| 경로 | 정답 | 총시간(초) | 정답/분 | BF16과 생성 ID 전체 일치 |
|---|---:|---:|---:|---:|
| Transformers BF16 | 306 | 2,295.32 | 8.00 | 450 |
| KREW 무손실 BF16 | 306 | 400.34 | 45.86 | 450 |
| KREW W3 | 310 | 264.11 | 70.43 | 144 |
| KREW Channel4 | 313 | 228.07 | 82.34 | 161 |
| Sparkles H2 + DFlash2 | 317 | 213.81 | 88.96 | 158 |
| Hibana fast W3 | 299 | 177.20 | 101.24 | 120 |
| llama.cpp Q4 + MTP | 323 | 355.04 | 54.58 | 156 |

[구현별 전체 기록](gb10-01/bloomery/paths.csv) · [Channel4 두 번의 측정](expert-widths.md#450문항을-한-요청씩-처리한-결과) · [새로 대조한 결과](gb10-01/competition.json)

### Channel4와 답이 갈린 문항

동일한 입력 ID 해시 450쌍을 확인하고 Channel4의 두 실행에서 각 문항의 시간을 평균했다. 다른 두 구현은 각각 한 번의 측정이다. 열별로 두 구현 중 한쪽에서만 맞힌 문항을 셌다.

| 비교 대상 | 상대만 정답 | Channel4만 정답 | 상대가 더 빨리 끝낸 문항 | 정답률 차이와 95% 구간(%p) | 분당 정답 수의 비율과 95% 구간 |
|---|---:|---:|---:|---:|---:|
| Sparkles DFlash2 | 25 | 21 | 338/450 | +0.89 [−2.00, +4.00] | 1.080 [0.995, 1.174] |
| Hibana fast W3 | 21 | 35 | 361/450 | −3.11 [−6.44, +0.22] | 1.230 [1.130, 1.336] |

Sparkles의 정답이 4개 많았지만, 실제로는 **46개 문항에서 정오가 서로 바뀌었다.** Hibana의 분당 정답 수는 이 표본에서 Channel4보다 약 23% 많았고 총 정답은 14개 적었다. 두 정답률 차이의 구간 모두 0을 포함한다. 비슷한 성능을 보장하려면 허용 가능한 차이부터 정하고 그 범위를 확인하는 별도 실험이 필요하다.

[검산 코드](../../kernels/gb10-qwen4-lowbit/competition.py)는 과목별 표본 수를 유지하고 같은 수학 문제의 두 번역을 함께 뽑았다. 350개 단위를 8,192회 재표집했고 난수 시드는 74119다. 차이는 외부 정답률에서 Channel4 정답률을 뺀 값, 비율은 외부의 분당 정답을 Channel4의 분당 정답으로 나눈 값이다. 비교 대상을 결과 확인 뒤 선택한 탐색적 분석이다. 구간은 문항 구성에 따른 변동만 반영하며, 버전·보드·시각별 변동과 여러 대상을 고른 효과는 포함하지 않는다.

## 공개 서버의 동시 처리량은 별도 기준이다

[SparkModelBench 이전 집계](https://github.com/Enntity/sparkmodelbench/blob/553efb6311599680b8360e5da9fa9331cb9fd1b4/site/data/leaderboard.json)와 [후속 집계](https://github.com/Enntity/sparkmodelbench/blob/2035c6adccb4491143ae83d8b311970d23d8d6ca/site/data/leaderboard.json)에서 전체 실행은 208 → 210건으로 늘었다. Qwen4 계열 82건은 순서와 필드가 모두 같았다. 이 중 74건이 한 대를 사용했고 공통 절차, 패키지별 대표 실행, 세 라운드의 시간 원본과 생성 검사 15개 통과까지 요구하면 [18개가 남는다](spark-panel.md#동시-8요청에서-바뀐-비교-기준).

| 동시 요청 | 이 조건에서 가장 높았던 서버 | 합산 토큰/초 |
|---:|---|---:|
| 1 | [ALDRISE 8.1](https://github.com/Enntity/sparkmodelbench/blob/2035c6adccb4491143ae83d8b311970d23d8d6ca/leaderboard/runs/qwen4-35b-a3b-aldrise-v81/concurrency.json) | 181.263 |
| 2 | [Lex4 MMA21](https://github.com/Enntity/sparkmodelbench/blob/2035c6adccb4491143ae83d8b311970d23d8d6ca/leaderboard/runs/qwen4-35b-a3b-lex4-v3-mma21/concurrency.json) | 226.680 |
| 4 | [Flux 1.3.3](https://github.com/Enntity/sparkmodelbench/blob/2035c6adccb4491143ae83d8b311970d23d8d6ca/leaderboard/runs/qwen4-35b-a3b-theapathy-flux-v133/concurrency.json) | 316.033 |
| 8 | [Alssndr0 5f0f086](https://github.com/Enntity/sparkmodelbench/blob/2035c6adccb4491143ae83d8b311970d23d8d6ca/leaderboard/runs/qwen4-35b-a3b-alssndr0-vllm-5f0f086/concurrency.json) | 482.223 |

[로컬의 같은 길이 8개 요청](spark-local.md#8개-동시-요청에서-프리필을-네-개씩-처리할-때와-한-번에-처리할-때)은 BF16 174.71, W3 299.85토큰/초였다. 직접 디코더를 호출해 라운드마다 네 번의 중앙 시간을 취하고 세 라운드에서 처리량 중앙값을 구했다. 외부 서버는 HTTP에서 세 라운드를 한 번씩 쟀다. 가중치·통신·초안·집계가 달라 KREW를 위 표에 끼워 순위를 매기지 않는다. [32개 동시 요청](spark-http.md)이나 [규칙적으로 반복되는 JSON](spark-1024.md)의 높은 수치도 다른 조건에 일반화할 수 없다.

## 재현

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES competition.py
python3 -BES test_competition.py
# 두 고정 커밋의 site/data/leaderboard.json 파일을 받은 경우
python3 -BES competition.py --indices "$PREVIOUS_JSON" "$CURRENT_JSON"
```

[같은 직렬화 방법](../../kernels/gb10-qwen4-lowbit/spark_receipts.py)으로 82개 레코드를 저장한 결과의 SHA-256은 `e27749df2bafe6bced24bf24da7b06bc602b44be562c620c7e82f98a2ce34c2e`다. GitHub의 인덱스는 모든 구현을 망라하지 않으며, 다른 서버가 BF16 원본과 동일한 전체 로짓과 캐시를 냈는지도 이 인덱스만으로 판단할 수 없다.
