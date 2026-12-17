# Bloomery를 포함한 Qwen 4의 GB10 단일 요청 비교

[혼합 모델을 포함한 24개 설정 비교](compare.html) · [기존 18개 실측표](gb10-01/bloomery/paths.csv) · [같은 문항끼리 대조](gb10-01/bloomery/contrasts.csv) · [기본 실행](gb10-01/bloomery/base.json) · [DFlash2 실행](gb10-01/bloomery/df.json)

**Bloomery의 DFlash2를 켜자 450문항의 분당 정답은 34.09개에서 43.97개로 29.0% 늘었다.** **정답 수는 318개에서 310개로 줄었다.** 233개 답변의 생성 토큰열이 달라졌고 5개가 정답으로, 13개가 오답으로 바뀌었다. 이 수치에는 첫 응답을 기다린 시간과 틀린 답변을 생성한 시간까지 들어간다.

[KREW W3](h16-answers.md)와 Bloomery DFlash2는 **각각 310문항을 맞혔지만 서로 다른 60문항에서 한쪽만 정답**이었다. 각 방향이 30건씩이다. 토큰열이 끝까지 같은 답변은 130개였다. W3는 264.11초, Bloomery DFlash2는 423.03초가 걸렸다. 가중치, 실행 방식과 측정 경계가 달라 이 차이를 특정 커널에 귀속할 수 없다.

![450문항을 한 번에 한 요청씩 처리한 속도, 정답 수와 BF16 토큰열 일치 수](gb10-01/bloomery/paths.svg)

## 첫 응답과 오답 시간까지 포함한 450문항

[정답과 응답 지연](gb10-01/bloomery/summary.csv) · [문항별 변화와 재표집 구간](gb10-01/bloomery/comparisons.json) · [같은 장비의 다른 구현](community.md)

| 선택한 설정 | 정답 / 450 | 생성 토큰 | 전체 초 | 토큰/초 | 정답/분 | 원본과 같은 토큰열 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformers BF16 | 306 | 27,589 | 2,295.32 | 12.02 | 8.00 | 450 |
| KREW 무손실 | 306 | 27,589 | 400.34 | 68.91 | 45.86 | 450 |
| KREW W3 | 310 | 29,752 | 264.11 | 112.65 | 70.43 | 144 |
| KREW P4 | 301 | 28,960 | 272.93 | 106.11 | 66.17 | 147 |
| Bloomery 기본 | 318 | 27,025 | 559.69 | 48.29 | 34.09 | 155 |
| Bloomery DFlash2 | 310 | 28,947 | 423.03 | 68.43 | 43.97 | 160 |
| qwengine DFlash2 | 315 | 28,298 | 226.18 | 125.11 | 83.56 | 162 |
| Sparkles DFlash2 | 317 | 27,449 | 213.81 | 128.38 | 88.96 | 158 |
| Hibana fast W3 | 299 | 27,481 | 177.20 | 155.09 | 101.24 | 120 |
| llama.cpp Q4 + MTP | 323 | 27,065 | 355.04 | 76.23 | 54.58 | 156 |

동일한 [450개 입력](holdout.md)을 한 번에 하나씩 처리했다. 원본과 같은 토큰열은 응답에 들어 있는 모든 생성 ID가 일치했다는 뜻이다. 외부 서버에서는 전체 로짓과 캐시를 받지 못하므로 해당 비트의 동등성을 주장할 수 없다. 원본 출력을 보존해야 하는 경우 [전체 위치 로짓을 검증한 KREW 무손실 경로](answer-time.md)를 사용한다. 동시 요청에서의 [50슬롯 처리량](packed-queue.md)은 이 표와 분리했다.

**Bloomery DFlash2의 분당 정답은 W3의 0.624배**였다. 객관식 과목별 구성을 유지하고 같은 수학 문제의 한·영 쌍을 함께 뽑아 350개 단위를 8,192회 재표집한 95% 구간은 0.570~0.683배다. 개별 문항의 처리 시간이 짧았던 쪽이 Bloomery DFlash2인 경우는 35/450이었다. 문항 구성에 따른 범위이며 여러 시점이나 여러 장비의 변동은 담지 않는다.

### Bloomery 기본에서 DFlash2로 바꾼 효과

| 과제 | 정답 | 출력 ID 수 | 전체 초 | 첫 응답 중앙값 ms | 서버 토큰/초 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 한국어 객관식 | 141 → 139 | 2,326 → 2,569 | 81.73 → 85.10 | 175.44 → 191.72 | 61.46 → 70.90 |
| 한국어 수학 | 81 → 77 | 12,514 → 13,334 | 241.65 → 189.80 | 177.21 → 194.33 | 55.91 → 78.28 |
| 영어 수학 | 96 → 94 | 12,185 → 13,044 | 236.31 → 148.13 | 176.34 → 191.45 | 55.76 → 101.26 |
| 전체 | 318 → 310 | 27,025 → 28,947 | 559.69 → 423.03 | 176.61 → 192.40 | 56.28 → 86.31 |

객관식 250건에 쓴 시간은 3.37초 늘고 첫 응답도 느려졌다. 영어 수학에서는 88.18초, 한국어 수학에서는 51.85초가 줄었다. 답이 짧아 첫 응답이 중요한 경우와 긴 답이 필요한 경우의 성능 차이가 크다.

DFlash2는 서버 집계 기준으로 후보 35,788개 중 17,291개를 채택했다. 오답에 쓴 시간은 126.24초에서 133.82초로 바뀌었다. 두 모드 각각에서 실험 시작과 끝에 똑같은 확인 요청을 넣었고, 64개 출력 ID가 해당 모드 안에서 일치했다.

## 64토큰만 보았다면 놓쳤을 차이

[두 모드의 위치별 원자료](gb10-01/bloomery/splits.json) · [두 구현과 다섯 설정의 분기 위치](gb10-01/bloomery/nvfp4-splits.csv) · [위치별 정답 변화](gb10-01/bloomery/nvfp4-changes.csv)

첫 생성 토큰을 1로 셌다. Bloomery 기본과 DFlash2는 450문항 중 **217개 토큰열이 같았다.** 바뀐 233건에서 처음 다른 위치는 최소 1, 중앙값 2, 최대 142였다. 64토큰까지 비교하면 15건을 놓친다. 정오 변화는 기본 모드에서 DFlash2로 바꾸는 방향이다.

| 최초 분기 | 문항 | 오답 → 정답 | 정답 → 오답 | 정오 유지 |
| --- | ---: | ---: | ---: | ---: |
| 처음부터 끝까지 같음 | 217 | 0 | 0 | 217 |
| 첫 번째 | 97 | 5 | 8 | 84 |
| 2~64번째 | 121 | 0 | 5 | 116 |
| 65번째 이후 | 15 | 0 | 0 | 15 |
| 전체 | 450 | 5 | 13 | 432 |

**97문항은 첫 토큰부터 달랐다.** 한국어 객관식 44건, 한국어 수학 23건, 영어 수학 30건이다. [서버의 제안 횟수 설정](https://github.com/midagedev/bloomery/blob/b435038d372a8cc40728c66ae940be84e6b859f6/crates/serve/src/genloop.rs#L3953-L3963)과 [첫 ID 선택](https://github.com/midagedev/bloomery/blob/b435038d372a8cc40728c66ae940be84e6b859f6/crates/serve/src/genloop.rs#L4133-L4175)을 보면 첫 토큰은 프롬프트 마지막 행에서 뽑고, 그 이후에 초안 제안을 받는다. 따라서 이 97건을 초안이 처음 제안한 토큰의 채택 여부로 설명할 수 없다. 아래에서 프리필 경로만 바꿔 이 차이를 재현했다. 각 모드에서 시작과 끝의 64토큰 검사 하나가 반복된 사실은 다른 입력의 재현성을 보장하지 않는다.

[수학 번역쌍을 함께 뽑은 비교](review.md#문항을-바꿔-뽑아도-차이가-남을까)에서 기본 대비 DFlash2의 정답률 차이는 −1.78%p이고 95% 구간은 −3.56~0.00%p였다. 같은 추출에서 분당 정답의 차이는 +9.88개이고 구간은 +7.27~+12.60개였다.

정오가 바뀐 18건 중 13건에서 토큰이 처음부터 달랐다. 양측 McNemar 정확검정의 p값은 0.0963이다. 정답 수 차이는 이 문항들에서 관측한 값이며 다른 문항에 대한 우열을 확정하기 어렵다. 같은 수학 문제를 한·영으로 제시해 정오 사건이 독립이라는 보장도 없다.

### 마지막 입력 토큰의 계산 경로를 맞춘 실험

[실행 전 계획](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/648c2d9a7c8d4e06fde61f344e51dd5452fb372f/reports/qwen4-gb10/bloomery.md#마지막-입력-토큰에-대한-후속-실험) · [소스 변경점](../../kernels/gb10-qwen4-lowbit/bloomery-last-id.diff) · [검사기](../../kernels/gb10-qwen4-lowbit/bloomery_close.py) · [문항별 일치 관계](gb10-01/bloomery/last-id.json) · [집계 CSV](gb10-01/bloomery/last-id.csv)

공식 배포판에서 첫 생성 ID가 달랐던 평가 **97건 중 97건**과 공개 입력 **3건 중 3건**이 마지막 프롬프트 토큰을 계산하는 방식에 따라 바뀌었다. 기본 모드와 DFlash2에서 이 경로를 맞추면 **474건 모두 첫 ID가 같았다.** 첫 토큰까지 관측한 결과다.

[서버 분기](https://github.com/midagedev/bloomery/blob/b435038d372a8cc40728c66ae940be84e6b859f6/crates/gpu-gates/src/bin/shared/serve_seats/qwen38.rs#L4105-L4117)를 보면 DFlash2는 마지막 입력을 한 단계로 따로 처리한다. 기본 모드는 [모델이 허용하면](https://github.com/midagedev/bloomery/blob/b435038d372a8cc40728c66ae940be84e6b859f6/crates/gpu/src/arch/qwen3moe/body38.rs#L5166-L5178) 그 입력도 프롬프트 묶음에 넣는다. [두 계산 방법](https://github.com/midagedev/bloomery/blob/b435038d372a8cc40728c66ae940be84e6b859f6/crates/gpu-gates/src/bind.rs#L3380-L3415)은 동일한 입력에 대해 서로 다른 연산을 호출하며, [구현 설명](https://github.com/midagedev/bloomery/blob/b435038d372a8cc40728c66ae940be84e6b859f6/crates/gpu/src/arch/qwen3moe/body38.rs#L4954-L4965)에 두 경로의 반올림 차이가 명시돼 있다. 이 실험은 계산 경로를 바꿔 첫 선택의 원인을 좁혔다. 특정 연산의 첫 불일치 비트까지 추적하지는 않았다.

같은 커밋을 GB10용 CUDA Rust로 빌드한 뒤, 초안 사용 여부와 마지막 입력 처리 방식을 따로 바꿨다. 기본과 DFlash2 각각에서 묶음 처리와 단일 단계 처리를 실행했다. 한 번에 한 토큰만 요청했다. 네 설정 모두 마지막 호출의 입력 길이(41~341)와 분기를 확인했고, **총 1,896회에서 초안 제안·채택은 모두 0회**였다. 로컬 기본의 묶음 처리와 로컬 DFlash2의 단일 단계 처리는 각 공식 배포판에서 길게 생성한 첫 ID를 각각 474/474건 재현했다.

| 입력 | 건수 | 배포판 차이 | 기본에서 처리 변경 | DFlash2에서 처리 변경 | 둘 다 묶음일 때 차이 | 둘 다 단일일 때 차이 | 서로 바뀐 쌍 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 공개 입력 | 24 | 3 | 3 | 3 | 0 | 0 | 3 |
| 한국어 객관식 | 250 | 44 | 44 | 44 | 0 | 0 | 44 |
| 한국어 수학 | 100 | 23 | 23 | 23 | 0 | 0 | 23 |
| 영어 수학 | 100 | 30 | 30 | 30 | 0 | 0 | 30 |
| 평가 전체 | 450 | 97 | 97 | 97 | 0 | 0 | 97 |

‘서로 바뀐 쌍’은 두 배포판의 첫 ID가 다르고, 각각의 마지막 입력 처리 방식만 반대로 바꾸면 상대 배포판의 첫 ID가 나온 경우다. 공개 기록의 여섯 자리 표시는 배포판 기본·DFlash2, 진단 빌드 기본 묶음·단일, DFlash2 단일·묶음 순서다. 문항 안에서 같은 ID에 같은 번호를 붙였다. `010110`은 서로 바뀐 경우, `000000`은 여섯 개가 모두 같은 경우다. 번호는 문항 사이에서 비교할 수 없다.

### 마지막 입력 처리와 초안의 영향을 분리한 결과

**이 450문항에서는 마지막 입력을 처리하는 방법이 정오 판정이 바뀐 18건을 전부 설명했다.** DFlash2를 단독으로 켜면 묶음 처리에서 6개 출력이 바뀌었고 단일 단계에서는 모두 같았다. 두 경우 모두 정답으로 바뀌거나 오답으로 바뀐 문항이 없었다.

같은 로컬 CUDA Rust 빌드에서 각 설정으로 450문항을 종료 토큰이나 길이 상한까지 한 번씩 생성했다. 실행 순서는 A, C, D, B다. 새 프로세스를 사용했고 원래 배포판에서 측정한 속도와 구별했다. A는 기본 배포판을, D는 DFlash2 배포판을 **각각 450/450건의 전체 생성 ID에서 재현**했다. 인위적으로 바꾼 B와 C도 포함해 1,800건을 원래 토큰열로 다시 채점했다. 아래의 마지막 열은 한 토큰만 요청했을 때와 첫 ID가 같은 건수다. [과제별 속도와 초안 채택 수](gb10-01/bloomery/cross/rates.csv)도 공개했다.

| 설정 | DFlash2 | 마지막 입력 | 정답 | 생성 ID | 전체 초 | 전체 토큰/초 | 분당 정답 | 첫 ID 재현 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [A](gb10-01/bloomery/cross/base-batch.json) | 끔 | 묶음 | 318 | 27,025 | 559.53 | 48.30 | 34.10 | 450 |
| [B](gb10-01/bloomery/cross/base-step.json) | 끔 | 단일 | 310 | 28,947 | 598.95 | 48.33 | 31.05 | 450 |
| [C](gb10-01/bloomery/cross/df-batch.json) | 켬 | 묶음 | 318 | 27,063 | 387.91 | 69.77 | 49.19 | 450 |
| [D](gb10-01/bloomery/cross/df-step.json) | 켬 | 단일 | 310 | 28,947 | 424.61 | 68.17 | 43.80 | 450 |

[두 설정의 차이](gb10-01/bloomery/cross/pairs.csv)를 처음 다른 위치가 첫 토큰인지, 그 뒤인지로 구분했다. ‘얻음 / 잃음’은 오답에서 정답으로, 정답에서 오답으로 바뀐 건수다. 마지막 두 열은 정답률 차이와 분당 정답 수의 비율이며 괄호는 문항을 다시 뽑은 95% 구간이다.

| 비교 | 전체 ID 같음 | 첫 토큰에서 갈림 | 이후에 갈림 | 얻음 / 잃음 | 첫 토큰부터 갈린 문항 중 얻음 / 잃음 | 정답률 차이 %p | 분당 정답 배율 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A → B | 217 | 97 | 136 | 5 / 13 | 5 / 8 | -1.78 (-3.56~0.00) | 0.911 (0.863~0.959) |
| C → D | 214 | 97 | 139 | 5 / 13 | 5 / 8 | -1.78 (-3.56~0.00) | 0.891 (0.837~0.944) |
| A → C | 444 | 0 | 6 | 0 / 0 | 0 / 0 | 0.00 (0.00~0.00) | 1.442 (1.407~1.478) |
| B → D | 450 | 0 | 0 | 0 / 0 | 0 / 0 | 0.00 (0.00~0.00) | 1.411 (1.376~1.445) |
| A → D | 217 | 97 | 136 | 5 / 13 | 5 / 8 | -1.78 (-3.56~0.00) | 1.285 (1.208~1.361) |

- **B → D**에서 첫 ID부터 마지막 ID까지 28,947개가 모두 같았고 598.95초가 424.61초로 줄었다. A → C의 분당 정답 수는 44.2% 늘었다. A → C에서 처음 달라진 [위치](gb10-01/bloomery/cross/positions.json)는 출력 순서로 28, 57, 2, 3, 69, 155번째다. 여섯 문항 중 네 건은 양쪽 다 정답, 두 건은 양쪽 다 오답이다. 묶음 처리의 생성 결과까지 보존해야 할 때 C를 A와 교체할 수 없다.
- **A → B**에서 첫 토큰이 달라진 97건 중 5건을 얻고 8건을 잃었다. 첫 토큰이 같고 뒤에서 달라진 136건에서는 5건을 더 잃었다. 초안 사용을 고정하고 C → D로 비교해도 정오가 바뀐 동일한 문항에서 같은 방향으로 바뀌었다. 네 조건 모두 정답인 문항은 305건, 모두 오답은 127건이었다.
- 마지막 입력 처리 방식의 평균 효과는 −1.78%p(−3.56~0.00), DFlash2의 평균 효과와 두 효과의 상호작용은 각각 0.00%p(0.00~0.00)였다. 평균은 다른 설정 두 수준에서 각각 잰 차이의 산술평균이다. 상호작용은 (D−C)−(B−A)로 계산했다. 판정이 같은 쌍만 다시 뽑으면 모든 표본의 차이가 0이 된다. 새 문항에서도 차이가 없다는 보장은 없다.

[쌍별 분석](gb10-01/bloomery/cross/effects.json)은 객관식 과목별 크기를 유지하고 한·영 수학 번역을 묶은 350개 단위를 8,192회 복원 추출했다. 같은 문항을 같은 횟수만큼 네 설정에 반영했다. 이 구간에는 GPU 상태나 실행 순서의 변동이 포함되지 않는다. 다섯 비교에서 객관식, 한국어 수학, 영어 수학, 수학 양쪽 모두 정답의 네 지표로 쌍별 정확 검정을 했다. 20개 검정의 Holm 보정 p값은 모두 1이었다. 번역 쌍이 들어 있는 450개 판정을 서로 독립으로 간주한 검정은 하지 않았다. 외부 서버에서는 로짓·캐시 비트와 전체 자유 답변의 의미 보존까지 확인할 수 없다.

### 같은 NVFP4 대상 가중치로 구현을 바꾸면

다섯 설정에서 두 개씩 고른 10쌍을 비교했다. 아래는 그중 일부다. 똑같은 단어를 다른 토큰으로 생성해도 ID 비교에서는 차이로 잡힌다. 문항별 정오의 합과 분기 시점은 서로 다른 지표다.

| 비교 | 같은 토큰열 | 64토큰 이내 분기 | 오답 → 정답 | 정답 → 오답 |
| --- | ---: | ---: | ---: | ---: |
| qwengine 기본 → qwengine DFlash2 | 401 | 13 | 0 | 0 |
| Bloomery 기본 → Bloomery DFlash2 | 217 | 218 | 5 | 13 |
| qwengine 기본 → Bloomery 기본 | 169 | 275 | 22 | 19 |
| qwengine DFlash2 → Bloomery DFlash2 | 169 | 276 | 21 | 26 |
| qwengine MTP → Bloomery DFlash2 | 169 | 275 | 21 | 27 |

## 공개 질문에서 512토큰씩 생성하면

[공개 입력 24건](gb10-01/bloomery/public.csv)은 두 모드 모두 12,288개 토큰을 생성했다. 앞의 다섯 속도 열은 첫 응답과 로컬 HTTP를 포함한다. 설정별 한 회차다.

| Bloomery | 코드 8 | JSON 4 | 산문 8 | 추론 4 | 전체 토큰/초 | 서버 토큰/초 | 첫 응답 중앙값 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 기본 | 54.75 | 54.71 | 54.83 | 54.63 | 54.75 | 55.62 | 144.09 |
| DFlash2 | 70.40 | 68.13 | 63.84 | 101.04 | 71.17 | 72.93 | 171.10 |

두 모드에서 24건 모두 생성 토큰열이 달라졌다. 처음 달라진 위치는 최소 1, 중앙값 38.5, 최대 106이었다. 같은 입력의 [qwengine DFlash2](qwengine.md)는 전체 108.69토큰/초, [Sparkles DFlash2와 반복 검색](sparkles.md)은 119.94토큰/초였다. [KREW 무손실](public-panel.md)은 두 회차를 합쳐 66.53토큰/초였다.

## 측정 조건과 해석 범위

대상은 [RadixArk의 Qwen4-35B-A3B NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53)다. [Bloomery v0.4.8](https://github.com/midagedev/bloomery/releases/tag/v0.4.8)의 Linux aarch64 CUDA SM 121a 서버와 대상 파일들의 SHA-256을 검사했다. [실행기](../../kernels/gb10-qwen4-lowbit/bloomery_run.py)와 [조건 검사기](../../kernels/gb10-qwen4-lowbit/bloomery_check.py)로 정수 입력, 종료 토큰, 실제 전달한 샘플링 인자, 프롬프트 재사용 여부와 응답별 시간을 대조했다.

- 모드마다 새 프로세스를 사용해 GB10 한 대에서 한 번에 한 요청을 보냈다. 문맥은 32,768, temperature 0, seed 741, 반복 페널티 1이다. 프롬프트 재사용을 끄고 `BLOOMERY_RESIDENCY=off`로 지정했다. 응답에서 `cache_n=0`을 확인했다. 시작과 끝의 64토큰 재현 요청 두 건은 속도 표에서 뺐다. DFlash2를 먼저 측정하고 기본 모드를 나중에 측정했다. 장비, 온도나 측정 순서에 따른 변동은 추정하지 않았다.
- 첫 토큰을 포함하는 속도는 **정수 토큰 ID 수를 클라이언트 요청 시간의 합으로 나눈 값**이다. 요청마다 로컬 HTTP 전송 직전부터 마지막 종료 이벤트를 받은 순간까지 잰다. 첫 응답은 프롬프트 진행 표시를 제외한 첫 SSE 이벤트 기준이다. [Bloomery 내부 통계](https://github.com/midagedev/bloomery/blob/b435038d372a8cc40728c66ae940be84e6b859f6/crates/serve/src/genloop.rs)는 `predicted_n` 전체와 `predicted_ms`를 쓴다. 첫 토큰을 빼는 [KREW 디코딩](public-panel.md)과 경계가 달라 서버 수치를 별도로 표시한다. KREW와 qwengine은 로컬 함수 호출이다.
- DFlash2는 [RadixArk의 BF16 초안](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8)을 직접 [Q8_0 GGUF로 변환](../../kernels/gb10-qwen4-lowbit/bloomery_draft.py)했다. 20·24·28·32·36번째 층 출력을 연결한다. 행렬은 32개 값마다 배율 하나를 둔 Q8_0, 벡터는 FP32다. [gguf-py](https://github.com/ggml-org/llama.cpp/tree/84bfd4ac407f18f337ba0ec67afac53b8b383d81/gguf-py)로 81개 텐서를 별도로 계산해 이름, 차원, 형식과 모든 바이트가 맞는지 검사했다. 초안은 420,178,880바이트다. 대상의 NVFP4 가중치는 그대로다.
- `BLOOMERY_DRAFT=mtp`를 별도로 시험했으나 이 버전이 해당 체크포인트의 `mtp.layers.0.mlp.experts.down_proj`를 인식하지 못해 서버 시작을 거부했다. 해당 방식을 비교에서 제외했다. 이 조합에 대한 관찰이며 다른 버전 전체에 적용되는 제약으로 해석하지 않는다.
- [개발팀이 공개한 0.4.2 측정](https://github.com/midagedev/bloomery/blob/8eea5f177f7e311efb632b0055669174aefb9f54/docs/numbers.md)은 버전, 문맥과 생성 길이가 다르다. 같은 목표 모델을 쓰더라도 구현, KV 캐시, 초안 형식과 검증 방식이 달라질 수 있다. 출력이 갈린 최초 위치와 정답 변화만으로 부동소수점 연산 하나에 원인을 귀속할 수 없다.

## 재현

`kernels/gb10-qwen4-lowbit`에서 아래 명령으로 이 저장소의 측정 기록과 요약을 확인한다. [오프라인 비교 화면](compare.html)은 저장소를 받은 뒤 브라우저로 연다. 별도 서버가 필요 없다. 기존 18개 설정과 [혼합 모델 세 개](blend4.md)를 함께 볼 수 있다. 각 요청의 완료 시간 중앙값과 P95, 오답에 사용한 총시간도 문항별 시계에서 재계산한다. P95는 시간을 짧은 순서로 정렬하고 문항 수의 95%를 올림한 순번에서 읽는다.

```bash
python -BES bloomery_check.py --git
python -BES qwengine_splits.py --bloomery --git
python -BES qwengine_splits.py --combined --git
python -BES qwengine_paths.py --bloomery --git
python -BES compare_paths.py --git
python -BES bloomery_close.py --git
```

직접 측정하려면 [실험 환경](../../kernels/gb10-qwen4-lowbit/README.md)과 원본 문항 자료를 준비한다. `CKPT`는 [원본 Qwen 4](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8), `TARGET`과 `DRAFT`는 위의 두 RadixArk 스냅샷 경로다. `SUITE`는 [GPUWerk 공개 입력을 정의한 파일](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/bench.py.txt), `PANEL`은 이 저장소의 `reports/qwen4-gb10/gb10-01`이다. `PRIV`와 `RUN`에는 각각 비공개 파일과 새 측정 결과를 둔다. `SERVE`는 릴리스 압축 파일에서 꺼낸 실행 파일이다. `--audit`은 위의 `gguf-py`가 필요하다.

```bash
set -eu
mkdir -p "$PRIV/bloomery" "$RUN"
DF="$PRIV/bloomery/proposal.gguf"
python -B bloomery_draft.py "$DRAFT" "$DF"
python -B bloomery_draft.py "$DRAFT" "$DF" --audit
for mode in df base; do
    python -Bu bloomery_run.py "$CKPT" "$SUITE" "$TARGET" "$DF" "$SERVE" \
        "$PANEL" "$PRIV/bloomery" "$RUN" "$mode"
done
python -B bloomery_check.py "$RUN" --panel "$PANEL" --git --write \
    --regrade "$CKPT" "$PRIV/bloomery" "$SUITE"
python -BES qwengine_splits.py "$RUN" --panel "$PANEL" --bloomery \
    --private "$PRIV/bloomery" --git --write
python -BES qwengine_paths.py "$RUN" --panel "$PANEL" --bloomery --git --write
```

처음 달라진 위치는 공개한 출력 해시만으로 역산할 수 없다. [검사기](../../kernels/gb10-qwen4-lowbit/qwengine_splits.py)는 비공개 토큰열을 주면 해시와 위치를 모두 다시 계산한다. 두 구현의 결과를 합치려면 `$PRIV/qwengine`에도 `$PANEL/qwengine`과 일치하는 토큰 기록을 준비하고 `python -BES qwengine_splits.py "$RUN" --panel "$PANEL" --combined --private "$PRIV" --git --write`로 확인한다. 비공개 기록이 없을 때는 입력·출력 지문, 길이, 모드별 위치 표와 세 설정씩 고른 모든 조합의 공통 접두어 관계를 검사한다.

### 같은 진단 빌드를 쓰는 방법

공식 실행 조건의 모델과 초안을 준비한다. 별도의 깨끗한 [Bloomery 소스](https://github.com/midagedev/bloomery/tree/b435038d372a8cc40728c66ae940be84e6b859f6)에서 실행한다. [MIT 라이선스](https://github.com/midagedev/bloomery/blob/b435038d372a8cc40728c66ae940be84e6b859f6/LICENSE)를 따른다. `LAB`은 KREW 저장소의 `kernels/gb10-qwen4-lowbit` 절대 경로, `REPO`는 Bloomery의 로컬 소스 경로다. Rust 1.99.1, cargo-oxide 0.4.0, LLVM·Clang 21.1.8, CUDA 13.3을 썼다. `CUDA_OXIDE_LLC`는 LLVM 21의 `llc`, `CUDA_HOME`은 CUDA 도구 경로다.

```bash
set -e
cd "$REPO"
rev=b435038d372a8cc40728c66ae940be84e6b859f6
test "$(git rev-parse HEAD)" = "$rev"
git apply --check "$LAB/bloomery-last-id.diff"
git apply "$LAB/bloomery-last-id.diff"
rustup component add rust-src rustc-dev rust-analyzer llvm-tools rustfmt clippy
cargo install --git https://github.com/NVIDIA/cuda-rust.git \
  --rev ab2b6738a729d97db1cde2efa569f8c4cc7f9256 --locked cargo-oxide
bash tools/oxide-backend.sh
bash tools/oxide-host.sh
cargo oxide doctor
export CARGO_TARGET_DIR="$REPO/target"
export CUDA_OXIDE_PTX_DIR="$CARGO_TARGET_DIR/oxide-out"
mkdir -p "$CUDA_OXIDE_PTX_DIR"
BLOOMERY_GIT_COMMIT="$rev" RUSTFLAGS="-C target-cpu=gb10" \
  cargo oxide build --arch sm_121a -- -p bloomery-gpu-gates \
  --features deepseek41,gemma-embedding2,checkpoint --release --locked \
  --bin bloomery-serve-qwen38 --bin oxart_ptxas
EXE="$CARGO_TARGET_DIR/release/bloomery-serve-qwen38"
bash tools/oxart-pack.sh "$EXE" "$CARGO_TARGET_DIR/release/oxart_ptxas"
"$EXE" --help
```

실험한 로컬 실행 파일의 SHA-256은 `9319cccea374675ee97cf95034f14662d1d8e4d37560c191c44e39d0d826a772`이다. 빌드 경로와 호스트 설정이 달라지면 실행 파일의 해시도 달라질 수 있다. 진단용 변경은 마지막 입력 처리의 영향을 분리하는 데 사용했다.

배포판 측정이 끝난 뒤 그때의 `RUN`을 `RELEASE`로 보존한다. `PRIV`는 그대로 사용한다. `DATA`는 배포판을 다시 측정한 기록과 원본 비교 자료를 함께 둔 작업 경로다. 공개된 배포판 기록과 새로 측정한 시간을 섞지 않는다. `SUITE`는 기존 공개 입력 24건, `CKPT`는 Qwen 원본, `TARGET`은 NVFP4 리비전 경로, `DF`는 검증한 Q8_0 초안 파일이다.

```bash
cd "$LAB"
RELEASE="$RUN"
DATA=$(mktemp -d)
mkdir -p "$DATA"/{holdout,bloomery}
cp "$PANEL/public-reference.json" "$DATA/"
cp "$PANEL/holdout/reference.json" "$DATA/holdout/"
cp "$RELEASE"/{base,df,splits}.json "$DATA/bloomery/"
RUN=$(mktemp -d)
python bloomery_close.py "$RUN" --panel "$DATA" --private "$PRIV" --git --write \
  --run "$CKPT" "$SUITE" "$TARGET" "$DF" "$EXE" "$REPO"
python -BES bloomery_close.py "$RUN" --panel "$DATA" --private "$PRIV" --git
# 공개된 비교 기록만 확인할 때
python -BES bloomery_close.py --git
```

같은 빌드로 450문항을 끝까지 검사할 때도 위의 `DATA`, `PRIV`와 새 `last-id.json`을 사용한다. 비공개 토큰과 가중치는 배포하지 않는다.

```bash
cp "$RUN/last-id.json" "$DATA/bloomery/"
CROSS="$DATA/bloomery/cross"
python bloomery_cross.py "$CROSS" --panel "$DATA" --private "$PRIV" --git --write \
  --run "$CKPT" "$TARGET" "$DF" "$EXE" "$REPO"
python bloomery_cross.py "$CROSS" --panel "$DATA" --private "$PRIV" --git --regrade "$CKPT"
python -BES paired_axes.py --panel "$DATA" --git --write
# 공개 지문, 첫 분기 위치, 정오와 시간으로 표 및 구간을 재계산할 때
python -BES bloomery_cross.py --git
python -BES paired_axes.py --git
```
