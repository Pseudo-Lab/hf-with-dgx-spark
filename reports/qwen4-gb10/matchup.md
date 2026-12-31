# Qwen 4를 GB10 한 대에서 실행할 때의 속도와 품질

> [같은 공개 질문에 대한 최신 CUDA Rust 결과와 문항별 변화](public-panel.md)
>
> [qwengine 세 모드와 KREW를 포함한 16개 설정의 속도·정답·토큰 일치 비교](qwengine.md)
>
> [Sparkles H2 세 설정과 W3의 실제 450문항 비교](sparkles.md) · DFlash2를 켰을 때 분당 정답 88.96개, BF16과 같은 출력 158/450건

[별도 450회에서 생긴 정오 변화](answer-changes.md) · [전체 수치](gb10-01/matchup.csv) · [질문별 배율과 정오 변화](gb10-01/matchup.json) · [비교 코드](../../kernels/gb10-qwen4-lowbit/matchup.py) · [비트 검사](stream.md) · [외부 엔진의 측정 구간](../../kernels/gb10-qwen4-lowbit/COMMUNITY.md) · [기존 측정과 공개 자료](community.md)

대상은 GB10 한 대에서 실행하는 [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) 계열의 텍스트 디코더다.

<!-- comparison summary -->
**33개 실행 경로**에서 한 번에 한 요청씩 같은 입력 ID로 비교했다. 첫 토큰을 기다린 시간까지 포함해 각 그룹의 처리량이 가장 높았던 결과를 요약했다.

- **원본과 로짓을 검증한 경로**에서 [KREW 무손실 · dfauto](gb10-01/accelerated/lossless-plus/dfauto.json)의 전체 처리량은 **54.16토큰/초**였다. 디코딩 중앙값은 52.33토큰/초, 한국어 첫 줄 정답은 151개, JSON 정답은 21개였다.
- **외부 구현**에서 [Hibana fast W3](gb10-01/community/hibana-fast-12.json)의 전체 처리량은 **164.32토큰/초**였다. 디코딩 중앙값은 157.99토큰/초, 한국어 첫 줄 정답은 130개, JSON 정답은 15개였다.
- **KREW 저비트**에서 [KREW compact-fast · dfauto](gb10-01/accelerated/compact-fast/dfauto.json)의 전체 처리량은 **101.59토큰/초**였다. 디코딩 중앙값은 102.21토큰/초, 한국어 첫 줄 정답은 130개, JSON 정답은 17개였다.

공개 12문항에서 KREW 무손실 · dfauto의 디코딩 속도는 Hibana fast W3 대비 질문별 중앙값 **0.326배**였다. 12문항 중 0문항에서 더 빨랐다. 저비트 목표 모델은 원본과 답이 달라질 수 있다. 구현마다 체크포인트, 반올림 순서와 시간 기록 위치가 다르다. 이 표로 개별 커널의 우열이나 모든 공개 엔진 중 순위를 판단할 수는 없다. 연산 자체의 전후 비교는 [같은 데이터를 넣은 56개 조건](operators.md)에 있다.
<!-- end comparison summary -->

![Qwen 4의 전체 처리량과 별도 정답 수 비교](gb10-01/matchup.svg)

[NVFP4의 초안 적용 전후](community.md#초안을-켜도-같은-답이-나왔는가)에는 같은 대상 모델에서 정답을 잃은 경우와 얻은 경우를 따로 집계했다. [후속 CUDA Rust 교차 실험](rust.md#초안-검색만-바꾼-전체-모델-비교)은 24개 요청을 설정별 네 번 측정해 원본과 동일한 ID로 첫 토큰 포함 61.10토큰/초를 기록했다. 아래 표는 설정별로 한 번 측정한 경로만 비교한다.

## 첫 토큰을 포함한 요청 처리량

[GPUwerk의 공개 질문](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/bench.py.txt) 12개에 서로 다른 접두어를 붙여 두 라운드, 총 24회 실행했다. 기본 생각 모드, greedy, 최대 512토큰, 캐시 재사용 없이 한 건씩 측정했다. 모든 경로의 공개 24회에서 원본과 질문, 태그, 길이, 입력 ID 해시가 모두 일치해야 한다.

- **전체**는 생성 토큰 합계를 요청 시간 합계로 나눈 값이다. 첫 토큰 이후에 남은 토큰들이 도착한 속도는 **디코딩**이며 24회의 중앙값이다. 둘의 단위는 토큰/초다. 집계 방법이 달라 전체가 디코딩보다 높을 수 있다.
- **512**는 길이 한도에 도달한 횟수다. **ID 일치**는 원본과 생성 토큰열 해시, 개수와 종료 조건이 모두 같은 횟수다. 문자열만 받은 경우에는 비워 둔다. ID나 문자열이 같아도 어휘 전체의 로짓이 같은지는 따로 검증해야 한다.
- **한국어**는 [KMMLU](https://huggingface.co/datasets/HAERAE-HUB/KMMLU) 250문항에서 32토큰까지 생성해 첫 줄의 답을 채점한 결과다. **JSON**은 48토큰 안에 완결한 배열 32건 중 정답 수다. 두 과제는 속도 측정에 쓴 질문과 다르다. 움직인 정답은 [짝지은 결과](gb10-01/matchup.json)의 `transitions`에서 확인할 수 있다.

| 경로 | 텍스트 비트 | 첫 토큰(ms) | 디코딩 | 전체 | 512 | ID 일치 | 한국어 | JSON |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Hibana fast W3](gb10-01/community/hibana-fast-12.json) | – | 66.3 | 157.99 | 164.32 | 24 | 0 | 130 | 15 |
| [KREW compact-fast · dfauto](gb10-01/accelerated/compact-fast/dfauto.json) | 3.486 | 111.9 | 102.21 | 101.59 | 24 | 0 | 130 | 17 |
| [veloGB10 VeloQ1 2.26](gb10-01/velo/v226-warp.json) | 3.659 | 121.4 | 103.44 | 101.39 | 24 | – | 146 | 18 |
| [KREW compact-fast · mtp2](gb10-01/accelerated/compact-fast/mtp2.json) | 3.486 | 110.8 | 101.70 | 98.12 | 24 | 0 | 130 | 17 |
| [KREW channel-3 · dfauto](gb10-01/accelerated/channel-3/dfauto.json) | 2.892 | 105.9 | 93.35 | 95.55 | 24 | 0 | 123 | 12 |
| [KREW channel-3 · mtp2](gb10-01/accelerated/channel-3/mtp2.json) | 2.892 | 105.0 | 95.42 | 94.12 | 24 | 0 | 123 | 12 |
| [KREW channel-4 · dfauto](gb10-01/accelerated/channel-4/dfauto.json) | 3.899 | 116.4 | 89.82 | 91.66 | 24 | 0 | 143 | 16 |
| [KREW coupled-4 · dfauto](gb10-01/accelerated/coupled-4/dfauto.json) | 3.899 | 114.7 | 85.89 | 90.87 | 24 | 0 | 140 | 19 |
| [veloGB10 VeloQ1 3.35](gb10-01/velo/v335-warp.json) | 4.441 | 129.2 | 84.47 | 89.25 | 24 | – | 142 | 17 |
| [KREW channel-4 · mtp2](gb10-01/accelerated/channel-4/mtp2.json) | 3.899 | 114.9 | 90.67 | 88.78 | 24 | 0 | 143 | 16 |
| [KREW coupled-4 · mtp2](gb10-01/accelerated/coupled-4/mtp2.json) | 3.899 | 114.6 | 89.07 | 87.96 | 24 | 0 | 140 | 19 |
| [llama.cpp Q4 · MTP Q2](gb10-01/community/gguf-head.json) | 4.739 | 205.0 | 79.90 | 74.94 | 24 | – | 145 | 20 |
| [KREW compact-fast · plain](gb10-01/accelerated/compact-fast/plain.json) | 3.486 | 111.3 | 67.47 | 66.54 | 24 | 0 | 130 | 17 |
| [llama.cpp Q4 · MTP](gb10-01/community/gguf-mtp.json) | 4.739 | 205.4 | 66.98 | 65.76 | 24 | – | 145 | 20 |
| [KREW channel-3 · plain](gb10-01/accelerated/channel-3/plain.json) | 2.892 | 104.3 | 64.07 | 63.35 | 24 | 0 | 123 | 12 |
| [Hibana NVFP4 · DFlash2](gb10-01/community/hibana-7.json) | 6.376 | 85.9 | 57.95 | 63.30 | 24 | 0 | 137 | 18 |
| [vLLM NVFP4 · DFlash2](gb10-01/community/vllm-7.json) | 6.376 | 113.2 | 55.65 | 59.86 | 24 | 0 | 151 | 20 |
| [KREW coupled-4 · plain](gb10-01/accelerated/coupled-4/plain.json) | 3.899 | 114.2 | 60.24 | 59.55 | 24 | 0 | 140 | 19 |
| [KREW channel-4 · plain](gb10-01/accelerated/channel-4/plain.json) | 3.899 | 115.0 | 60.08 | 59.41 | 24 | 0 | 143 | 16 |
| [llama.cpp Q4 · DFlash2](gb10-01/community/gguf-dflash.json) | 4.739 | 201.8 | 55.32 | 58.39 | 24 | – | 145 | 19 |
| [KREW 무손실 · dfauto](gb10-01/accelerated/lossless-plus/dfauto.json) | 12.376 | 199.5 | 52.33 | 54.16 | 24 | 24 | 151 | 21 |
| [KREW compact-fast · classic](gb10-01/community/public-compact-fast.json) | 3.486 | 120.3 | 54.69 | 53.96 | 24 | 0 | 130 | 17 |
| [llama.cpp Q2](gb10-01/community/gguf-q2.json) | 4.014 | 171.3 | 52.52 | 51.57 | 24 | – | 132 | 12 |
| [KREW 무손실 · mtp2](gb10-01/accelerated/lossless-plus/mtp2.json) | 12.376 | 200.0 | 51.38 | 50.82 | 24 | 24 | 151 | 21 |
| [llama.cpp Q4](gb10-01/community/gguf-q4.json) | 4.739 | 180.2 | 49.49 | 48.66 | 24 | – | 144 | 19 |
| [veloGB10 BF16 · DWarp](gb10-01/velo/bf16-warp.json) | 16.000 | 244.2 | 37.09 | 39.21 | 24 | – | 153 | 20 |
| [KREW 무손실 · plain](gb10-01/accelerated/lossless-plus/plain.json) | 12.376 | 200.9 | 33.88 | 33.48 | 24 | 24 | 151 | 21 |
| [vLLM NVFP4](gb10-01/community/vllm-0.json) | 6.376 | 77.1 | 32.77 | 32.67 | 24 | 0 | 144 | 23 |
| [veloGB10 BF16 · MTP](gb10-01/velo/bf16-mtp.json) | 16.000 | 256.4 | 30.40 | 31.45 | 24 | – | 153 | 20 |
| [KREW 무손실 · classic](gb10-01/community/public-lossless-plus.json) | 12.376 | 200.6 | 30.11 | 29.81 | 24 | 24 | 151 | 21 |
| [Hibana NVFP4](gb10-01/community/hibana-0.json) | 6.376 | 92.4 | 29.42 | 29.27 | 24 | 0 | 136 | 19 |
| [veloGB10 BF16](gb10-01/velo/bf16.json) | 16.000 | 217.1 | 22.93 | 22.76 | 24 | – | 153 | 20 |
| [Transformers](gb10-01/public-reference.json) | 16.000 | 340.4 | 12.02 | 11.95 | 24 | 24 | 151 | 21 |


## 같은 질문끼리 비교하기

각 가중치 구성에서 24회의 전체 처리량이 가장 높았던 KREW 경로를 골랐다. 대조군은 전체 처리량이 가장 높았던 외부 경로, 원본, 초안 없는 llama.cpp Q4다. 같은 표본으로 경로를 골랐기 때문에 탐색적 비교다. 각 요청의 KREW 속도를 해당 대조군의 속도로 나눴다. 같은 질문에 붙인 두 태그의 배율을 기하평균하고, 12개 질문의 중앙값을 냈다. 1보다 크면 KREW가 빠르다. 한 문제씩 빼고 다시 계산한 중앙값의 최솟값과 최댓값은 특정 입력의 영향이 큰지 보여 준다. 표본을 늘려 추정한 신뢰구간으로 해석하지 않는다. 정답 차이는 KREW에서 대조군을 뺀 한국어 / JSON 개수다.

| KREW | 대조군 | 디코딩 배율 | 한 문제씩 제외 | 빠른 질문 | 전체 배율 | 정답 차이 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| KREW 무손실 · dfauto | Hibana fast W3 | 0.326 | 0.325–0.326 | 0/12 | 0.331 | 21 / 6 |
| KREW 무손실 · dfauto | Transformers | 4.331 | 4.276–4.386 | 12/12 | 4.276 | 0 / 0 |
| KREW 무손실 · dfauto | llama.cpp Q4 | 1.051 | 1.036–1.066 | 7/12 | 1.048 | 7 / 2 |
| KREW channel-3 · dfauto | Hibana fast W3 | 0.574 | 0.573–0.574 | 0/12 | 0.577 | -7 / -3 |
| KREW channel-3 · dfauto | Transformers | 7.685 | 7.598–7.771 | 12/12 | 7.600 | -28 / -9 |
| KREW channel-3 · dfauto | llama.cpp Q4 | 1.857 | 1.832–1.882 | 12/12 | 1.854 | -21 / -7 |
| KREW channel-4 · dfauto | Hibana fast W3 | 0.548 | 0.545–0.550 | 0/12 | 0.551 | 13 / 1 |
| KREW channel-4 · dfauto | Transformers | 7.459 | 7.388–7.531 | 12/12 | 7.368 | -8 / -5 |
| KREW channel-4 · dfauto | llama.cpp Q4 | 1.808 | 1.790–1.827 | 12/12 | 1.803 | -1 / -3 |
| KREW compact-fast · dfauto | Hibana fast W3 | 0.609 | 0.606–0.612 | 0/12 | 0.620 | 0 / 2 |
| KREW compact-fast · dfauto | Transformers | 8.647 | 8.582–8.712 | 12/12 | 8.505 | -21 / -4 |
| KREW compact-fast · dfauto | llama.cpp Q4 | 2.101 | 2.079–2.123 | 12/12 | 2.086 | -14 / -2 |
| KREW coupled-4 · dfauto | Hibana fast W3 | 0.549 | 0.548–0.551 | 0/12 | 0.554 | 10 / 4 |
| KREW coupled-4 · dfauto | Transformers | 7.281 | 7.034–7.527 | 12/12 | 7.197 | -11 / -2 |
| KREW coupled-4 · dfauto | llama.cpp Q4 | 1.749 | 1.705–1.792 | 12/12 | 1.745 | -4 / 0 |

### 질문 유형별 디코딩 중앙값

| 경로 | 산문 8회 | 코드 8회 | JSON 4회 | 추론 4회 |
| --- | ---: | ---: | ---: | ---: |
| Hibana fast W3 | 146.90 | 174.06 | 160.31 | 273.38 |
| KREW compact-fast · dfauto | 89.45 | 111.24 | 102.68 | 154.95 |
| veloGB10 VeloQ1 2.26 | 84.34 | 109.01 | 109.00 | 159.86 |
| KREW compact-fast · mtp2 | 90.83 | 105.38 | 102.74 | 118.66 |
| KREW channel-3 · dfauto | 82.65 | 94.91 | 96.71 | 151.61 |
| KREW channel-3 · mtp2 | 86.99 | 98.26 | 96.98 | 112.46 |
| KREW channel-4 · dfauto | 80.78 | 93.51 | 89.36 | 141.92 |
| KREW coupled-4 · dfauto | 82.98 | 95.94 | 86.73 | 141.86 |
| veloGB10 VeloQ1 3.35 | 80.48 | 88.70 | 89.75 | 137.49 |
| KREW channel-4 · mtp2 | 81.92 | 93.35 | 90.89 | 104.28 |
| KREW coupled-4 · mtp2 | 82.24 | 92.09 | 88.29 | 106.02 |
| llama.cpp Q4 · MTP Q2 | 68.51 | 78.29 | 82.32 | 98.27 |
| KREW compact-fast · plain | 67.39 | 67.50 | 67.63 | 67.55 |
| llama.cpp Q4 · MTP | 58.54 | 69.68 | 70.77 | 86.99 |
| KREW channel-3 · plain | 64.26 | 64.01 | 64.06 | 64.02 |
| Hibana NVFP4 · DFlash2 | 54.74 | 64.99 | 57.95 | 110.59 |
| vLLM NVFP4 · DFlash2 | 50.65 | 63.35 | 52.70 | 102.30 |
| KREW coupled-4 · plain | 60.23 | 60.20 | 60.22 | 60.36 |
| KREW channel-4 · plain | 60.14 | 60.00 | 60.28 | 60.06 |
| llama.cpp Q4 · DFlash2 | 52.96 | 56.07 | 57.57 | 100.46 |
| KREW 무손실 · dfauto | 48.71 | 53.72 | 55.04 | 85.00 |
| KREW compact-fast · classic | 54.64 | 54.94 | 54.01 | 54.60 |
| llama.cpp Q2 | 52.94 | 52.35 | 52.55 | 51.89 |
| KREW 무손실 · mtp2 | 48.92 | 51.80 | 52.41 | 59.85 |
| llama.cpp Q4 | 49.70 | 49.58 | 49.45 | 49.18 |
| veloGB10 BF16 · DWarp | 35.28 | 38.55 | 39.07 | 64.24 |
| KREW 무손실 · plain | 33.92 | 33.93 | 33.82 | 33.68 |
| vLLM NVFP4 | 32.75 | 32.76 | 32.84 | 32.78 |
| veloGB10 BF16 · MTP | 29.18 | 31.57 | 31.82 | 42.37 |
| KREW 무손실 · classic | 30.20 | 30.03 | 30.05 | 30.04 |
| Hibana NVFP4 | 29.40 | 29.46 | 29.52 | 29.33 |
| veloGB10 BF16 | 22.81 | 22.93 | 22.86 | 23.18 |
| Transformers | 12.06 | 11.94 | 11.99 | 12.07 |

### 출력 길이를 128토큰으로 고정한 경우

생각 모드를 끄고 한국어 질문 49토큰 / 코드 설명 847토큰을 각각 세 번씩 실행했다. 디코딩과 요청 전체 시간은 중앙값이다. 마지막 열은 **같은 구현 안에서 세 번 생성한 출력끼리** 같았는지를 나타낸다. veloGB10은 스트림 문자열 조각을 비교한다. KREW 속도 측정과 별도로 수행한 로짓·캐시 검증은 [전체 모델 결과](stream.md)에 있다.

| 경로 | 디코딩(토큰/초) | 요청 전체(초) | 반복 간 출력 |
| --- | ---: | ---: | ---: |
| Hibana fast W3 | 126.95 / 109.67 | 1.060 / 1.365 | 같음 / 같음 |
| KREW compact-fast · dfauto | 89.56 / 92.25 | 1.522 / 1.802 | 같음 / 같음 |
| veloGB10 VeloQ1 2.26 | 68.24 / 83.06 | 1.970 / 1.793 | 같음 / 같음 |
| KREW compact-fast · mtp2 | 100.19 / 100.16 | 1.369 / 1.692 | 같음 / 같음 |
| KREW channel-3 · dfauto | 112.85 / 95.90 | 1.232 / 1.739 | 같음 / 같음 |
| KREW channel-3 · mtp2 | 108.17 / 95.31 | 1.272 / 1.738 | 같음 / 같음 |
| KREW channel-4 · dfauto | 101.18 / 83.55 | 1.359 / 1.944 | 같음 / 같음 |
| KREW coupled-4 · dfauto | 93.43 / 82.89 | 1.465 / 1.948 | 같음 / 같음 |
| veloGB10 VeloQ1 3.35 | 71.13 / 65.65 | 1.905 / 2.196 | 같음 / 같음 |
| KREW channel-4 · mtp2 | 99.77 / 92.31 | 1.375 / 1.793 | 같음 / 같음 |
| KREW coupled-4 · mtp2 | 93.43 / 94.75 | 1.464 / 1.755 | 같음 / 같음 |
| llama.cpp Q4 · MTP Q2 | 86.76 / 77.08 | 1.592 / 2.123 | 다름 / 다름 |
| KREW compact-fast · plain | 66.72 / 65.68 | 2.006 / 2.374 | 같음 / 같음 |
| llama.cpp Q4 · MTP | 70.82 / 66.89 | 1.920 / 2.389 | 같음 / 같음 |
| KREW channel-3 · plain | 64.53 / 63.18 | 2.065 / 2.409 | 같음 / 같음 |
| Hibana NVFP4 · DFlash2 | 72.51 / 48.36 | 1.828 / 2.836 | 같음 / 같음 |
| vLLM NVFP4 · DFlash2 | 65.68 / 53.71 | 2.007 / 2.613 | 다름 / 다름 |
| KREW coupled-4 · plain | 60.37 / 59.54 | 2.209 / 2.551 | 같음 / 같음 |
| KREW channel-4 · plain | 60.30 / 59.48 | 2.213 / 2.555 | 같음 / 같음 |
| llama.cpp Q4 · DFlash2 | 49.78 / 55.52 | 2.676 / 2.747 | 같음 / 같음 |
| KREW 무손실 · dfauto | 51.86 / 54.66 | 2.638 / 2.925 | 같음 / 같음 |
| KREW compact-fast · classic | 55.45 / 54.65 | 2.398 / 2.779 | 같음 / 같음 |
| llama.cpp Q2 | 51.58 / 51.39 | 2.570 / 2.908 | 같음 / 같음 |
| KREW 무손실 · mtp2 | 55.61 / 52.30 | 2.458 / 3.023 | 같음 / 같음 |
| llama.cpp Q4 | 48.62 / 48.03 | 2.729 / 3.098 | 같음 / 같음 |
| veloGB10 BF16 · DWarp | 36.67 / 32.99 | 3.668 / 4.277 | 같음 / 같음 |
| KREW 무손실 · plain | 34.05 / 33.92 | 3.911 / 4.333 | 같음 / 같음 |
| vLLM NVFP4 | 32.75 / 32.63 | 3.948 / 4.094 | 다름 / 다름 |
| veloGB10 BF16 · MTP | 37.51 / 33.67 | 3.613 / 4.218 | 같음 / 같음 |
| KREW 무손실 · classic | 30.33 / 29.95 | 4.360 / 4.825 | 같음 / 같음 |
| Hibana NVFP4 | 30.93 / 30.78 | 4.178 / 4.335 | 같음 / 같음 |
| veloGB10 BF16 | 25.21 / 24.85 | 5.228 / 5.520 | 같음 / 같음 |
| Transformers | 12.68 / 12.45 | 10.259 / 11.125 | 같음 / 같음 |

## 파일 크기와 실행 옵션

모든 텍스트 실효 비트 수의 분모는 55,518,065,792개다. 전문가, n-gram 표와 압축 부가정보를 포함하고 독립 초안, MTP, 비전, 정수 버퍼는 뺀다. 실행 중의 활성값, 캐시, 재배열한 텐서와 작업공간이 따로 있어 실제 메모리 사용량과 다르다. [GGUF 파일 목록](gb10-01/community/footprint.json)과 [KREW 초안 포함 크기](gb10-01/accelerated/summary.csv)를 함께 제공한다.

### NVFP4와 W3 파일이 담고 있는 비트 수

RadixArk의 [Hibana용 리비전](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7)과 [vLLM용 리비전](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53)에서 가중치 파일 11개씩을 [검사했다](gb10-01/nv-sizes.json). 본체의 마지막 두 파일은 SHA-256이 다르다. 텐서별 저장 크기의 합은 아래처럼 같다. DFlash2의 두 리비전에서 가중치 파일 해시는 같았다. 같은 종류의 NVFP4를 사용해도 엔진별로 체크포인트가 다르므로 엔진 자체만의 속도나 품질 차이로 해석할 수 없다.

| 고정 파일에서 센 범위 | 텐서 바이트 | 비트 / 파라미터 | 계산에 포함한 값 |
| --- | ---: | ---: | --- |
| NVFP4 텍스트 전체 | 44,250,802,436 | 6.37642 | 전문가·n-gram 표·나머지 BF16 가중치 |
| 그중 라우팅 전문가 | 18,119,639,040 | 4.50006 | 4비트 코드·FP8 그룹 스케일·FP32 계수 |
| 별도의 GPTQ 전문가 | 13,212,057,600 | 3.28125 | 3비트 코드·그룹별 U8·행별 FP32 계수 |
| 별도의 DFlash2 | 790,317,568 | 해당 없음 | 초안 BF16 가중치 |

[3비트 GPTQ 경로](https://huggingface.co/prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana/tree/4c786e3ed901beeb9f6b9c5f6fcf13f19f45fb68)는 NVFP4 본체에 별도 전문가 파일 80개를 더한다. 3.28125는 그 80개 파일이 나타내는 전문가만 분모로 한 값이다. 전체 모델이나 최대 실행 메모리에는 적용할 수 없다. [제작자의 설명](https://huggingface.co/prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana/blob/4c786e3ed901beeb9f6b9c5f6fcf13f19f45fb68/README.md)에 따르면 GPTQ 변환에 320개 입력과 373,207토큰을 썼다. 이 경로는 캘리브레이션 없이 가중치만 사용하는 KREW 실험과 구분한다.

### veloGB10의 저장 형식

[같은 엔진 안에서 초안과 답변을 비교한 기록](community.md#velogb10의-초안과-출력-문자열)에서 BF16 세 설정은 282건의 응답 문자열이 일치했다. 이 엔진은 생성 ID를 반환하지 않아 ID 일치 열은 비워 뒀다.

[원본 BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B)과 [VeloQ1 2.26](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw), [VeloQ1 3.35](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ1-3.35bpw)의 [실제 파일](gb10-01/velo-sizes.json)을 검사했다. 두 VeloQ1 이름의 비트 수는 텍스트 전체의 비트 수와 다르다.

| 체크포인트 | 저장된 전문가 비트 | 텍스트 비트 | 텍스트 바이트 |
| --- | ---: | ---: | ---: |
| VeloQ1-2.26bpw | 2.28890 | 3.65926 | 25,394,355,016 |
| VeloQ1-3.35bpw | 3.38936 | 4.44084 | 30,818,326,784 |
| original | 16.00000 | 16.00000 | 111,036,131,584 |

[실행기](../../kernels/gb10-qwen4-lowbit/VELO.md)는 원본 가중치를 쓸 때 n-gram 표만 SSD에서 읽고 BF16 캐시를 사용한다. KREW 무손실 경로는 해당 표까지 장치에 올린다. [원본 Transformers](stream.md)는 CPU 조회다. VeloQ1 두 조건은 k8v4 캐시를 쓴다. 가중치와 캐시의 효과가 섞여 있다.

## 재현과 검토

[가중치와 엔진 준비](../../kernels/gb10-qwen4-lowbit/COMMUNITY.md) · [veloGB10](../../kernels/gb10-qwen4-lowbit/VELO.md) · [KREW 실행](../../kernels/gb10-qwen4-lowbit/STREAM.md) · [별도 평가 설계](evaluation-plan.md)

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES matchup.py
python3 -BES matchup_tables.py
```

두 명령을 순서대로 실행하면 원자료와 집계를 검사한다. 각각에 `--write`를 붙이면 먼저 CSV·JSON·SVG를 만들고 이 문서의 수치 요약과 네 표를 갱신한다. 전체 Git 이력이 있으면 `--git`으로 과거 빌드의 측정 소스도 검사한다. `frontier`는 관측한 전체 처리량, 한국어 정답 수와 JSON 정답 수에서 세 값 모두 같거나 높고 그중 하나 이상 앞선 다른 경로가 없음을 나타낸다. 측정 오차나 메모리 용량, 동등성 수준을 반영한 기준은 아니다. 외부 구현의 전체 시간에는 엔진마다 다른 수준의 래퍼와 로컬 통신 비용이 들어간다.
