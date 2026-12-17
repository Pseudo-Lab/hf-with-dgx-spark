# Qwen 4의 산문과 코드, 첫 토큰부터 응답 완료까지

[같은 GB10에서 실행한 공개 구현](matchup.md) · [외부 원자료](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/blob/1d3ee76300210eea93202f0ca38ff0e7fa3f7583/docs/stream-trials-v1.6.0.csv) · [외부 중앙값](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/blob/1d3ee76300210eea93202f0ca38ff0e7fa3f7583/docs/streams-v1.6.0.csv) · [검산한 수치](gb10-01/context/tensorfold.json) · [재계산 코드](../../kernels/gb10-qwen4-lowbit/context_trials.py)

## 서버의 600개 응답 중 무엇을 비교하나

[Haki0x의 TensorFold 1.6.0 기록](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/blob/1d3ee76300210eea93202f0ca38ff0e7fa3f7583/docs/BENCHMARKS.md#one-and-four-streams)에서 Qwen4-35B-A3B-FP8의 산문 514토큰 입력은 혼자 실행하면 디코딩 92.43토큰/초, 첫 토큰까지 포함하면 80.17토큰/초였다. 네 요청이 함께 들어오면 **요청당 디코딩은 51.61토큰/초로 낮아지고 전체 처리량은 162.93토큰/초로 높아졌다.** 전체 시간은 네 요청 중 처음 시작한 시점부터 마지막 응답 완료까지다. 요청당 처리량에 4를 곱해서 구할 수 없다.

해당 자료에는 산문과 코드 각 10개, Qwen4와 다른 체크포인트 AEON4, 동시 요청 1개와 4개, 각 3회가 들어 있다. 총 240개 묶음의 완료 건수와 캐시 재사용 토큰 수, 출력 토큰 수, 겹침 여부, 처리량과 시간의 일관성을 확인했다. 각 묶음의 처리량을 출력 길이 합과 전체 시간에서 다시 계산하고, 각 3회의 중앙값과 양 끝 값을 [집계 CSV](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/blob/1d3ee76300210eea93202f0ca38ff0e7fa3f7583/docs/streams-v1.6.0.csv)와 대조했다.

- 240개 중 42개에서는 네 요청이 모두 함께 생성 중인 구간이 없었다. 해당 구간의 합산 디코딩 속도는 빈칸으로 두었다. 시간당 처리량은 계산할 수 있다.
- 온도 제한 표시가 한 번 이상 기록된 묶음은 44개다. 아래 16행에 해당하는 48개 묶음은 모두 0이었다.
- 실행자가 보고한 토큰·문자열 일치는 같은 체크포인트의 반복과 동시 요청 수 사이에서 확인한 것이다. 체크포인트와 입력을 조합한 40개 중 13개에서는 초안 수가 달랐다. 외부 CSV에는 전체 생성 ID, 로짓과 캐시의 원시 값이 없어 모델을 가로지르는 비트 비교는 할 수 없다.
- [개발자 설명](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/blob/1d3ee76300210eea93202f0ca38ff0e7fa3f7583/docs/BENCHMARKS.md#long-context)의 프리셋 두 가지를 비교한 실험은 집계에서 뺐다. 여기서는 `coding` 설정의 3회 중앙값만 사용했다. 최대 4개 MTP 제안, FP8 KV, BF16 임베딩 등의 조건은 [같은 버전의 환경 설명](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/blob/1d3ee76300210eea93202f0ca38ff0e7fa3f7583/docs/BENCHMARKS.md#stock-qwen4-and-aeon4)에 있다.

## 외부에서 측정한 Qwen4 FP8

모든 요청이 128개 토큰을 생성했고 재사용한 입력 토큰은 없었다. 첫 토큰은 초, 나머지 속도는 토큰/초 단위다. 4개 요청의 디코딩 열은 요청 하나당 속도다.

| 종류 | 입력 토큰 | 동시 요청 | 첫 토큰(초) | 전체 처리량 | 요청당 디코딩 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 산문 | 514 | 1 | 0.222 | 80.17 | 92.43 |
| 산문 | 514 | 4 | 0.615 | 162.93 | 51.61 |
| 코드 | 561 | 1 | 0.238 | 67.54 | 76.61 |
| 코드 | 561 | 4 | 0.657 | 141.52 | 44.06 |
| 산문 | 885 | 1 | 0.276 | 63.51 | 72.94 |
| 산문 | 885 | 4 | 0.750 | 130.59 | 40.95 |
| 코드 | 1,124 | 1 | 0.324 | 65.70 | 78.21 |
| 코드 | 1,124 | 4 | 0.870 | 129.56 | 42.39 |
| 산문 | 2,132 | 1 | 0.503 | 53.71 | 67.29 |
| 코드 | 2,202 | 1 | 0.519 | 58.82 | 76.66 |
| 산문 | 4,170 | 1 | 0.861 | 45.55 | 64.89 |
| 코드 | 4,348 | 1 | 0.889 | 49.07 | 73.92 |
| 산문 | 8,241 | 1 | 1.738 | 36.63 | 72.31 |
| 코드 | 8,708 | 1 | 1.831 | 40.74 | 97.17 |
| 산문 | 16,422 | 1 | 3.347 | 23.97 | 63.68 |
| 코드 | 17,475 | 1 | 3.564 | 26.93 | 106.82 |

## GB10 재측정 전에 정한 기준

주 지표는 **첫 토큰을 포함한 전체 처리량**이다. [같은 공개 텍스트](https://github.com/ivanfioravanti/llm_context_benchmarks/tree/af6d8a42488bbc7686e34b7fb37b609a7e403b65)를 쓴다. 원문을 그대로 토큰화해 보니 각 입력이 외부 기록보다 정확히 9토큰 짧았다. [앞선 실행 설명](https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold/blob/1d3ee76300210eea93202f0ca38ff0e7fa3f7583/docs/OPTIMIZATION_LOG.md#2026-12-14--llm-context-benchmarks-from-05k-to-256k)에는 고정 접두어를 썼다고 적혀 있지만 비교 대상의 접두어 원문과 템플릿 전체는 확인되지 않는다. 우리가 쓴 접두어는 `Input 01 of 20`과 줄바꿈에서 시작해 번호를 12까지 올린다. Qwen의 생성 프롬프트를 붙이고 생각 모드를 끈다. **입력 길이와 본문은 맞췄고 접두어와 입력 ID가 같은지는 알 수 없다.**

- 원본 BF16에서는 Transformers로 40개 텍스트 층의 로짓과 최종 상태를 기록하고 시간을 한 번 잰다. 무손실 CUDA Rust는 이것과 대조한다. [평균 3.965916비트의 channel4](blend4.md)는 동일한 양자화 가중치로 한 토큰씩 생성한 결과와 대조한다. 새 측정에서는 둘 다 생성 ID와 종료, 전체 FP32 로짓 및 마지막 캐시 7종의 비트 일치를 요구한다.
- 단일 요청은 준비된 MTP7과 16개 위치 검증, 답변 안의 [수열 제안](wide-suffix.md), CUDA Rust 상위 128개 선택을 사용한다. 무손실은 전체 어휘와 0.45/0.75를 유지하고 channel4는 초안 72,480행과 0.33/0.60을 쓴다. 생성은 greedy이며 128개 이전에 종료되면 실측 길이와 시간을 남기고 128개를 채운 상대와의 배속은 계산하지 않는다.
- 입력 514~1,124개에는 캐시 2,048칸, 2,132~17,475개에는 32,768칸을 사용한다. 여기에 생성 127칸을 더해도 들어오는 12개 경우를 골랐다. 다음 길이 32,719는 합계 32,846칸이 필요해 제외했다. 이후 내용이나 출력 속도를 보고 골라내지 않는다.
- 입력 길이가 짧은 네 경우에는 4개 요청을 같은 시점에 넣는다. 네 요청에 같은 입력을 넣되 각자 별도 캐시와 위치를 유지한다. 초안을 끄고 배치 크기 4로 실행한다. 프리필의 전문가 작업은 합계 길이 2,048 이내에서 묶는다. 각 슬롯의 출력과 캐시도 단일 요청에 대조한다.
- 로컬 최적화 경로에서는 매번 프리필을 다시 한다. 비트 검사 후 길이 그룹 안에서 순방향, 역방향, 순방향으로 측정해 각각의 중앙값을 낸다. 로딩, 그래프 준비, 토큰화, 출력 검사는 시간 밖이다. 로컬 실행은 프로세스 안에서 토큰 ID가 도착한 시각을 사용하고 외부 서버는 통신도 포함한다. 이 비교에서 보이는 차이에는 모델 정밀도, 초안 방식, 실행기와 측정 경계가 함께 작용한다.

## 외부 기록 다시 계산

저장소 루트에서 첫 명령만 실행하면 네트워크 없이 저장된 결과의 해시를 검사한다. 나머지 명령은 고정된 외부 파일 두 개에서 다시 계산한다. Python 표준 라이브러리와 Git을 사용한다.

```bash
python3 -BES kernels/gb10-qwen4-lowbit/context_trials.py
work=$(mktemp -d)
git clone --filter=blob:none --no-checkout https://github.com/Haki0x/Qwen4-35B-A3B-FP8-DGX-Spark-TensorFold.git "$work/server"
mkdir "$work/data"
for name in stream-trials-v1.6.0.csv streams-v1.6.0.csv; do
    git -C "$work/server" show 1d3ee76300210eea93202f0ca38ff0e7fa3f7583:docs/"$name" >"$work/data/$name"
done
python3 -BES kernels/gb10-qwen4-lowbit/context_trials.py --source "$work"
```
