# GB10에서 요청을 같이 처리할 때 초안의 효과

[같은 장비에서 직접 측정한 단일 요청](matchup.md) · [GSQ-RCO 파일의 실제 크기](gsq.md) · [SparkModelBench가 공개한 1·2·4·8개 요청의 처리량](spark-panel.md) · [TensorFold 공개 기록](context.md) · [저장한 수치](gb10-01/gpuwerk/observations.json) · [계산 결과](gb10-01/gpuwerk/summary.json)

**한 요청에서 빨라진 설정도 16개를 동시에 처리할 때는 느려질 수 있다.** 예를 들어 12월 6일의 Q4_K_M은 MTP를 켜면 첫 토큰부터 응답이 끝날 때까지의 처리량이 한 요청에서 53.82 → 62.60토큰/초로 늘었고, 동시 16개에서 218.18 → 199.46토큰/초로 줄었다. 같은 날의 FP8은 동시 32개에서 207.23 → 261.82토큰/초로 늘었다. 가중치와 서버를 고정하고 요청 수를 바꿔 봐야 한다.

![GB10에서 요청 수별로 MTP를 켰을 때 처리량이 달라지는 비율. 단일 요청에서는 여섯 조합 모두 증가하고, 동시 16개에서는 세 조합에서 감소한다.](gb10-01/gpuwerk/mtp.svg)

[GPUwerk가 DGX Spark에서 측정한 12월 6일 결과](https://gpuwerk.com/blog/qwen4-35b-a3b-dgx-spark/)와 [ASUS Ascent GX10의 12월 13일 결과](https://gpuwerk.com/blog/qwen4-35b-a3b-gsq-rco-gguf-gb10/)를 공개 실행 기록으로 검산했다. 두 날짜 모두 GB10 한 대를 사용했다. 아래는 모두 **외부 측정**이다. 장치와 소프트웨어 버전이 달라 날짜를 넘겨 전후 차이를 계산하지 않았다.

## 기록에서 다시 계산한 처리량

단위는 토큰/초다. ‘1개 디코딩’은 한 요청에서 첫 토큰 이후의 속도를 평균했다. 뒤의 네 열은 모두 첫 토큰과 대기를 포함하는 **전체 생성량 ÷ 전체 경과 시간**이다. 동시 요청 수는 같은 시점에 처리하는 최대 요청 수다. 마지막 열은 동시 16개에서 회차별 첫 토큰 시간 중앙값을 평균한 초 단위 수치다. 표의 모델 이름은 원본 로그로 연결된다.

| 날짜 | 서버 또는 가중치 | MTP | 1개 디코딩 | 동시 1개 | 동시 4개 | 동시 16개 | 동시 32개 | 16개 첫 토큰(초) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 12/06 | [vLLM FP8](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/qwen4-vllm-fp8.txt) | 끄기 | 31.00 | 30.74 | 81.71 | 149.46 | 207.23 | 0.526 |
| 12/06 | [vLLM FP8](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/qwen4-vllm-fp8-mtp3.txt) | 켜기 | 38.25 | 37.38 | 84.52 | 169.24 | 261.82 | 0.570 |
| 12/06 | [vLLM FP8](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/qwen4-vllm-fp8-mtp3-nothink.txt) | 켜기 · 생각 끄기 | 39.85 | 38.33 | 85.13 | 164.69 | — | 0.602 |
| 12/06 | [llama.cpp Q4_K_M](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/qwen4-lcpp-q4.txt) | 끄기 | 54.65 | 53.82 | 130.10 | 218.18 | — | 1.693 |
| 12/06 | [llama.cpp Q4_K_M](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/qwen4-lcpp-q4-mtp.txt) | 켜기 | 64.45 | 62.60 | 131.23 | 199.46 | — | 1.304 |
| 12/13 | [llama.cpp Q4_K_M](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-13/lcpp-qwen4-q4km.txt) | 끄기 | 56.77 | 55.81 | 133.99 | 224.38 | — | 1.774 |
| 12/13 | [llama.cpp Q4_K_M](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-13/lcpp-qwen4-q4km-mtp.txt) | 켜기 | 67.97 | 65.99 | 138.23 | 215.76 | — | 1.312 |
| 12/13 | [GSQ IQ2_S](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-13/lcpp-qwen4-gsq-iq2-s.txt) | 끄기 | 71.20 | 69.81 | 176.59 | 255.52 | — | 1.708 |
| 12/13 | [GSQ IQ2_S](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-13/lcpp-qwen4-gsq-iq2-s-mtp.txt) | 켜기 | 105.27 | 100.05 | 177.61 | 259.65 | — | 1.091 |
| 12/13 | [GSQ IQ3_S](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-13/lcpp-qwen4-gsq-iq3-s.txt) | 끄기 | 64.80 | 63.58 | 157.18 | 243.88 | — | 1.939 |
| 12/13 | [GSQ IQ3_S](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-13/lcpp-qwen4-gsq-iq3-s-mtp.txt) | 켜기 | 89.90 | 85.88 | 166.46 | 241.08 | — | 1.225 |
| 12/13 | [GSQ IQ3_XXS*](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-13/lcpp-qwen4-gsq-iq3-xxs.txt) | 끄기 | 55.40 | 52.14 | 135.77 | 219.61 | — | 1.938 |
| 12/13 | [GSQ IQ3_XXS*](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-13/lcpp-qwen4-gsq-iq3-xxs-mtp.txt) | 켜기 | 94.87 | 90.30 | 176.15 | 251.21 | — | 1.218 |

- 12월 6일에 각 설정을 두 번, 13일에 세 번 실행했다. 13일의 GSQ는 llama.cpp로 실행했다. 두 날짜의 [첫 번째 실행 스크립트](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/qwen4-run.sh.txt)와 [두 번째 실행 스크립트](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-13/lcpp-queue.sh.txt)에서 vLLM의 생각 끄기 한 설정 외에는 생각 모드를 따로 끄지 않았다.
- IQ3_XXS의 별표는 원저자가 [초안이 꺼진 실행에서 다른 작업의 영향](https://gpuwerk.com/blog/qwen4-35b-a3b-gsq-rco-gguf-gb10/)을 보고했음을 나타낸다. 관측치는 보존했다. 그림의 +73.2%에는 이 영향도 포함될 수 있다.
- 동시 16개에서 IQ2_S는 초안을 켜면 전체 처리량이 1.62% 늘고 첫 토큰 대기는 1.708초에서 1.091초로 줄었다. IQ3_S는 대기가 1.939초에서 1.225초로 줄면서 처리량은 1.15% 줄었다. 사용 목적에 따라 두 지표를 따로 볼 필요가 있다.

## 12개 질문이 64개 요청이 되는 과정

두 날짜의 [측정 코드](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/bench.py.txt)는 SHA-256이 같았다. 파일을 실행하지 않고 구문 트리에서 12개 질문을 꺼내 확인했다. 동시 1개와 4개는 12개를 한 차례 쓴다. 동시 16개는 처음 네 개를 뒤에 더한 16개 묶음을 두 번 쓰고, 동시 32개는 네 번 쓴다. 요청마다 모델과 회차 및 요청 번호가 포함된 첫 줄이 다르다. 긴 동시 요청에서는 첫 네 질문의 비중이 커진다.

13개 설정, 41가지 설정·동시 요청 수 조합, **106개 회차에서 요청 2,160개와 생성 토큰 1,105,285개**를 확인했다. 실패 보고는 0개였다. 생각 끄기 여섯 회차만 512개씩 생성했을 때의 합보다 총 635개 적다. 실제 출력 수를 사용했다. 요약 로그만으로 어느 개별 요청이 일찍 끝났는지는 결정할 수 없다.

[코드](../../kernels/gb10-qwen4-lowbit/gpuwerk_loads.py)는 공개한 시간이 소수 둘째 자리, 처리량이 소수 첫째 자리에서 반올림됐다는 점을 반영한다. 가능한 두 구간이 동시에 성립하는지 정수 연산으로 검산한다. 원문의 회차별 속도 평균도 따로 저장했다. 예를 들어 FP8 MTP의 동시 32개는 262.4와 261.2의 평균으로 261.8이 된다. 전체 65,536토큰과 두 시간 124.87초, 125.44초를 합쳐 계산하면 261.82다.

이 자료로 다른 엔진의 원시 로짓이나 캐시, 문항 정답을 비교할 수 없다. 특히 [KREW의 450문항 실험](packed-queue.md)은 짧은 문항과 자연 종료, 빈 슬롯 재사용을 포함하므로 여기에 있는 수치를 분모로 삼지 않는다.

## 검산

첫 세 명령은 전체 저장소만 있으면 Python 표준 라이브러리로 실행된다. 뒤의 명령은 고정한 17개 공개 파일을 새 임시 디렉터리에 받아 대조한다. 원문 스크립트는 텍스트로만 읽는다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES gpuwerk_loads.py
python3 -BES tests/test_gpuwerk_loads.py
python3 -BES gpuwerk_mtp.py

src=$(mktemp -d)
mkdir "$src/06" "$src/13"
python3 -BES gpuwerk_loads.py --urls | while read -r name url
do
    curl --fail --silent --show-error "$url" -o "$src/$name" || exit 1
done
python3 -BES gpuwerk_loads.py --source "$src"
```

## GB10 한 대에서 동시 32개로 다시 실행하는 기준

위 표의 FP8 MTP가 한 번에 최대 32개를 처리할 때 사용한 **요청 원문과 순서, 태그, 횟수**를 선택했다. 다음 조건은 로컬 처리량을 측정하기 전에 정했다.

- [GPUwerk의 프로그램](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/bench.py.txt)에 공개 로그의 실행 이름 `vllm-qwen4-fp8-mtp3`를 대입해 요청 문자열을 복원했다. 예를 들어 첫 줄은 `[request vllm-qwen4-fp8-mtp3-c32r1n0]`이다. 이름은 프롬프트의 일부다. 로컬 실행기는 KREW CUDA Rust다. 원본 Qwen4의 대화 템플릿에서 생각 모드 설정을 생략했다. 이 구성에서 128개 입력의 ID 해시는 모두 다르며 길이는 65~109토큰, 합계는 10,188토큰이다. 외부 서버 내부의 입력 ID까지 같다는 보장은 없다.
- [캘리브레이션 없는 W3](gsq.md)의 텍스트 모델 전체를 사용한다. 정밀도와 처리량을 따로 확인하기 위해 [앞선 450문항](packed-queue.md)의 동일 파일과 빌드 기준을 검사한다. 원본 BF16과 비교하면 이 양자화는 생성 결과가 바뀔 수 있다. 여기서 요구하는 비트 일치는 같은 W3 가중치로 한 번에 하나씩 생성한 결과에 대한 것이다.
- Qwen4-35B-A3B 40층을 GB10 한 대에 올려 64개씩 두 번 쓴다. 동시에 32개까지 처리하고 빈 슬롯에는 요청 순서대로 다음 입력을 넣는다. 최대 8개씩 프리필을 묶고 디코딩은 32행 어텐션과 전문가 투영, 잔차 혼합을 함께 사용한다. 초안과 문서 재사용은 끈다. 종료 토큰을 허용하고 512개까지 greedy로 생성한다. 어휘 248,320개를 모두 평가한다.
- 시간 측정 전에 각 요청을 독립 실행하고, 같은 32슬롯 구성으로 각 응답의 전체 생성 ID와 FP32 전체 로짓, 마지막 캐시 7종을 대조한다. **슬롯이 다른 요청에 넘어가기 직전**에 최종 상태를 기록한다. 일반 추론에는 대조용 단일 실행과 해시 검사가 없다.
- 측정에서는 ID와 슬롯 배정, 첫 토큰과 마지막 토큰이 나온 단계를 다시 확인한다. 모델 준비와 그래프 생성, 토큰화와 사후 해시 계산은 제외한다. 첫 프리필부터 마지막 생성 ID가 CPU에 도착해 동기화가 끝날 때까지 측정한다. 외부 실행은 HTTP와 스트리밍 비용을 포함했다. 소요 시간에는 서버, 체크포인트 정밀도와 디코딩 방식의 차이가 함께 반영된다.
- 주 지표는 두 회차의 **생성 토큰 합계 ÷ 전체 시간 합계**다. 두 회차의 개별 값과 평균도 공개한다. 65,536토큰을 모두 생성했을 때만 공개 FP8 MTP 수치에 대한 비율을 계산한다. 문항 정답률이나 다른 실행기와의 비트 일치는 이 실험의 지표가 아니다.

### 측정 전 검사

[32슬롯 실행 코드](../../kernels/gb10-qwen4-lowbit/gpuwerk32_run.py)는 CUDA 그래프를 캡처할 때 40개 층의 커널 호출 322개를 [예상 목록](../../kernels/gb10-qwen4-lowbit/gpuwerk32_check.py)과 대조한다. 첫 검사에서는 결합된 입력에만 붙는 `z_`를 출력 투영에도 붙여 비교해 중단됐다. 이름과 순서 검사를 유지한 채 목록을 수정했다. 다시 실행해 호출 322개와 64개 요청의 4토큰 생성을 확인했고 그중 두 요청은 개별 실행의 ID·로짓·캐시와 대조했다. 이 예비 검사는 전체 속도에 합산하지 않는다.
