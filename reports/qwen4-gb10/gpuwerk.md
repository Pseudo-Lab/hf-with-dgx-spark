# GB10에서 요청을 같이 처리할 때 초안의 효과

[같은 장비에서 직접 측정한 단일 요청](matchup.md) · [GSQ-RCO 파일의 실제 크기](gsq.md) · [TensorFold 공개 기록](context.md) · [저장한 수치](gb10-01/gpuwerk/observations.json) · [계산 결과](gb10-01/gpuwerk/summary.json)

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
