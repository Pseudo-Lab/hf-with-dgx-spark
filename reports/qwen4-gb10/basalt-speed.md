# Qwen 4로 JSON 배열 200개 항목을 채우는 데 걸리는 시간

[시간과 배율](gb10-01/basalt-speed/summary.json) · [한 토큰씩 생성한 기준](gb10-01/basalt-speed/scalar.json) · [제안기를 붙인 실험](gb10-01/basalt-speed/mtp.json) · [별도 품질 비교](basalt.md)

**DGX Spark 한 대에서 JSON 200개 항목을 118.18초에서 10.94초로 줄였다.** W3로 Qwen4-35B-A3B 전체를 실행했다. 첫 토큰 이후 61.22→666.64토큰/초, 요청 시작부터 완료까지 61.18→660.74토큰/초다. 이미 MTP와 128행 검증기를 쓰는 설정에서도 주기 탐색만 켰을 때 260.75→666.64토큰/초로 **2.56배** 빨라졌다. 이 차이는 반복 양식이 있는 응답에서 나왔다. 대화와 에세이에서는 주기 탐색을 한 번도 쓰지 않았다.

## 어느 부분이 빨라졌나

| 입력 | W3 단일 토큰 | 기존 수열 16행 | 기존 수열 128행 | 주기 포함 128행 | 주기만 켠 효과 |
|---|---:|---:|---:|---:|---:|
| 자료구조 비교 | 61.78 | 127.14 | 126.59 | 126.94 | +0.27% |
| JSON 배열 | 61.22 | 260.89 | 260.75 | **666.64** | **+155.66%** |
| 에세이 | 61.81 | 104.70 | 104.77 | 104.74 | −0.03% |
| 16K 프리필 | 4,128.16 | 4,128.70 | 4,712.76 | 4,704.68 | −0.17% |

앞 세 행은 첫 토큰 이후의 생성 속도다. 마지막 행은 첫 토큰이 나올 때까지 처리한 입력 토큰 수를 초 단위 시간으로 나눈 값이다. JSON에서 기존 128행 대비 같은 회차끼리의 속도비는 2.560, 2.556, 2.563배다. 첫 토큰은 98.72→98.27ms였다. 한 토큰씩 생성한 기준과의 10.89배에는 MTP와 검증기의 효과도 포함된다.

[제안기](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/wide_suffix.py)는 이번 답에서 이미 확정된 최근 1,536개 ID를 훑는다. 연속된 십진 숫자들을 한 필드로 묶고 고정된 토큰은 그대로 둔다. 같은 양식이 두 주기 반복되면 위치별로 숫자의 증감과 앞자리 0을 따로 계산한다. 예를 들어 네 종류의 분류명이 순환하고 재고 번호와 금액이 서로 다른 폭으로 증가해도 한 번에 다음 여러 줄을 제안할 수 있다. 프롬프트의 정답 규칙, 다른 요청의 응답, 사전에 만든 완성본은 읽지 않는다.

[생성 루프](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/stream.py)는 MTP의 첫 예측과 신뢰도를 확인한 뒤 최대 127개의 제안을 목표 모델에 넣는다. 목표 모델이 같은 ID를 선택한 연속 구간만 받아들이고, 틀린 위치에서는 목표 모델이 고른 ID로 이어 간다. 메모리에 미리 만든 128행 검증 버퍼만으로는 이점이 거의 없었다. JSON에서 실제 검증 횟수가 **871→90회**로 줄었다. 그중 55회는 128행을 사용해 총 6,963개를 진행했다. 이 수에는 회차별 목표 토큰도 들어간다.

## 무엇이 같았나

- 같은 W3 가중치에서 입력 여섯 건의 **9,391개 생성 ID, FP32 로짓 2,331,973,120개, 최종 캐시 729,814,720개 원소**가 일치했다. 별도 검증 실행에서 유한성 및 전 어휘 argmax를 검사하고 64행씩 로짓 원본 바이트를 해시했다. 타이밍 실행에서는 ID와 마지막 캐시 해시, 검증 이력을 비교했다. 측정 중에 기준 PyTorch 모델을 다시 실행하지 않는다.
- [채점 코드](../../kernels/gb10-qwen4-lowbit/basalt_fixtures.py)는 생성 완료 후에만 응답을 읽는다. JSON 배열이 닫혔고, 200개 항목 모두 여섯 필드의 이름, 순서, 자료형, 값이 정확했다. 중복 필드도 허용하지 않았다. 대화와 에세이는 동일한 생성 여부만 검사했다.
- 이 결과는 해당 조건의 탐욕 디코딩에서 기준 W3를 보존한다. W3 자체는 BF16과 다르다. [공개 대화 410건](basalt.md)에서 W3의 다음 토큰 1위 일치율은 90.68%였다.

## 다른 GB10에서 발표된 Basalt 수치

[Maniekang의 DGX Spark 실험](https://huggingface.co/datasets/Maniekang/dgx-spark-qwen4-35b-basalt-bench/blob/e3d5d2b2469e3adc6630a9978a3bb1553df9b1d2/README.md)에서 속도 표를 발췌하고 번역했다([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Basalt 0.7.2의 DFlash 2 활성화 수치로 `--kv int8 --ple-io direct`, 메모리 상주, 3회 평균 ± 표준편차다. 마지막 열은 위의 KREW 중앙값이다.

| 과제 | Basalt NVFP4 | Basalt MXFP8 | KREW W3 |
|---|---:|---:|---:|
| 자료구조 비교 | 101.9 ± 5.3 | 92.4 ± 4.6 | 126.94 |
| JSON 배열 | 246.1 ± 2.2 | 178.0 ± 1.0 | 666.64 |
| 에세이 | 86.3 ± 2.2 | 77.3 ± 3.4 | 104.74 |
| 16K 프리필 | **7,024 ± 222** | 4,956 ± 118 | 4,704.68 |

공개 실험과 생성 입력 ID를 맞췄다. 두 설정 모두 JSON은 온도 0이다. 자료구조와 에세이는 공개 실험의 온도가 0.6이고 여기서는 세 과제 모두 탐욕 디코딩이다. [Basalt의 속도 산식](https://github.com/jesdga95/basalt/blob/c696074aa19b348df8efcdf2ce5da31f3a61293e/src/program/bench_main.cpp#L614)은 생성 개수를 디코딩 시간으로 나눈다. 이쪽은 분자에서도 첫 토큰을 뺀다. 가중치, KV 정밀도, 실제 생성 길이, 반복 수 집계 방식이 달라 각 엔진의 수치를 참고용으로만 병기했다. 길이가 긴 JSON의 비중에 따라 달라지는 종합 순위는 계산하지 않았다.

프리필은 공개 NVFP4가 훨씬 빠르다. 공개 자료의 1위 일치율도 NVFP4 93.61%, MXFP8 95.42%로 W3보다 높다. 빠른 구조화 응답과 낮은 양자화 오차를 동시에 얻으려면 이 두 항목을 함께 봐야 한다.

## 고정한 조건

[Basalt 0.7.2의 입력과 생성 한도](https://github.com/jesdga95/basalt/blob/c696074aa19b348df8efcdf2ce5da31f3a61293e/src/program/bench_main.cpp#L528-L535)를 따랐다. [원본 ID 파일](https://github.com/jesdga95/basalt/tree/c696074aa19b348df8efcdf2ce5da31f3a61293e/data/bench) 네 개의 해시와 [로컬에서 만든 입력의 해시](gb10-01/basalt-speed/scalar.json)를 검사했다. 대화 템플릿으로 다시 감싸지 않는다. 모든 요청은 접두사를 공유하지 않고 순서대로 한 건씩 실행했다. 모델과 그래프가 준비된 시점부터 재며, 모델 로딩·토큰화·검증용 해시·텍스트 변환은 시간 밖이다.

| 과제 | 입력 ID 수 | 최대 생성 | 실제 생성 | 종료 |
|---|---:|---:|---:|---|
| 자료구조 비교 `conv` | 38 | 1,200 | 966 | EOS |
| JSON 배열 `struct` | 98 | 8,192 | 7,230 | EOS |
| 서사시 에세이 `prose` | 19 | 1,200 | 1,099 | EOS |
| 프리필 세 건 | 각 16,676 | 각 32 | 각 32 | 한도 |

목표 모델은 같은 Qwen4-35B-A3B W3(`ring-mid`)다. 프롬프트와 응답을 합쳐 32,768칸을 할당했다. 디코딩은 첫 토큰 콜백부터 동기화된 반환까지에 대해 `(생성 수 − 1) / 초`, 전체는 요청부터 반환까지 `생성 수 / 초`다. 제안기는 목표 모델의 전 어휘 계산과 별도로 상위 후보를 찾는다.

- `scalar`는 제안 없이 W3로 한 위치씩 처리한다. 각 과제를 한 번씩 측정했다.
- `series16`은 적응형 MTP7, 기존 수열 제안과 16행 검증 버퍼를 쓴다. `series128`은 32·64·128행 검증, 32행 전문가 타일, CUDA Rust 잔차 혼합을 켠다. 두 모드 모두 QKV와 출력 투영에는 16행 단위를 쓴다. 긴 입력에서는 `series128`에만 게이트와 입력 혼합을 통합했다.
- `periodic128`은 `series128`에서 `--periodic-fields`만 추가한다. 프롬프트 계산은 같다. 세 제안 모드는 순서를 순환해 각 과제에서 세 값의 중앙값을 쓴다. 긴 입력은 라운드마다 세 방법 모두에 한 건씩 넣었다. 길이 16K에서는 라운드별로 같은 4개 ID를 삽입하고 라운드 사이에는 바꿨다.
- [긴 입력 제작법](https://github.com/jesdga95/basalt/blob/c696074aa19b348df8efcdf2ce5da31f3a61293e/src/program/bench_main.cpp#L1176-L1194)에 맞춰 난수 시드 741에서 4개 ID를 골랐다. 길이 32K의 추첨도 건너뛰지 않고 해당 추첨값을 버렸다. 32K 입력은 최종 길이 33,323으로 캐시 한도를 넘어 측정하지 않았다. 공개 실험의 난수와의 일치는 확인할 수 없다.

## 재현

아래에서는 [네 패키지 빌드와 W3 준비](../../kernels/gb10-qwen4-lowbit/README.md)를 마친 뒤 `kernels/gb10-qwen4-lowbit`에서 실행한다. `CKPT`는 원본 경로, `PRIV`는 검증한 `ring-mid.safetensors`의 폴더, `WORK`는 새 작업 폴더다. 확인용 입력과 응답 원문은 결과 파일에 복사하지 않는다.

```bash
B=c696074aa19b348df8efcdf2ce5da31f3a61293e
INPUTS=../../reports/qwen4-gb10/gb10-01
FIX="$WORK/fixture"
RESULT="$WORK/basalt-speed"
mkdir -p "$FIX"
for name in conv struct prose prefill; do
    curl -fLSs "https://raw.githubusercontent.com/jesdga95/basalt/$B/data/bench/$name.ids" \
        -o "$FIX/$name.ids"
done
python -BES basalt_fixtures.py "$FIX"
python basalt_speed_run.py "$CKPT" "$PRIV" "$INPUTS" "$FIX" "$RESULT" --scalar
python basalt_speed_run.py "$CKPT" "$PRIV" "$INPUTS" "$FIX" "$RESULT"
python -BES basalt_speed_check.py "$RESULT" --inputs "$INPUTS" --git --write
```

저장된 결과만 검사할 때는 아래 명령이면 된다.

```bash
python -BES basalt_speed_check.py --git
python -BES test_basalt_speed.py
```
