# 전문가에게 토큰 하나가 배정된 경우의 속도와 반올림

[CUDA Rust 하향 투영](../../kernels/gb10-qwen4-lowbit/src/single_down.rs) · [실제 층에서 입력 수집](../../kernels/gb10-qwen4-lowbit/w3_single_run.py) · [검산](../../kernels/gb10-qwen4-lowbit/w3_single_check.py) · [실행 기록](gb10-01/w3-single/result.json) · [집계](gb10-01/w3-single/summary.json)

**Qwen4-35B-A3B 40개 층에서 토큰 하나만 처리하는 W3 하향 투영의 시간이 25.14ms에서 13.30ms로 줄었다.** 이 부분은 1.89배 빨라졌다. 128건에서 모델 전체가 두 번째 토큰까지 처리하는 데 걸린 시간은 8개씩 묶었을 때 6.67초에서 6.49초로 2.78% 줄었다.

## 실제 요청에서 바뀐 시간

[짧은 DeltaNet 입력을 함께 계산하는 구성](prefill-shape.md#단독-실행의-합산-순서를-유지한-deltanet-묶음-처리) 위에서 하향 투영만 바꿨다. **양쪽에 아래의 반올림 수정을 적용**해 잘못 반올림하는 버전을 성능 기준으로 쓰지 않았다. W3 `ring-mid`와 같은 32개 슬롯으로 [공개 입력 재현](gpuwerk.md) 128건을 순서대로 32건씩 네 차례 처리했다.

| 프리필 묶음 | 토큰 하나의 하향 투영 | 첫 출력 중앙값 ms | 첫 출력 p95 ms | 두 번째 중앙값 ms | 128건 총 시간 초 | 시간비 |
|---:|---|---:|---:|---:|---:|---:|
| 8 | Triton | 999.3 | 1607.3 | 1667.3 | 6.671 | 1.000배 |
| 8 | CUDA Rust | 967.2 | 1559.0 | 1622.0 | 6.485 | 1.029배 |
| 16 | Triton | 1129.8 | 1512.1 | 1571.9 | 6.291 | 1.000배 |
| 16 | CUDA Rust | 1094.5 | 1463.2 | 1524.0 | 6.118 | 1.028배 |

네 조건을 표 순서와 역순으로 한 번씩 실행하고 전체를 반복했다. 총 시간은 조건별 네 번의 평균이다. 요청당 지연은 해당 32건의 출발 시각을 기준으로 네 번의 요청별 값을 모아 구했다. 8개 묶음은 네 쌍에서 1.028–1.031배, 16개는 1.015–1.034배였다. 모델 로드와 그래프 준비를 제외했다. 8개 묶음에서 첫 토큰은 32.1ms 빨랐다. 두 토큰까지의 수치로 장문 디코딩 속도를 추정하지 않는다.

시간과 분리해 각 조건에서 128건 × 8토큰의 생성 ID 1,024개, 전 어휘 FP32 로짓 254,279,680개, 최종 캐시를 같은 W3 단독 실행과 비교했다. 네 조건 모두 일치했다. 새 경로는 8개씩 처리할 때 640회, 16개씩 처리할 때 320회 호출됐다. 최대 PyTorch 할당량은 31.13GiB다.

### 실제 하향 투영을 따로 측정한 방법

첫 8개 요청의 40개 층에서 정렬 직후의 입력과 전문가별 시작 위치 및 작업 번호를 수집했다. 서로 다른 요청이 같은 전문가를 선택해도 요청 간에 합산하지 않는다. 각 층의 W3 가중치를 [비트 연산과 표 조회로 복원](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/tc_matrix.py)하고 요청별로 `torch.nn.functional.grouped_mm`을 실행했다. **11,447개 작업 × 2,048 = 23,443,456개 BF16 결과**가 두 커널에서 모두 일치했다. 쓰지 않는 행은 NaN 그대로였다. 실행 순서를 바꾼 여덟 쌍에서 각각 세 번 반복한 이벤트 시간의 중앙값을 비교했다. 여덟 쌍 모두 CUDA Rust가 빨랐다.

입력 차원은 512다. 4개 레인이 W3의 두 코드와 순환 이력에서 구한 사전 인덱스를 교환한다. 교환한 뒤 FP16 열 계수와 스케일을 적용해 BF16 가중치를 만들고, 16개씩 원래 순서로 FP32에 누적한다. 이미 반올림된 곱을 교환하면 아래 반례에서 틀리기 때문에 인덱스를 먼저 보낸다. 4워프씩 32개 블록을 쓰며 이 빌드는 스레드당 레지스터 80개, 블록당 공유 메모리 4,096바이트를 사용했다. 로컬 메모리로 밀려난 레지스터는 없었다.

`--w3-join 8 --w3-chunk --w3-single-down`을 [32슬롯 W3 설정](../../kernels/gb10-qwen4-lowbit/REQUESTS.md)에 추가한다. 16개 묶음도 가능하다. 기본은 꺼져 있다. 16바이트 정렬된 입력과 계수, 8바이트 정렬된 상위 코드 등 저장 조건을 만족하는 묶음에서만 사용한다. 그 밖에는 수정된 Triton 경로를 유지한다. PyTorch 대조는 측정과 초기 검사에 쓰며 사용자 입력마다 실시하지 않는다.

저비트 검사 713개를 통과했다. [두 입력 차원과 양쪽 부호](../../kernels/gb10-qwen4-lowbit/tests/test_singleton_round.py), [서로 다른 프롬프트와 미사용 슬롯](../../kernels/gb10-qwen4-lowbit/tests/test_w3_single.py)을 시험했다. W3 및 지수 저장 경로를 선택한 memcheck와 synccheck에서 각각 4개 사례, 장치 오류 0건이었다. CUDA API 오류 보고는 껐다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES w3_single_check.py --git
python3 -BES test_w3_single_check.py
```

## 작은 곱의 반올림 차이

[동일 입력 실행기](../../kernels/gb10-qwen4-lowbit/singleton_round_run.py) · [정수 기준](../../kernels/gb10-qwen4-lowbit/gate_round_check.py) · [검사 코드](../../kernels/gb10-qwen4-lowbit/singleton_round_check.py) · [수정 전](gb10-01/singleton-round/legacy.json) · [수정 후](gb10-01/singleton-round/current.json) · [세부 집계](gb10-01/singleton-round/summary.json)

이전 코드에서 행렬 곱을 한 번에 처리하는 토큰이 한 개뿐이면 일부 BF16 결과가 달라졌다. 출력이 ±0과 가장 작은 ±BF16 값으로 갈리는 **합성 반례**다. 실제 문장에서 이 빈도로 답이 달라졌다는 뜻은 아니다.

FP32의 가장 작은 양수인 2⁻¹⁴⁹을 한 단위로 잡는다. 같은 누적기에 연속으로 들어오는 네 곱이 1, ½, −1, 32,768일 때를 보자.

| 방법 | 첫 항 | 둘째 항 뒤 | 셋째 항 뒤 | 넷째 항 뒤 | BF16 워드 |
|---|---:|---:|---:|---:|---|
| 곱마다 반올림한 뒤 더하기 | 1 | 1 | 0 | 32,768 | `0x0000` |
| 곱과 누적값을 합친 뒤 한 번 반올림 | 1 | 2 | 1 | 32,769 | `0x0001` |

두 번째 줄에서 1 + ½이 짝수인 2로 반올림된다. 부호를 모두 뒤집으면 `0x8000`과 `0x8001`로 갈린다. 최종 변환 단계에서만 정밀도를 높여서는 복구할 수 없다. CUDA Rust의 [공통 누적](../../kernels/gb10-qwen4-lowbit/src/prefill.rs)에 `fma.rn.f32.bf16`을 명시하고 [Triton 경로](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/kernels.py)도 `tl.fma`를 사용한다. CUDA 컨텍스트별 초기 검사에 양쪽 부호의 반례를 포함했다.

입력 폭은 상향 2,048과 하향 512다. 순열 24개와 네 가지 부호·크기로 96개 전문가를 만들고, PyTorch의 결과도 정수 연산으로 독립 검산했다. 별도로 난수 행렬, 순환 W3와 P4에 13가지 크기의 입력을 넣었다. 각 구현에서 실제 호출한 횟수만큼 출력 워드를 세므로 아래 분모에는 같은 정답을 여러 구현에서 검사한 것이 포함된다.

| 실행 경로 | 이전 불일치 / 비교 수 | 수정 후 불일치 / 비교 수 |
|---|---:|---:|
| Triton | 147,464 / 2,801,664 | 0 / 2,801,664 |
| CUDA 드라이버 | 213,002 / 3,088,384 | 0 / 3,497,984 |
| ptxas 13.0.88 | 213,002 / 3,088,384 | 0 / 3,497,984 |
| ptxas 13.1.80 | 213,002 / 3,088,384 | 0 / 3,497,984 |
| ptxas 13.5.79 | 213,002 / 3,088,384 | 0 / 3,497,984 |

기존 Triton에서 반올림 경계 외 난수 입력의 차이는 8개, 이전 Rust에서는 컴파일 경로마다 10개였다. **수정 후에도 이전에 측정한 모든 경로를 유지**했고 새 Rust W3 하향 투영 409,600개를 더해 분모가 늘었다. 동일한 생성 입력, 복원 가중치, PyTorch 기준 해시를 확인했다. PyTorch·CUDA·GB10과 측정한 유한 입력 범위에 대한 증거다. 임의의 GPU, NaN과 무한대, 모든 입력을 포괄하는 보증은 아니다.

### 재현하기

오프라인 검사는 CPU와 표준 라이브러리로 실행할 수 있다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES singleton_round_check.py --git
python3 -BES test_singleton_round_check.py
```

실측은 모델 가중치 없이도 가능하다. 고정한 GB10 환경에서 아래 두 커밋을 별도 폴더에 체크아웃한다. 각 `torch-ext`를 맨 앞에 놓아 별도 프로세스에서 불러온다. `TOOLS`에는 `13.0.88/ptxas`, `13.1.80/ptxas`, `13.5.79/ptxas`를 두고 [지정된 실행 파일 해시](../../kernels/gb10-qwen4-lowbit/gate_round_check.py)와 맞는지 확인한다. 드라이버는 전체 PTX를 읽고 외부 어셈블러는 비교 대상 엔트리만 추출해서 컴파일한다. 워크트리에 수정이 있으면 측정을 거부한다.

```bash
# 위와 같은 디렉터리에서 실행
set -eu
BASE="$(mktemp -d)"
git worktree add --detach "$BASE/legacy" adbdb86d8f44573dfd3e7c6b3600315f263099b5
git worktree add --detach "$BASE/current" 5bf2972104c90de278e81ddc99f81a7c4762a039
mkdir "$BASE/measure"
for mode in legacy current; do
    source_root="$BASE/$mode/kernels"
    export PYTHONPATH="$source_root/gb10-qwen4-lowbit/torch-ext:$source_root/gb10-qwen4-attention/torch-ext:$source_root/gb10-rmsnorm-gated/torch-ext"
    python3 -B singleton_round_run.py "$TOOLS" "$BASE/measure/$mode.json"
done
python3 -BES singleton_round_check.py "$BASE/measure" --git --write
```
