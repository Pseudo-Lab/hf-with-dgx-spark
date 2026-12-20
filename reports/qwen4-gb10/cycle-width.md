# Qwen 4가 반복 필드를 한 번에 몇 개까지 검증하면 빨라질까

**원본 BF16과 같은 JSON 200항목을 11.355초에 생성했다.** GB10 한 대에서 같은 모델과 커널 설정으로 한 번에 확인할 위치의 상한만 128개에서 256개로 올렸다. JSON은 572.56 → 671.97토큰/초로 +17.36% 개선됐다. 대화와 산문은 한 번도 256행을 쓰지 않았다. 이 결과를 일반 대화의 속도로 해석할 수 없다.

[모델](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) · [입력과 기존 측정](basalt-speed.md#원본과-무손실-경로-재현) · [측정 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/9a695360e7ed5e7c0e48ce7eb008098a7cc9766e/kernels/gb10-qwen4-lowbit) · [실행기](../../kernels/gb10-qwen4-lowbit/cycle_width_run.py) · [속도와 경로 검산](../../kernels/gb10-qwen4-lowbit/cycle_width_check.py)

[512행 검증](#512행에서-이득을-보는-길이)을 켜면 같은 JSON을 **10.827초**에 생성했다. [고정 QSA로 다시 측정](#512행을-같은-빌드로-다시-측정한-결과)한 256행 대비 +5.36%다. 짧은 목록에는 손실이 있었다.

[반복 JSON의 1,024행 검증](spark-1024.md) · 원본 BF16과 같은 7,630토큰을 평균 **9.939초**, W3 7,230토큰을 **6.109초**에 생성했다. 준비 비용을 포함한 첫 실행은 두 모델 모두 128행이 빠르다. [추가 요청 수로 시간 계산하기](spark-start.html)

[같은 검증 폭에서 바뀌는 GPU 시간](hf-graphs.md)에서 128행 BF16 투영 및 32~512행 PLE를 비교했다. 별도로 긴 QSA에서는 활성 키가 6,144개에서 8,192개로 늘면 두 구현의 순위가 바뀌었다.

## 128행과 256행 비교

[BF16 재측정](gb10-01/cycle-isolated/bf16.json) · [W3 재측정](gb10-01/cycle-isolated/w3.json) · [재측정 집계](gb10-01/cycle-isolated/summary.json)

| 요청 | 출력 토큰 | 검증 횟수 | 256행 사용 | 생성 시간(초) | 첫 토큰 포함 토큰/초 | 처리량 변화 | 개선 쌍 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 대화 | 906 | 342 → 342 | 0 | 13.600 → 13.593 | 66.62 → 66.65 | +0.05% | 2/4 |
| BF16 JSON | 7,630 | 98 → 69 | 29 | 13.326 → 11.355 | 572.56 → 671.97 | +17.36% | 4/4 |
| BF16 산문 | 1,200 | 548 → 548 | 0 | 19.997 → 20.044 | 60.01 → 59.87 | −0.23% | 2/4 |
| **BF16 합산** | 9,736 | 988 → 959 | 29 | 46.923 → 44.992 | 207.49 → 216.40 | **+4.29%** | 8/12 |
| W3 JSON | 7,230 | 90 → 63 | 28 | 6.866 → 6.482 | 1,053.03 → 1,115.32 | +5.92% | 4/4 |
| W3 CSV | 791 | 14 → 11 | 3 | 0.916 → 0.873 | 863.26 → 905.63 | +4.91% | 4/4 |
| W3 수열 | 1,516 | 18 → 13 | 5 | 1.396 → 1.326 | 1,085.96 → 1,142.98 | +5.25% | 4/4 |
| W3 한국어 | 697 | 11 → 8 | 3 | 0.815 → 0.774 | 855.41 → 901.09 | +5.34% | 4/4 |
| **W3 합산** | 10,234 | 133 → 95 | 39 | 9.993 → 9.456 | 1,024.12 → 1,082.30 | **+5.68%** | 16/16 |

- 처리량은 생성 토큰 수의 합을 총 생성 시간으로 나눈 값이다. 모델 로딩·커널 준비·사전 검사 후 입력 처리부터 마지막 토큰까지 쟀다. 토크나이저, 네트워크와 서버 대기 시간은 제외했다. JSON의 256행 설정에서 첫 토큰은 BF16 평균 217.83ms, W3 평균 95.95ms였다.
- 한 프로세스 안에서 A(상한 128)와 B(상한 256)가 같은 모델과 그래프를 썼다. 먼저 두 경로를 한 번씩 실행해 로짓 전체까지 대조했다. 이어 **A B B A / B A A B** 순서로 각각 네 번 측정했다. 네 번씩의 각 묶음에서 입력 순서는 앞 두 번 정순, 뒤 두 번 역순이다. 각 과제에서 각 조건에서 첫 번째끼리, 두 번째끼리처럼 A와 B를 짝지어 B의 완료 시간이 짧았던 횟수를 셌다.
- W3는 보정용 문서 없이 압축한 `ring-mid` 모델이다. **W3의 비트 일치 기준은 고정된 W3**다. JSON 형식 검사는 두 가중치에서 모두 통과했지만 답변 길이와 내용은 달랐다. [다른 문항에서 실제로 달라진 정답](ring-pairs.md)도 확인해야 한다.
- 세 BF16 과제와 네 W3 과제의 비중이 달라 두 합산 수치는 서로 비교하지 않는다. 합산 열은 두 경로의 평균 완료 시간 합으로 계산했다. 짧은 작업과 긴 작업의 처리량을 단순 평균하지 않았다.

### 원본 BF16과의 비교와 네 번의 완료 시간

| 요청 | 256행(초) | 256행 토큰/초 | 원본(초) | 원본 대비 배율 | 256행 네 번의 완료 시간(초) |
|---|---:|---:|---:|---:|---|
| BF16 대화 | 13.593 | 66.65 | 65.805 | 4.84배 | 13.606 / 13.512 / 13.655 / 13.600 |
| BF16 JSON | 11.355 | 671.97 | 569.545 | 50.16배 | 11.373 / 11.302 / 11.364 / 11.379 |
| BF16 산문 | 20.044 | 59.87 | 87.383 | 4.36배 | 20.047 / 19.950 / 20.078 / 20.100 |

| 요청 | 256행(초) | 256행 토큰/초 | 256행 네 번의 완료 시간(초) |
|---|---:|---:|---|
| W3 JSON | 6.482 | 1,115.32 | 6.481 / 6.477 / 6.484 / 6.488 |
| W3 CSV | 0.873 | 905.63 | 0.871 / 0.873 / 0.878 / 0.871 |
| W3 수열 | 1.326 | 1,142.98 | 1.326 / 1.326 / 1.327 / 1.326 |
| W3 한국어 | 0.774 | 901.09 | 0.774 / 0.771 / 0.773 / 0.776 |

원본은 [앞서 한 번 실행한 결과](gb10-01/basalt-dense/summary.json)로, 새 표와 같은 순서로 교차 측정하지 않았다. 50.16배에는 무손실 가중치, CUDA Rust, 그래프 실행, 다중 토큰 예측(MTP)과 반복 필드 제안의 효과가 모두 들어간다. **검증 폭만 바꾼 개선은 위의 +17.36%**다. 산문은 1,200토큰 상한, 대화와 JSON은 EOS까지 쟀다.

## 바꾼 연산과 그대로 둔 값

1. [필드 제안](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/wide_suffix.py)은 지금까지 확정한 답변에서 두 주기의 필드 배열과 숫자 변화를 찾는다. 다음 후보의 첫 ID를 MTP가 지지할 때만 늘린다. 제안은 최대 255개다. 목표 모델이 다음 토큰을 결정할 현재 위치까지 256개를 한꺼번에 계산한다. 별도의 정답이나 이전 요청의 문장을 사용하지 않는다.
2. [CUDA Rust 배정 커널](../../kernels/gb10-qwen4-lowbit/src/routes.rs)은 256 × 8개 전문가 배정을 32행 단위로 묶는다. 워프별 비트 마스크와 앞쪽 개수로 같은 전문가 안의 순서를 유지한다. 256개 전문가에 한 묶음씩, 이후 32개마다 최대 한 묶음을 더 배정하므로 312개 공간이면 충분하다. 빈 타일 수와 경계도 [독립 테스트](../../kernels/gb10-qwen4-lowbit/tests/test_compact_jobs.py)에서 확인한다.
3. [검증 경로](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/target.py)는 어텐션 투영과 어휘 계산을 128행 단위로 나누고, 다음 토큰에 의존하는 이력은 16행씩 순서대로 갱신한다. 현재 길이에 검증 폭을 더한 값에 따라 QSA가 한 번에 처리할 질의 수를 16·8·4·2개로 바꾼다. 전 어휘 248,320개를 그대로 검사하고, 첫 불일치 후의 상태를 버린다. 실사용 토큰마다 원본 모델을 다시 호출하지 않는다.
4. 검증 전용 실행에서 [BF16 기준](gb10-01/linked-dense/measure.json)의 ID **9,736개**, FP32 로짓 **2,417,643,520개**, 캐시 **154,805,600개**와 [W3 기준](gb10-01/linked-indexed/pair.json)의 ID **10,234개**, FP32 로짓 **2,541,306,880개**, 캐시 **179,047,040개**의 바이트 해시가 각각 같았다. 탐욕 선택과 종료도 확인했다. 시간 측정 중에는 생성 ID, 최종 캐시와 단계별 검증·채택·복사 길이를 확인한다. 로짓 전체의 해시는 측정 구간 밖에서만 구한다. 이 검사는 명시한 입력과 빌드를 다룬다.

## 첫 실험과 재측정을 모두 남긴 이유

[BF16 첫 실험](gb10-01/cycle-width/bf16.json) · [W3 첫 실험](gb10-01/cycle-width/w3.json) · [첫 집계](gb10-01/cycle-width/summary.json) · [두 실험의 일치 조건](../../kernels/gb10-qwen4-lowbit/cycle_retest_check.py)

| 실험 | BF16 JSON 토큰/초 | BF16 세 요청(초) | W3 JSON 토큰/초 | W3 네 요청(초) |
|---|---:|---:|---:|---:|
| 첫 실험, W3 먼저 | 537.32 → 670.21 | 50.735 → 46.905 | 1,045.86 → 1,104.29 | 10.084 → 9.541 |
| 재측정, BF16 먼저 | 572.56 → 671.97 | 46.923 → 44.992 | 1,053.03 → 1,115.32 | 9.993 → 9.456 |

첫 BF16 측정 후반에 별도 CUDA Rust 빌드를 실행했다. 7번째 순서인 A에서 산문·JSON·대화가 각각 50.31·461.59·43.51토큰/초로 떨어졌고, 8번째 B의 산문도 44.51토큰/초였다. 빌드와 저하 사이의 인과관계는 확정할 수 없다. 일부 회차를 골라 빼지 않고 **같은 빌드로 전체 과제를 다시 실행**했다. 이때는 다른 커널 컴파일과 저장소 전체 검산을 멈췄다. 두 실험의 구성·사전 검사·경로·출력은 각 모드와 폭에서 일치한다. 시행 시간과 메모리 최고치는 달라질 수 있다.

## 직접 확인하기

[로컬 빌드와 모델 준비](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md) 후 `kernels/gb10-qwen4-lowbit`에서 실행한다. `FIX`는 [공개 입력을 만든 폴더](basalt-speed.md#원본과-무손실-경로-재현), `PRIV`는 W3 파일을 보관하는 비공개 폴더다. 한 번 실행한 CLI는 첫 접근과 준비 상태가 달라 위의 반복 측정과 시간이 다를 수 있다.

```bash
common=(--linked-shared --linked-rows fused --qsa-bands --reuse-preflight
        --cycle-width 256 --max-new-tokens 8192 --jsonl --prompt-ids)
python generate.py "$CKPT" --spark bf16 "${common[@]}" "$(cat "$FIX/struct.ids")"
python generate.py "$CKPT" --spark w3 --cached "$PRIV/ring-mid.safetensors" \
    "${common[@]}" "$(cat "$FIX/struct.ids")"

# 측정 당시 빌드에서 두 번 반복한다. INPUTS는 참조 원자료를 담은
# reports/qwen4-gb10/gb10-01이다. WORK에는 비어 있는 새 폴더를 지정한다.
for mode in w3 bf16; do
    python cycle_width_run.py "$CKPT" "$PRIV" "$INPUTS" "$FIX" "$WORK/cycle-width" "$mode"
done
for mode in bf16 w3; do
    python cycle_width_run.py "$CKPT" "$PRIV" "$INPUTS" "$FIX" "$WORK/cycle-isolated" "$mode"
done
for folder in "$WORK"/cycle-{width,isolated}; do
    python -BES cycle_width_check.py "$folder" --inputs "$INPUTS" --git --write
done

# 현재 체크아웃에서 저장한 원자료만 대조할 때는 가중치나 GPU가 필요 없다.
python -BES cycle_width_check.py --git
python -BES cycle_retest_check.py --git
python -BES test_cycle_retest.py
```

## 512행에서 이득을 보는 길이

**길게 반복되는 JSON에서는 512행이 네 쌍 모두 빨랐다.** 짧은 CSV와 한국어 목록에서는 마지막에 버리는 행이 늘어 오히려 네 쌍 모두 느려졌다. 범용 설정에는 256행이 더 안정적이다. 512행을 적용하려면 연속 번호 또는 반복 필드가 길게 이어지는지 먼저 확인한다.

[측정 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/4e7a3c39f06300c746fa1c1e5db99dec312f3e3b/kernels/gb10-qwen4-lowbit)에서 두 방식 모두 한 번에 로드했다. 32·64행에는 기존 두 가지 분할을 쓰고 128·256·512행에는 QSA 그룹 8을 고정했다. 이 조건에서는 검증 폭에 따라 달라지는 QSA 그룹 선택이 없다. 앞 표의 구간별 분할과 설정이 다르다. 동일한 커널과 가중치에서 사용할 수 있는 최대 검증 길이만 바꿔 비교했다.

| 요청 | 출력 토큰 | 검증 횟수 | 512행 사용 | 생성 시간(초) | 첫 토큰 포함 토큰/초 | 처리량 변화 | 개선 쌍 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 대화 | 906 | 342 → 342 | 0 | 14.796 → 13.625 | 61.23 → 66.50 | +8.60% | 2/4 |
| BF16 JSON | 7,630 | 69 → 55 | 15 | 12.036 → 10.834 | 633.93 → 704.25 | +11.09% | 4/4 |
| BF16 산문 | 1,200 | 548 → 548 | 0 | 20.091 → 20.108 | 59.73 → 59.68 | −0.08% | 1/4 |
| **BF16 합산** | 9,736 | 959 → 945 | 15 | 46.923 → 44.566 | 207.49 → 218.46 | **+5.29%** | 7/12 |
| W3 JSON | 7,230 | 63 → 49 | 14 | 6.541 → 6.284 | 1,105.27 → 1,150.53 | +4.10% | 4/4 |
| W3 CSV | 791 | 11 → 10 | 2 | 0.880 → 1.021 | 898.72 → 774.84 | −13.78% | 0/4 |
| W3 수열 | 1,516 | 13 → 11 | 2 | 1.343 → 1.301 | 1,128.96 → 1,165.69 | +3.25% | 4/4 |
| W3 한국어 | 697 | 8 → 7 | 2 | 0.780 → 0.919 | 893.63 → 758.15 | −15.16% | 0/4 |
| **W3 합산** | 10,234 | 95 → 77 | 20 | 9.544 → 9.525 | 1,072.26 → 1,074.46 | **+0.21%** | 8/16 |

[BF16](gb10-01/cycle-fixed/bf16.json) · [W3](gb10-01/cycle-fixed/w3.json) · [시도별 시간과 합계](gb10-01/cycle-fixed/summary.json)

- 합계는 과제별 네 번의 **평균 시간**을 더한 값으로 계산했다. 대화와 산문에서는 512행을 사용한 적이 없다. BF16 첫 256행 측정이 대화 49.48, JSON 549.57토큰/초로 유독 느렸다. 원인을 특정하지 못했으며 모든 측정값을 남겼다.
- 같은 데이터에서 각 폭의 시간 중앙값으로 나누면 BF16 대화는 66.39 → 66.51토큰/초(+0.18%), JSON은 **667.28 → 706.81토큰/초(+5.92%)**다. BF16 JSON의 4회 완료 시간은 256행에서 13.884 / 11.391 / 11.432 / 11.437초, 512행에서 10.786 / 10.774 / 10.804 / 10.973초다. 원본 단회 569.545초 대비 512행 평균 10.834초는 52.57배다. 대화에 표의 +8.60%를 적용할 근거는 없다.
- W3 CSV의 마지막 큰 검증에서 222행, 한국어에서 149행을 확정했다. 256행과 512행 모두 확정한 길이는 같다. 각 과제에서 512행으로 앞선 한 번의 검증을 줄였지만 마지막에 256행을 더 계산해서 버렸다. W3 JSON은 512행을 열네 번 사용해 열세 번을 전부 받아들였다.
- 실측 전 두 폭의 생성 ID, 종료 여부, 매 위치 전체 어휘 FP32 로짓과 최종 유효 캐시를 **각각 해당 가중치의 기준**과 대조했다. BF16과 W3 사이의 동등성은 전제하지 않는다. 두 폭 모두 기준에 일치했고 측정 중에도 ID와 검증 경로를 다시 확인했다. 최대 PyTorch 할당은 BF16 69,066,979,328바이트, W3 43,106,087,424바이트였다. 파일 캐시와 드라이버 등은 별도다.

### 512행을 위한 CUDA Rust 변경

[라우팅](../../kernels/gb10-qwen4-lowbit/src/routes.rs)에서 4,096개 레이블을 32개 워프가 나눠 읽는다. 같은 전문가의 순서를 유지하며 32개씩 묶어 빈 작업을 제거한다. 전문가 256개가 한 번씩 등장해 작업 256개를 쓴 다음 남은 레이블 3,840개마다 32개에 한 작업이 더 필요하므로 최대 376개다. 검증 중에는 [기기에서 기준 비트 비교](preflight.md)를 켜고 512개 기준 단계를 공유했다. 7개 그래프의 확정 길이 1,088개를 모두 검사했다. 새로 검증하는 블록 순전파는 21회다. 실제 입력에서 기준 모델을 재실행하지 않는다.

[최대 라우팅과 저장소 검사](../../kernels/gb10-qwen4-lowbit/tests/test_compact_jobs.py), [위치별 비트 비교](../../kernels/gb10-qwen4-lowbit/tests/test_preflight_bits.py), [공유 기준](../../kernels/gb10-qwen4-lowbit/tests/test_incremental_preflight.py)에서 `-k '512 or longest_shared'`로 고른 10개가 통과했다. Compute Sanitizer의 memcheck, initcheck, synccheck, racecheck에서 각각 기기 오류 또는 경합 보고가 없었다. racecheck 범위는 `compact_wide`와 `preflight_bits`이며 네 실행 모두 CUDA API 오류 보고는 껐다. 전체 모델에 대한 sanitizer 결과로 확대하지 않는다.

```bash
common=(--linked-shared --linked-rows fused --qsa-fixed 8 --device-preflight
        --cycle-width 512 --max-new-tokens 8192 --jsonl --prompt-ids)
python generate.py "$CKPT" --spark bf16 "${common[@]}" "$(cat "$FIX/struct.ids")"
python generate.py "$CKPT" --spark w3 --cached "$PRIV/ring-mid.safetensors" \
    "${common[@]}" "$(cat "$FIX/struct.ids")"

for mode in w3 bf16; do
    python cycle_width_run.py "$CKPT" "$PRIV" "$INPUTS" "$FIX" "$WORK/cycle-fixed" "$mode" --fixed
done
python -BES cycle_width_check.py "$WORK/cycle-fixed" --inputs "$INPUTS" --fixed --git --write
python -BES cycle_width_check.py --git --fixed
```

### 512행을 같은 빌드로 다시 측정한 결과

첫 실험에서 대화까지 크게 빨라진 것으로 보인 원인을 구분하려고 BF16을 먼저, W3를 나중에 새 프로세스로 실행했다. 각 모델 안에서 요청과 폭의 순서는 그대로 두었다. 이 재측정의 시간 구간에는 별도 컴파일을 돌리지 않았다. 초기화 시간이나 가중치를 읽는 시간은 비교하지 않는다.

| 요청 | 출력 토큰 | 검증 횟수 | 512행 사용 | 생성 시간(초) | 첫 토큰 포함 토큰/초 | 처리량 변화 | 개선 쌍 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 대화 | 906 | 342 → 342 | 0 | 13.610 → 13.621 | 66.57 → 66.51 | −0.09% | 2/4 |
| BF16 JSON | 7,630 | 69 → 55 | 15 | 11.407 → 10.827 | 668.88 → 704.75 | +5.36% | 4/4 |
| BF16 산문 | 1,200 | 548 → 548 | 0 | 20.076 → 20.115 | 59.77 → 59.66 | −0.20% | 0/4 |
| **BF16 합산** | 9,736 | 959 → 945 | 15 | 45.092 → 44.563 | 215.91 → 218.48 | **+1.19%** | 6/12 |
| W3 JSON | 7,230 | 63 → 49 | 14 | 6.531 → 6.258 | 1,107.08 → 1,155.36 | +4.36% | 4/4 |
| W3 CSV | 791 | 11 → 10 | 2 | 0.879 → 1.018 | 899.56 → 777.18 | −13.60% | 0/4 |
| W3 수열 | 1,516 | 13 → 11 | 2 | 1.334 → 1.296 | 1,136.46 → 1,169.61 | +2.92% | 4/4 |
| W3 한국어 | 697 | 8 → 7 | 2 | 0.779 → 0.917 | 894.37 → 760.46 | −14.97% | 0/4 |
| **W3 합산** | 10,234 | 95 → 77 | 20 | 9.523 → 9.488 | 1,074.63 → 1,078.59 | **+0.37%** | 8/16 |

BF16 JSON은 256행에서 11.374 / 11.452 / 11.418 / 11.384초, 512행에서 10.818 / 10.844 / 10.835 / 10.808초였다. 네 쌍 모두 빨랐고 첫 토큰 평균은 223.02 → 222.27ms였다. **재측정 기준 5.36%**를 폭 변경의 대표값으로 쓴다. 원본 단회 대비 52.61배에는 전체 실행 경로의 효과가 포함된다. 대화·산문에는 개선이 없었다. W3의 경우 두 실험에서 모두 JSON·수열은 8쌍 중 8쌍, CSV·한국어는 8쌍 중 0쌍에서만 빨랐다.

[검산기](../../kernels/gb10-qwen4-lowbit/cycle_retest_check.py)는 첫 실험과 재측정 사이에서 빌드, 소스, 설정, 생성 검증, 검증 폭과 확정 이력, 측정 중 생성한 ID·캐시가 같아야 통과한다. 시간과 그에 따른 결과 해시 및 할당기 피크만 달라질 수 있다. [BF16 원자료](gb10-01/cycle-fixed-isolated/bf16.json) · [W3 원자료](gb10-01/cycle-fixed-isolated/w3.json) · [전체 통계](gb10-01/cycle-fixed-isolated/summary.json)

```bash
for mode in bf16 w3; do
    python cycle_width_run.py "$CKPT" "$PRIV" "$INPUTS" "$FIX" "$WORK/cycle-fixed-isolated" "$mode" --fixed
done
python -BES cycle_width_check.py "$WORK/cycle-fixed-isolated" --inputs "$INPUTS" --fixed --git --write
python -BES cycle_retest_check.py --git --fixed
```

## PLE 투영 두 개를 묶으면 전체 모델도 그만큼 빨라질까

**`--linked-ple`의 처리량 변화는 BF16 JSON +2.13%, W3 네 입력 합산 +0.36%였다.** W3에서는 네 요청 10,234토큰의 소요 시간이 9.461초에서 9.427초로 34ms 줄었다. CSV는 약간 느려졌다. 이 차이만으로 PLE 적용 범위를 모든 요청으로 확대할 근거는 부족하다.

조건은 [무손실 BF16과 W3의 512행 고정 QSA 실험](gb10-01/cycle-fixed/bf16.json)에서 가져왔다. 512행을 상한으로 고정해 [1,024행 실험](spark-1024.md)과 따로 비교했다. BF16은 두 경로 모두 `--graph-grams recent --ahead-grams`를 사용했다. W3는 같은 `ring-mid` 캐시를 사용했다. 이 입력에서 대화와 산문은 검증이 32행에 이르지 않아 비교에서 제외했다.

| 모델·요청 | 생성 토큰 | 32행 이상 검증 | 소요 시간(초) | 토큰/초 | 처리량 변화 |
|---|---:|---:|---:|---:|---:|
| BF16 JSON | 7,630 | 15 | 10.6248 → 10.4027 | 718.13 → 733.47 | +2.13% |
| W3 JSON | 7,230 | 14 | 6.2402 → 6.2124 | 1,158.61 → 1,163.80 | +0.45% |
| W3 CSV | 791 | 2 | 1.0136 → 1.0141 | 780.42 → 780.02 | −0.05% |
| W3 수열 | 1,516 | 6 | 1.2924 → 1.2886 | 1,172.99 → 1,176.43 | +0.29% |
| W3 한국어 | 697 | 2 | 0.9145 → 0.9114 | 762.14 → 764.77 | +0.34% |

- [CUDA Rust 커널](../../kernels/gb10-qwen4-lowbit/src/ple_panel.rs)은 PLE의 2,048차원 입력에서 키 8,192개와 값 2,048개를 함께 계산한다. 기존 경로는 16행씩 분리했다. 새 경로는 [행렬 두 개를 준비할 때 재배열](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/ple_panel.py)해 40 MiB를 추가로 유지하고, 한 번의 실행에서 32행씩 나눠 처리한다. 7개 그래프에 포함되는지 확인했다. 매 토큰마다 기준 행렬곱을 실행하지 않는다.
- 프로세스는 가중치별로 **분리 → 결합 → 결합 → 분리** 순서다. 각 프로세스에서 고정 입력별로 한 번 검증 후 세 번 측정했다. 표는 조건별 여섯 시간의 평균이며 처리량은 첫 토큰을 포함한다. 준비와 별도 로짓 검증은 뺐다. 프로세스별 평균은 BF16 10.5278 / 10.3749 / 10.4305 / 10.7217초, W3 네 요청 합계 9.4576 / 9.3928 / 9.4603 / 9.4639초였다.
- BF16의 네 번째 프로세스 첫 측정은 681.25토큰/초로 낮았다. 전체 평균에 이 기록을 포함했다. 각 프로세스에서 첫 번째 측정을 똑같이 제외하면 10.488 → 10.384초, 처리량은 +1.00%다.
- 원래 생성한 토큰과 끝나는 위치, 모든 위치의 FP32 로짓, 일곱 캐시의 원시 바이트 지문, 제안과 채택 이력이 [기존 실행](gb10-01/cycle-fixed/w3.json)과 일치했다. 시간 측정 중에도 생성 ID와 캐시, 검증 경로를 대조했다. 아래 수량은 입력별 한 번씩의 합계다. 마지막 열은 첫 두 프로세스와 마지막 두 프로세스 각각에서 결합 쪽의 처리량 변화다.

| 모델 | 생성 ID | FP32 로짓 | 최종 캐시 원소 | 두 실행 순서에서의 변화 |
|---|---:|---:|---:|---|
| BF16 | 7,630 | 1,894,681,600 | 98,393,120 | +1.47% / +2.79% |
| W3 | 10,234 | 2,541,306,880 | 179,047,040 | +0.69% / +0.04% |

[집계 및 시간 표본](gb10-01/linked-ple/summary.json) · [실행기](../../kernels/gb10-qwen4-lowbit/linked_ple_run.py) · [검산기](../../kernels/gb10-qwen4-lowbit/linked_ple_check.py) · [측정 커밋](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/3adff82ec8b78b39f1c95425dec33dd04156a599/kernels)

```bash
for mode in w3 bf16; do
  for index in 0 1 2 3; do
    python -Bu linked_ple_run.py "$CKPT" "$PRIV" "$INPUTS" "$FIX" "$WORK/linked-ple" "$mode" "$index"
  done
done
python -BES linked_ple_check.py "$WORK/linked-ple" --inputs "$INPUTS" --git --write
```

<details>
<summary>Compute Sanitizer의 필터를 바꿔 확인한 이유</summary>

[검증 커밋](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/a5109392f9a463de44aa4c86cd84784687e33872/kernels/gb10-qwen4-lowbit)에서 관련 GPU 테스트 561개가 통과했다. 별도로 `tests/test_ple_panel.py -k binding`에 기기 검사를 적용했다. 메모리 범위와 경쟁 상태는 `ple_project32`로 필터링했다. 초기화와 동기화는 커널 필터 없이 검사했다. 네 경우 최종 오류 0개였고 경쟁 경고가 없었다. CUDA API 반환값 진단은 `--report-api-errors no`로 분리했다.

초기화 검사도 처음에는 같은 필터를 사용했다. 호스트로 4,608바이트를 복사할 때 초기화 경고가 나왔고 첫 검사는 360초 제한에 걸렸다. **PLE를 전혀 호출하지 않는** 아래 라우팅 대조군에서도 필터를 걸면 144건이 나왔다. 같은 데이터를 필터 없이 검사하면 0건이었다. 크기는 16행 × 8슬롯 × 9개 int32와 같다. [NVIDIA 초기화 추적 설명](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#command-line-options)에서 언급한 필터 밖 쓰기의 추적 문제와 일치한다. 당시 설치한 2025.3.1.0 도움말에는 `--initcheck-track-filtered-global-memory`가 없었다. 필터를 쓴 초기화 검사 자체를 성공으로 집계하지 않았다.

```python
from cuda.bindings import driver
import torch
import gb10_qwen4_lowbit as api

device = torch.device("cuda", torch.cuda.current_device())
torch.empty(1, device=device)
status, ctx = driver.cuCtxGetCurrent()
assert int(ctx) and status == driver.CUresult.CUDA_SUCCESS
f = api.front
binding = (*f._functions(int(ctx), device.index), f._launch)
rows = [[255, 1 if t >= 7 else 2, *range(8 + 6*t, 14 + 6*t)] for t in range(16)]
assert f._matches_slots(binding, device, rows)
```

검증 빌드와 같은 Python 환경에서 위 코드를 `route.py`로 저장해 두 명령을 비교한다.

```bash
compute-sanitizer --tool initcheck --report-api-errors no python -B route.py
compute-sanitizer --tool initcheck --report-api-errors no --print-limit 2 \
  --kernel-name 'regex=^ple_project32$' python -B route.py
```

</details>
