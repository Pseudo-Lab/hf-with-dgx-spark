# Qwen 4의 어텐션 입력 투영에서 32개 위치가 가중치를 함께 읽는 효과

[CUDA Rust](../../kernels/gb10-qwen4-lowbit/src/qkv.rs) · [투영 호출](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/qkv.py) · [배치](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/batch.py) · [이전 W4 출력층 실험](panels.md)

## 처리 범위

- 30개 선형 어텐션 층의 QKV와 Z, 10개 희소 어텐션 층의 질의 투영에 적용한다. 기존에는 16개 위치로 나눈 두 묶음이 각각 같은 가중치를 복원하고 곱했다. 새 CUDA Rust 커널 `attn_in_d32`는 두 묶음을 한 번에 처리하고 17~31개일 때 내부에만 0을 채운다. 입력마다 유효한 BF16 결과만 반환한다. QKV와 Z는 서로 다른 메모리에 쓴다.
- 각 출력 원소의 FP32 누적은 16개 레인에 나눈다. 한 레인에서는 열 번호가 16씩 증가한다. 마지막에 8, 4, 2, 1 순으로 이웃 레인의 합을 더해 BF16으로 반올림한다. 여러 위치가 같은 가중치를 보더라도 각 위치의 부분합은 독립적이다. 블록당 8워프이며 이 빌드에서는 스레드당 128개 레지스터를 썼고 지역 메모리로 넘친 값이 없었다.
- 투영을 마치면 기존 위치 순서로 나누고 원래 크기 그대로 합성곱·순환 상태·희소 인덱스·출력 투영을 계산한다. 묶음 수가 홀수면 마지막 묶음은 기존 16개 이하 경로로 처리한다. 전문가 공유, 출력층 선별, 첫 토큰까지의 계산은 별도 설정이다.

## 검사와 측정

1. 원본 BF16 체크포인트의 전체 40개 층에서 고정 난수로 만든 서로 다른 128개 입력을 사용한다. 각 위치를 독립적으로 계산한 PyTorch 결과와 두 Rust 경로를 비트 단위로 대조한다. [연산 실험](../../kernels/gb10-qwen4-lowbit/input_panel_run.py)은 층마다 네 묶음을 한 그래프에 넣고 두 그래프의 순서를 바꿔 12회씩 잰다. 입력 결합과 정렬을 포함하며 단위는 32개 위치의 처리 시간이다. 첫 층의 가중치를 개발 중에 사용했다. 이 시험은 실제 디코더의 활성값 분포나 캐시 동작을 대표하지 않는다.
2. CPU에서 17~128개 요청 모두에 대해 두 종류의 어텐션이 원래 순서와 같은지 시험한다. GB10에서는 17~32개 모든 폭에서 1개씩 처리한 값과 비교한다. 17개와 32개를 Compute Sanitizer로 확인한다.
3. [128개 동시 요청](batch128.md)의 40개 층 전체를 실행한다. A는 16개씩, B는 32개씩 읽는다. `--expert-tile 32 --prefill-group 8 --rust-screen`은 공통이다. 같은 프로세스에서 A B B A 순으로 실행하고 뒤 두 회차는 요청 순서를 뒤집는다. B에서 캡처한 그래프마다 QKV+Z 120회, 질의 40회의 순서를 대조한다. 기본 출력 선별은 32개씩 네 번이다. **방식별 유효 디코딩 16,128토큰을 처리한 시간의 합**으로 초당 처리량을 계산한다. 전체 로짓 검사와 그래프 준비는 이 시간에서 제외한다.
4. 일반 생성에서는 원본을 다시 실행하지 않는다. 별도 검증 회차의 ID, 모든 원시 로짓, 종료 억제 점수 및 최종 캐시를 기존 Transformers 실행과 비교한다. 선별을 사용한 시간 측정에서도 생성 ID와 길이가 같아야 한다. [오프라인 검사](../../kernels/gb10-qwen4-lowbit/batch128_check.py)는 그래프 캡처 및 시간표를 다시 대조한다.

## 재현

[128개 기준 기록](batch128.md#재현)과 같은 입력과 이번 커밋의 네 패키지를 준비해 `kernels/gb10-qwen4-lowbit`에서 실행한다. `BATCH128`에는 `reference.json`이 있어야 한다.

```bash
python input_panel_run.py "$CKPT" "$RAW" "$BATCH128"
python -BES input_panel_check.py "$BATCH128" --records "$RAW" --git --write
python batch128_run.py attention "$CKPT" "$RAW" "$PRIVATE" "$HOLDOUT" "$MANY" "$BATCH128"
python -BES batch128_check.py "$BATCH128" --many "$MANY" --records "$RAW" --holdout "$HOLDOUT" --attention --git --write
```

일반 요청에서는 17~128개 배치에 `--rust-attn-proj --attn-tile 32`를 추가한다. 다른 가중치 배치인 `--rust-vector-attn`과 동시에 쓸 수 없다. 요청이 적게 남으면 기존 크기를 쓴다. 기본값은 16이다.
