# 공유 전문가와 희소 어텐션에 같은 Rust 투영을 쓰는 실험

[선형 어텐션 QKV 실험](head-qkv-plan.md) · [CUDA Rust](../../kernels/gb10-qwen4-lowbit/src/gate_kv.rs) · [그래프를 만들 때의 검사](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/gate_kv.py) · [측정 코드](../../kernels/gb10-qwen4-lowbit/expert_run.py) · [검사 코드](../../kernels/gb10-qwen4-lowbit/expert_check.py)

## 어떤 계산을 바꾸는가

Qwen4-35B-A3B에서 서로 다른 선형 연산이 같은 입력을 읽고 같은 순서로 열을 더하는 경우가 있다. 입력 너비가 2,048이고 행마다 32개 부분합을 만드는 연산들을 다음과 같이 묶는다.

| 적용 위치 | 행 구성 | 출력 |
| --- | --- | --- |
| 40개 MoE 층 | 게이트 512 + 업 512 + 라우터 256 | SiLU를 적용한 게이트와 업의 곱, 전문가별 점수 |
| 10개 희소 어텐션 층, 캐시 2,048칸 | 키 512 + 값 512 + 인덱스 키 128 | KV, 인덱스 키 |
| 같은 층, 2,048칸 초과 | 키 512 + 값 512 + 인덱스 쿼리·키 640 | KV, 인덱스 쿼리와 키 |

한 워프가 BF16 가중치 한 행을 읽는다. 원소마다 부호와 가수는 그대로 두고 3비트 지수와 예외 표를 쓴다. 32칸씩 열을 이동하며 쌓은 FP32 부분합을 16·8·4·2·1칸 간격으로 합한다. 곱과 덧셈을 분리하고 SiLU도 입력과 출력에서 BF16 반올림을 거친다. 라우터의 softmax와 상위 8개 전문가의 동점 처리는 기존 코드를 유지한다. [선형 어텐션 QKV](../../kernels/gb10-qwen4-lowbit/src/qkv.rs)는 16개 부분합을 쓰므로 별도 커널을 유지한다.

프롬프트를 처리할 때는 기존 BF16 행렬을 쓴다. 디코더를 열 때만 위 행렬을 변환해 원본과 대조하고, 닫을 때 사본을 해제한다. 이 옵션은 메모리를 추가로 요구한다. 용량 2,048에서 50개 사본은 기본적으로 (40 × 1,280 + 10 × 1,152) × 2,048 × 11.5 / 8바이트를 쓰며 예외 배열은 별도로 센다. 디코딩 중에 원본 행렬을 다시 계산하거나 채점 결과를 읽지 않는다.

## 측정 전 고정한 조건

[출력 후보를 거르는 W4A8 방식](../../kernels/gb10-qwen4-lowbit/SCREENING.md), 모든 라우팅 전문가의 무손실 지수 압축, W8A8과 W4A8을 섞은 MTP, W1A8 초안 검색, 최대 7개 제안과 중단 기준을 고정한다. 모델·어휘·프롬프트와 생성 조건은 [직전 비교](head-qkv-plan.md)와 같다. 이번에는 네 조건 모두 W4 출력 색인을 사용한다. 주 비교는 **D → C**로, 직전의 두 변경을 함께 쓴 설정에서 새 커널만 추가한다.

| 조건 | 선형 어텐션 QKV | 공유 게이트·라우터 및 희소 어텐션 |
| --- | --- | --- |
| A | 기존 | 기존 |
| B | 기존 | Rust |
| C | Rust | Rust |
| D | Rust | 기존 |

1. 같은 프로세스에서 A B C D D C B A 순으로 실행한다. 매번 디코더를 다시 만들고 24개 공개 입력에서 최대 512토큰을 생성한다. 질문 12개의 두 가지 표기와 두 번의 반복을 독립 문항 48개로 세지 않는다. 디코딩 속도는 첫 토큰을 빼고, 첫 토큰 포함 처리량은 전체 응답 시간으로 따로 계산한다.
2. 네 경로 사이의 모든 제안 수와 채택 수가 같아야 한다. 매 실행에서 고정 길이 생성의 원시 로짓, 처리한 점수, 생성 ID와 상태를 원본과 대조한다. 공개 입력에서는 생성 ID 해시와 종료 사유를 검사한다. C에서 추가로 한국어 객관식과 JSON 생성 답변, 경계 조건을 검사한다.
3. A → B로 QKV를 바꾸지 않은 경우를 확인한다. B → C와 A → D는 QKV 효과이고 A → C는 합계다. 계산 시간 외에 그래프 준비와 사본의 용량도 보고한다. 새 커널의 효과를 Transformers 원본부터의 총 개선으로 계산하지 않는다.
4. [별도 450회 평가](evaluation-plan.md)에서는 C의 전체 로짓 생성과 ID 전용 생성을 분리한다. 각 문제에서 전체 어휘의 로짓 해시와 실제 생성 토큰을 원본과 비교하고 시간은 ID 전용 경로에서만 집계한다.

## 재현 명령

[빌드](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)와 [비교 입력 준비](../../kernels/gb10-qwen4-lowbit/STREAM.md)를 마치고 `kernels/gb10-qwen4-lowbit`에서 실행한다. `RAW`는 모델별 검증 기록, `PRIVATE`은 로컬 검사용 파일, `PRIOR`는 가속 전후의 기준 기록, `SUITE`는 공개 12문항 원문 파일이다. `RUN`은 새 결과를 저장할 폴더다. 저장소의 전체 Git 이력이 필요하다.

```bash
mkdir -p "$RUN/tiles" "$RUN/cross"
python gate_tiles.py "$CKPT" "$RUN/tiles" --records "$RAW"
python -BES gate_check.py "$RUN/tiles" --records "$RAW" --git --write
python expert_run.py --gate-kv "$CKPT" "$RAW" "$PRIVATE" "$PRIOR" "$SUITE" "$RUN/cross"
python -BES expert_check.py --gate-kv "$RUN/cross" --records "$RAW" --prior "$PRIOR" --git --write
```

## 같은 투영을 예열하고 다시 측정하기

첫 실험의 반복 시간이 짧아 추가로 측정했다. 앞 실험의 입력, 압축한 가중치, 원본 복원과 투영 결과, 라우팅 결과가 모두 같은지를 먼저 확인한다. 연산과 위치 수를 바꿀 때마다 두 그래프를 256쌍 예열한다. 측정 순서는 앞과 같이 12쌍이며, 한 구간에서 32회 재생한다. 두 실험은 다른 시점에 실행했으므로 그래프 예열과 재생 횟수의 효과를 따로 식별하지는 못한다.

```bash
mkdir -p "$RUN/tiles/steady"
python gate_tiles.py "$CKPT" "$RUN/tiles/steady" --records "$RAW" --steady "$RUN/tiles"
python -BES gate_check.py "$RUN/tiles/steady" --records "$RAW" --git --write \
    --steady --short "$RUN/tiles"
```

[결과와 해석](rust.md#공유-게이트라우터와-희소-어텐션-투영) · [여러 요청에서의 비교 설계](concurrency-plan.md#12개16개-요청에서-투영-커널의-효과-분리)
