# GB10에서 QKV와 Z를 한 번에 처리하면

[CUDA Rust 커널](../../kernels/gb10-qwen4-lowbit/src/qkv.rs) · [저장 순서와 실행](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/qkv.py) · [연산 대조](../../kernels/gb10-qwen4-lowbit/attention_tiles.py) · [전체 모델 교차 측정](../../kernels/gb10-qwen4-lowbit/expert_run.py) · [CPU 검사](../../kernels/gb10-qwen4-lowbit/expert_check.py)

## 고정하는 계산

무손실 Qwen4-35B-A3B에서 [기존 QKV](head-qkv-plan.md)와 같은 16개 부분합을 쓰는 투영 80개를 추가로 바꾼다. 선형 어텐션과 희소 어텐션의 출력은 모두 입력 너비가 4,096이다. 기존 커널이 한 행을 1,024개씩 두 번 읽던 방식을 네 번까지 확장한다. 다른 너비로 덧셈을 재배열하지 않는다. 각 스레드가 진행하는 열의 간격은 16으로 유지한다. 캘리브레이션 문장이나 모델 출력 통계는 사용하지 않는다.

| 행렬 | 층 | 출력 × 입력 | 가중치 수 |
| --- | ---: | ---: | ---: |
| 선형 어텐션 Z | 30 | 4,096 × 2,048 | 251,658,240 |
| 선형 어텐션 출력 | 30 | 2,048 × 4,096 | 251,658,240 |
| 희소 어텐션 쿼리 | 10 | 8,192 × 2,048 | 167,772,160 |
| 희소 어텐션 출력 | 10 | 2,048 × 4,096 | 83,886,080 |
| 합계 | 80 | | 754,974,720 |

`--rust-attn-proj`를 선택하면 `--rust-qkv`도 켜진다. 선형 어텐션의 QKV와 Z는 같은 입력을 읽는다. 2개 이상의 위치를 한 번에 검사할 때 입력을 한 번만 재배열한다. 8,192개 채널과 4,096개 채널을 같은 그리드에 배치하되, 각각 연속된 출력 행렬을 쓴다. 홀수 위치 수를 짝수 너비로 올린 경우 첫 결과의 패딩이 두 번째 결과와 겹치지 않게 한다. 두 가중치의 예외 표는 합치지 않는다. 따라서 다중 토큰 프리필에서는 두 행렬을 독립적으로 복원해 기존 BF16 행렬곱을 호출할 수 있다.

로드 후에 모든 가중치의 BF16 비트를 복원해 원본과 확인한다. 3비트 지수 코드와 예외 표를 사용해도 부호, 지수, 가수는 전부 복원한다. 한 장치에서 합성 입력으로 1~16개 위치를 검사하고 하나라도 어긋나면 새 경로를 거부한다. 토큰을 생성할 때 기준값을 다시 구하지 않는다. 이 변경은 원본의 비트를 유지하는 경로다. [초안의 저비트 양자화](experts-plan.md)나 [목표 모델의 손실 압축](lowbit.md)과 적용 대상이 다르다.

## 비교 순서

배치 1, 40개 층, 캐시 2,048칸, 기본 생각 모드, 그리디 생성, 512토큰 한도를 유지한다. 공개 12문항의 두 태그에 대해 A B C D D C B A 순서로 실행한다. 모든 조건에서 W4 출력층 선별과 무손실 QKV, Rust 전문가, 최대 7개 MTP 후보, W1A8 어휘 검색, Q와 출력의 W8A8, 라우팅 전문가의 W4A8, 프리필 가중치 보존을 사용한다. 네 조건 모두 같은 로드에서 시작한다. 저장 순서 변환과 그래프 캡처는 요청 시간에서 제외한다.

| 조건 | 게이트·라우터·희소 K/V 사본 | 추가 투영 80개와 QKV+Z |
| --- | --- | --- |
| A | 끔 | 끔 |
| B | 켬 | 끔 |
| C | 켬 | 켬 |
| D | 끔 | 켬 |

주 비교 **B → C**는 [직전 게이트·K/V 실험](gate-kv-plan.md)의 두 최적화를 유지한 상태에서 새 투영을 추가한다. A → D로 추가 사본이 없을 때도 이득이 있는지 확인한다. A → B와 D → C는 공유 게이트와 K/V만 바꾼 대조다. 각 쌍의 생성 ID 해시와 종료 사유, 초안의 생성·검증·채택 기록을 비교한다. 실제 모델의 2개 입력에서 각 128토큰의 원시 로짓과 처리 점수, ID 및 캐시도 확인한다. 마지막에 저장 형식을 되돌리고 C를 다시 만든 뒤 가중치 복원, 자연 종료 282건과 경계 조건을 검사한다.

연산별 시간은 선형 어텐션 8층과 희소 어텐션 8층의 실제 가중치에 합성 BF16 활성값을 넣어 측정한다. 각 입력은 1~16개 위치다. QKV+Z에 대해서는 기존, 추가 저장 형식만 변경, 두 투영을 함께 실행하는 세 경우를 여섯 가지 순서로 두 번씩 잰다. 나머지는 두 경로의 순서를 번갈아 바꾼다. 8개 층을 담은 CUDA 그래프를 네 번씩 재생하는 12쌍을 비교한다. 위치마다 개별 BF16 행렬곱으로 계산한 값과 비트 단위로 대조한다. 입력 너비와 워프 수는 별도 탐색 후 이 비교 전에 고정한다.

## 실행

[빌드 안내](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)의 네 패키지를 같은 커밋으로 빌드한다. 해당 가이드와 [직전 실험](gate-kv-plan.md)의 로컬 모델, 원본 결과, 비공개 입력, 공개 문항과 실행 기록 경로를 지정하고 `kernels/gb10-qwen4-lowbit`에서 실행한다. 새 결과는 빈 디렉터리에만 기록한다.

```bash
mkdir -p "$RUN/attention-tiles" "$RUN/attn-proj"
python attention_tiles.py "$CKPT" "$RUN/attention-tiles" --records "$RAW"
python -BES attention_tiles_check.py "$RUN/attention-tiles" --records "$RAW" --git --write
python expert_run.py --attn-proj "$CKPT" "$RAW" "$PRIVATE" "$PRIOR" "$SUITE" "$RUN/attn-proj"
python -BES expert_check.py --attn-proj "$RUN/attn-proj" --records "$RAW" --prior "$PRIOR" --git --write
```

## 같은 연산의 예열과 반복 횟수를 늘리면

[재측정 결과](rust.md#같은-투영을-충분히-예열한-뒤)를 얻으려면 최초 실험의 `attention-tiles/tiles.json`과 새로운 빌드가 필요하다. 초기 측정과 두 번째 측정은 각각 기록에 명시된 커밋에서 실행한다. 측정 순서, 입력과 출력의 SHA-256, 저장된 가중치의 구성 및 Rust PTX가 같은지 비교한다. 구간마다 여덟 층을 묶은 그래프를 32번 재생하고, 측정 전에는 각 경로를 256회씩 번갈아 실행한다.

```bash
mkdir -p "$RUN/attention-tiles/steady"
python attention_tiles.py "$CKPT" "$RUN/attention-tiles/steady" --records "$RAW" \
    --steady "$RUN/attention-tiles"
python -BES attention_tiles_check.py "$RUN/attention-tiles/steady" --git --write \
    --steady --first "$RUN/attention-tiles" --records "$RAW"
```
