# 선형 어텐션 QKV와 4비트 출력 후보를 따로 측정하는 방법

[지수 복원 원리](experts-plan.md) · [일곱 후보 기준](wide-plan.md) · [후보를 제외할 수 있는 조건](../../kernels/gb10-qwen4-lowbit/SCREENING.md) · [실행 옵션](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md#선형-어텐션의-qkv를-더-작게-저장하려면)

## 검증할 변경

한 번의 검증에서 다음 토큰을 여러 개 확정하면 목표 모델의 가중치를 읽는 횟수가 줄어든다. 여기서는 후보의 생성 조건을 고정하고 **검증할 때 읽는 데이터의 양**을 줄인다.

1. [QKV 커널](../../kernels/gb10-qwen4-lowbit/src/qkv.rs)은 한 워프가 2행 × 1,024열 단위로 압축된 가중치를 읽는다. [변환 코드](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/qkv.py)는 기존 전문가용 지수 복원기를 쓸 수 있게 순서를 먼저 바꾼다. 부호와 가수는 그대로 두고 64개마다 3비트 지수와 예외용 32비트를 쓴다. 이 안에 담기지 않는 지수는 별도 표에 원래 바이트를 모두 저장한다. 나눠 읽는 중에도 16개 부분합의 열 순서와 마지막 네 번의 덧셈 순서를 고정한다. 적용 대상은 선형 어텐션 30개의 8,192 × 2,048 QKV 투영이다. 4개 층의 개발 측정에서 일관된 개선을 보이지 않은 Z와 출력은 그대로 둔다.
2. [출력 후보 선별](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/grouped_head.py)은 128열씩 묶은 W4A8 내적으로 상한을 계산한다. 열 순서는 모델의 마지막 정규화 계수만으로 정한다. 별도 입력이나 활성값 표본으로 보정하지 않는다. 상한이 낮아 탈락이 확실한 토큰만 제외한다. 나머지는 원본 BF16 가중치를 복원해 점수를 다시 계산한다. 로짓을 요청하거나 강제로 토큰을 재생할 때는 전체 어휘를 계산한다.

두 변경 모두 로드 시점의 구조 검증과 변환을 포함한다. 요청마다 원본 모델을 다시 실행하지 않는다. 지원 환경과 입력 범위 밖의 수치까지 검증한 것으로 해석할 수 없다.

## 같은 모델에서의 비교

네 조건 모두 Qwen4-35B-A3B의 전체 40개 층, 무손실 지수 압축 전문가, 2,048 위치, 배치 1, greedy, 프리필 사본을 쓴다. 공개 24개 요청은 원본 토크나이저의 기본 생각 모드를 쓰고, 짧은 문항과 긴 코드의 고정 길이 검사는 생각 모드를 끈다. W1A8 검색과 MTP W8A8·W4A8 초안으로 최대 7개를 제안한다. 이 조건은 이전 [정책 비교](wide-plan.md)의 B와 같다. 한 조건에서 바꾼 설정이 다른 조건에 남지 않도록 디코더를 다시 만든다.

| 조건 | 출력 후보 색인 | QKV 가중치 |
| --- | --- | --- |
| A | W5 | 기존 12비트와 보조 표 |
| B | W4 | 기존 12비트와 보조 표 |
| C | W4 | 지수 3비트와 예외 표 |
| D | W5 | 지수 3비트와 예외 표 |

- **주 비교는 A → C**다. A → B와 D → C는 색인만 바꾼다. A → D와 B → C는 QKV만 바꾼다. 결과를 보기 전에 이 순서로 분석 대상을 고정한다.
- [전체 모델 실행](../../kernels/gb10-qwen4-lowbit/expert_run.py)은 A B C D D C B A 순이다. 매회 공개 12문항과 두 태그에서 512개씩 생성한다. 각 조건에서 48회에 걸친 디코딩 시간과 전체 시간의 합으로 각각 처리량을 구한다. 반복 48건은 서로 독립적인 48문항이 아니다. 각 조건의 관측을 앞·뒤로 나누고, 질문을 하나씩 제외했을 때의 변화도 본다.
- 네 조건에서 **초안 자체와 검증 후보 수, 최종 채택 분포도 일치**해야 한다. 192개 요청의 생성 ID를 원본과 대조한다. 또 매회 49·847토큰 프롬프트에서 128토큰씩 전 어휘의 원시 점수와 캐시, ID만 요청한 결과와 캐시를 대조한다. 주 후보 C에서는 전체 측정 뒤 원본 가중치의 복구, 282개 자연 응답의 ID, 경계 28개와 강제 재생도 검사한다. [별도 평가](evaluation-plan.md) 450건은 전 어휘 점수를 기록하는 실행과 ID만 사용하는 실행을 분리한다.
- [투영 단독 측정](../../kernels/gb10-qwen4-lowbit/qkv_bench.py)은 기존 [투영 비교](gb10-01/projection/rows.json)의 체크포인트 8개 층과 고정 난수 입력을 다시 쓴다. 1~16행 각각에 대해 두 구현의 출력과 원본 한 행씩의 결과를 대조한다. 각 순회에서 8개 층을 넣은 CUDA 그래프를 4번 재생하고 이벤트 시간으로 측정한다. 12쌍을 순서 교대로 재며 홀수 행의 채우기와 입력 재배치를 포함한다. 실제 프롬프트 처리와는 별도다.

## 재현

[공통 환경](experts-plan.md#실행)에서 네 패키지를 새로 빌드한다. 루트에서 `kernels/gb10-qwen4-lowbit`로 이동한 다음 실행한다. `$RUN`은 결과를 저장할 새 디렉터리다.

```bash
python qkv_bench.py "$CKPT" "$RUN/qkv" --records "$raw"
python -BES qkv_check.py "$RUN/qkv" --records "$raw" --git --write
python expert_run.py "$CKPT" "$raw" "$private" "$prior" "$PUBLIC" "$RUN/head-qkv" --head-qkv
python -BES expert_check.py "$RUN/head-qkv" --head-qkv --records "$raw" --prior "$prior" --git --write
python rust_evaluation.py "$CKPT" "$raw" "$private" "$holdout" "$RUN/head-qkv-evaluation" --head-qkv
python -BES rust_check.py "$RUN/head-qkv-evaluation" --head-qkv --records "$raw" --holdout "$holdout" \
    --response "$response" --git --write
```
