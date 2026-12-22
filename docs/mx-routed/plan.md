# 처음 보는 과목에서 첫 토큰 규칙을 확인하는 절차

이 절차는 [기존 450문항에서 관찰한 차이](../../reports/qwen4-gb10/mx-routed.md#선택지를-답한-뒤에도-초안을-준비해야-할까)를 보고 정했다. 새 과목에서 얻는 수치를 보기 전에 규칙, 입력, 측정 순서와 주지표를 아래와 같이 고정한다. 과목 분리는 이번 평가에만 적용된다. 모델 학습 자료에 이 질문이 있었는지는 알 수 없다.

## 비교 대상

- [KMMLU의 별도 추출 기록](../../reports/qwen4-gb10/gb10-01/new-subjects/selection.json)에 고정한 10개 과목에서 100개씩, 총 1,000문항을 쓴다. [선택 코드](../../kernels/gb10-qwen4-lowbit/new_subjects.py)는 앞선 다섯 과목의 문제 문장과 겹치는 항목을 제외한다. 이 입력 목록은 별도의 네 모델 비교에 쓰는 것이다. 이 실험은 같은 W4 가중치에서 두 실행 방식을 비교하며 원래의 네 모델 목록은 건드리지 않는다.
- 배치 1, 최대 32개 생성, 탐욕 선택, 같은 W4 전문가와 기본 MTP 깊이 7을 쓴다. A는 첫 토큰 직후 초안을 준비한다. B는 첫 ID가 32~35이면 본 모델로 두 번째 토큰을 먼저 계산한다. 이후 더 생성하는 경우에만 초안을 준비한다. [ID 판정](policy.py)에는 문제, 채점, 나중에 생성될 토큰이나 길이가 들어가지 않는다.
- 두 조건 모두 [같은 스트리밍 루프](streaming.py)를 사용한다. 조건별로 가중치를 다시 맞추거나, 유형별로 가장 빠른 루프를 사후에 고르지 않는다. 종료 또는 길이 한도까지 실행한다. 먼저 끝나는 답도, 채점이 안 되는 답도 포함한다.

## 정확성과 시간

1. [실행기](fresh.py)에서 원래 MTP와 두 실험 경로의 전체 어휘 로짓, 토큰, 채점, 최종 캐시를 매 문항 대조한다. 한 건이라도 다르면 비교를 중단한다. 여기서 원래 MTP는 같은 W4 모델에 장착한 경로다. BF16 출력과의 동등성 검사로 집계하지 않는다.
2. 네 문항으로 두 조건의 스트리밍을 각각 한 번 준비한다. 이후 문항별 A–B–B–A와 B–A–A–B를 번갈아 실행한다. 각 과목에서 각 순서가 50문항이다. 4,000회 모두 토큰과 초안의 길이 이력을 별도의 로짓 검증 실행과 대조한다.
3. [첫 토큰, 마지막 토큰, 전체 시간](../../kernels/gb10-qwen4-lowbit/subject_run.py)을 기록한다. 주지표는 **1,000문항 전체 응답 시간의 단축률**이다. 첫 토큰을 포함해 입력 ID를 보낸 순간부터 생성 함수가 반환할 때까지를 잰다. 응답 시간에는 로짓 수집, 별도의 출력 비교, 모델 로딩, 토큰화와 채점이 들어가지 않는다. 각 문항에서 조건별 두 실행 시간의 평균을 낸 뒤 모든 문항에 대해 합한다. 단축률은 `100 × (1 − B 시간 / A 시간)`이다. 양수이면 B의 시간이 짧았다.
4. 부지표는 과목별 결과, 첫 토큰과 이후 구간, 그리고 A부터 실행한 쌍과 B부터 실행한 쌍의 차이다. 첫 ID가 32~35인 경우에는 두 토큰으로 끝난 답과 더 생성한 답을 나눈다. 다른 ID로 시작해 두 경로가 같은 일을 한 경우도 함께 보고한다. 이 구분은 실행 후 설명할 때만 사용한다.
5. 문항별 쌍을 유지한 채 과목마다 100개를 복원추출하고 10개 과목을 합한다. 파이썬 `random.Random(74119)`로 8,192회 반복한 주지표의 2.5, 97.5 백분위수를 제시한다. 이는 관측한 과목 안에서 질문 구성이 바뀔 때의 변동을 보는 구간이다. GB10 한 대의 시간대별 변동과 다른 하드웨어의 차이는 추정하지 않는다.

## 재현

[기본 실험](README.md#gb10-reproduction)의 빌드, 환경 변수와 `score.json`이 필요하다. [데이터와 소스 리비전](../../kernels/gb10-qwen4-lowbit/new_subjects.py)에서 지정한 CSV도 같은 Hub 캐시에 준비한다. 문제 텍스트나 정답표는 저장소에 올리지 않는다. 저장소 루트의 Bash에서 실행한다.

```bash
python3 -B docs/mx-routed/test_streaming.py
SRC="$PWD/docs/mx-routed"
INPUTS="$PWD/reports/qwen4-gb10/gb10-01"
cd "$BUILD_ROOT/kernels/gb10-qwen4-lowbit"
test "$(git rev-parse HEAD)" = 48fb0cd5c6d51a22899eb0e8484ef2a3b71c01ee
test -z "$(git status --porcelain)"
export PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.676
export PYTHONPATH="$PWD:$PWD/torch-ext:$PWD/../gb10-qwen4-attention/torch-ext:$PWD/../gb10-rmsnorm-gated/torch-ext${PYTHONPATH:+:$PYTHONPATH}"
python3 -PBu "$SRC/fresh.py" --root "$MODEL" --private "$LOCAL_CACHE" \
    --weights "$BANK" --assembler "$PTXAS" --inputs "$INPUTS" \
    --match "$RUN/score.json" --output "$RUN/fresh.json" --mode mtp --split 2 1
```
