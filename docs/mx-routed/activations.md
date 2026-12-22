# W4에서 활성값만 바꿨을 때의 정답 변화

[첫 토큰 실험](plan.md)에서 전문가가 W4인 경로는 새 과목 1,000문항 중 591개를 맞혔다. 원래 BF16 모델은 628개였다. 답이 줄어든 이유를 살펴보기 위해 이 비교를 추가한다. 기존 결과를 본 뒤 정한 **사후 진단**이다. 같은 표본을 다시 사용하므로 새로운 일반화 검정으로 간주할 수 없다.

## 고정할 비교

[실행 파일](activations.py)은 [전체 모델 실행기](full.py)에서 같은 W4 가중치를 복원한 PyTorch 행렬곱을 사용한다. 교체하는 부분은 40층의 라우터가 선택한 전문가다. 두 조건 모두 입력 행마다 같은 계산 절차로 전문가를 선택한다. 활성값 때문에 앞 층의 출력이 달라지면 뒤의 라우터가 고르는 전문가도 달라질 수 있다.

- `expanded4`는 원래 [W4 전문가](grouped.py)를 복원한다. 두 투영의 입력을 모두 32개 단위의 E2M1과 배율로 반올림한 뒤 BF16으로 풀어 쓴다. 모든 문항에서 기존 CUDA Rust 및 MTP 경로와 토큰열, 전체 어휘 로짓과 마지막 캐시를 대조한다. 하나라도 다르면 차이를 먼저 조사한다.
- `expanded16`은 같은 가중치와 행렬곱을 쓴다. 두 투영에 들어가는 BF16 활성값을 그대로 둔다. 이때도 게이트 입력의 16비트 표현으로 같은 SiLU 표를 조회하고 BF16 곱셈을 적용한다. [원래 게이트 연산](device.rs)과 일치하는지 확인할 때는 512열 결과를 가로로 네 번 반복해 2,048열 반올림기에 넣는다. 이렇게 하면 32개씩 묶은 구간과 행별 최댓값이 유지된다. 원래 512열 반올림 결과를 반복한 값과 원소별 비트를 대조한다.
- `ring`은 같은 공유 가중치 캐시의 W3 모델로 실행한다. 위의 두 조건에서 라우팅 전문가를 교체하기 전의 상태다. W4와 비교하면 가중치 표현과 구현도 바뀌므로 활성값 하나의 효과를 추정하는 데 쓰지 않는다.

[같은 1,000문항](../../reports/qwen4-gb10/gb10-01/new-subjects/selection.json)을 조건별 독립 프로세스에서 최대 32토큰까지 탐욕 생성한다. 정답과 오답이 바뀐 두 방향, 문자열에서 첫 선택지를 읽지 못한 횟수, 첫 단계 A~D 로짓의 최고점과 실제 생성 답안, 원본 BF16과 달라진 토큰과 로짓을 구분한다. **주된 대조는 `expanded4`와 `expanded16`의 짝지은 생성 답안**이다. 점수가 유리한 과목만 고르지 않는다. 전체 모델을 BF16으로 복원한 결과와는 구분한다. 이 비교에서는 실행 시간을 재지 않는다.

## 재현

[기본 모델 준비](README.md#gb10-reproduction)와 [초안 비교](plan.md#재현)를 마친 뒤 같은 환경을 쓴다. `SRC`는 이 디렉터리, `RUN`은 `fresh.json`이 있는 출력 디렉터리다. `BUILD_ROOT`는 [같은 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/commit/48fb0cd5c6d51a22899eb0e8484ef2a3b71c01ee)의 깨끗한 작업 트리다. 가중치 파일을 포함한 전처리 결과는 저장소에 넣지 않는다.

```bash
cd "$BUILD_ROOT/kernels/gb10-qwen4-lowbit"
for mode in expanded4 expanded16 ring; do
  EXPERT_ACTIVATION="$mode" python3 -PBu "$SRC/activations.py" \
    --root "$MODEL" --private "$LOCAL_CACHE" --weights "$BANK" --assembler "$PTXAS" \
    --inputs "$INPUTS" --match "$RUN/fresh.json" --output "$RUN/$mode.json" \
    --mode score --split 2 1
done
```
