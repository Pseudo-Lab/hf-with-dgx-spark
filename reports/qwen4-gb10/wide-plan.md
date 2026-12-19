# 일곱 후보로 넓힌 MTP와 지수 복원 비교 방법

[처음 다섯 후보 실험](experts-plan.md) · [명령행에서 사용하기](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md#mtp-후보를-일곱-개까지-검증하려면) · [가중치 복원 코드](../../kernels/gb10-qwen4-lowbit/src/exponent.rs) · [검증과 상태 복구](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/target.py)

## 한 번 더 제안할 가치가 있을까

앞의 토큰이 틀리면 뒤의 후보는 모두 버린다. 긴 후보가 유리하려면 **검증 한 번에 확정할 수 있는 토큰 수**가 계산 시간보다 더 빠르게 늘어야 한다. [SVIP](https://arxiv.org/abs/2411.18462)는 초안의 엔트로피로 길이를 조절한다. [LibraSpec](https://arxiv.org/abs/2608.08721)은 병렬 초안에서 후보를 더 검증할 때 얻는 이득과 비용을 비교한다. 여기서는 한 번에 하나씩 제안하는 Qwen 4의 MTP를 쓴다. 추가 후보를 만들 때도 시간이 들기 때문에 **제안한 수, 실제로 검증한 수, 최종 채택한 수**를 따로 기록한다.

1. 두 정책 모두 W1A8 검색 결과의 상위 128개 어휘에 대해 점수를 다시 구한다. 이 집합에 한정한 소프트맥스 최댓값의 누적 곱을 사용한다. 후보 열의 길이를 결정하는 신호다. 잘못된 후보가 이 값만으로 채택되는 경우는 없다.
2. 기존 `--mtp-auto`는 최대 5개다. 누적 곱이 0.80 이상이면 한 번 더 제안하고 0.35보다 작으면 방금 제안한 후보를 검증에서 뺀다. `--mtp-wide`는 최대 7개로 늘리고 이 값을 각각 0.75와 0.45로 정한다. **길이와 두 기준이 함께 바뀐다.** 두 방식 모두 최소 한 후보를 검증한다. 남은 공간이 한 토큰이면 목표 모델만 호출한다. 종료 직전에도 선택한 정책의 기준을 적용한다.
3. 값과 최대 길이는 [기존 개발용 여섯 입력](experts-plan.md#바꾸는-두-가지)의 중간 상태와 실제 생성으로 검토했다. 128토큰 두 문항, 공개 속도 입력 중 네 문항의 첫 192토큰이다. [SAM Decoding](https://arxiv.org/abs/2411.10666)의 접미사 활용 아이디어도 검토했다. 첫 후보와 과거의 이어질 토큰이 같을 때 나머지를 복사하는 단순 규칙은 이 입력들의 시간 추정에서 이득이 없어 제외했다. 원 논문의 알고리즘을 재현한 결과로 해석할 수 없다.
4. MTP 가중치에는 여섯 입력을 사용하지 않는다. W4A8과 W8A8의 스케일은 가중치와 실행 시점의 활성값에서 계산한다. 정밀도를 내리는 대상은 제안용 행렬이다. 검증에는 40층 전체의 무손실 BF16 가중치와 원본의 연산 순서를 유지한다.

## 두 변수의 전체 모델 비교

[실행 프로그램](../../kernels/gb10-qwen4-lowbit/expert_run.py)에서 `--wide`를 선택하면 다음 표를 사용한다. 모든 조건이 지수 압축, W1A8 어휘 검색, ID 전용 출력층 선별 및 별도 프리필 사본 3,196,059,648바이트를 사용한다. 앞선 [저장 형식 교차 실험](experts-plan.md)에는 프리필 사본이 없다.

| 조건 | MTP 정책 | MTP의 Q·출력 투영 | MTP 라우팅 전문가 | 초안과 검색(바이트) |
| --- | --- | --- | --- | ---: |
| A | 최대 5 | W8A8 | W4A8 | 581,592,576 |
| B | 최대 7 | W8A8 | W4A8 | 581,592,576 |
| C | 최대 7 | W4A8 | W4A8 | 569,009,664 |
| D | 최대 5 | W4A8 | W4A8 | 569,009,664 |

- **주 비교는 A → B**다. D → C는 Q와 출력을 4비트로 내렸을 때의 정책 효과다. B → C와 A → D는 정책을 고정하고 투영 정밀도만 바꾼다. 정책과 정밀도를 함께 바꾸는 A → C도 기록한다.
- 같은 프로세스에서 A B C D D C B A 순으로 각 24개 공개 요청을 실행한다. 매번 2회 예열 후 동시 요청 1개, 새 문맥, 용량 2,048, 최대 생성 512로 설정한다. 처리량은 해당 구간 토큰 수의 합을 시간의 합으로 나눈다. 검증 그래프 생성 비용과 초안 단독 시간을 따로 기록한다.
- 매 회차 두 128토큰 입력에서 전체 로짓, 처리된 점수, ID, 캐시를 대조한다. 별도 ID 전용 호출에서도 ID와 캐시를 확인한다. 24개 요청의 입력과 출력 해시, 종료 사유 및 같은 설정의 반복별 제안·채택 분포도 대조한다. 전체 측정 후 B에서 강제 재생 및 28개 길이 경계, 250개 한국어·32개 JSON 생성 결과를 검사한다. 이전 형식과 지수 압축 가중치를 모두 복원해 원본에 대조한다.
- B는 [450문항](holdout.md)에서도 먼저 모든 출력 위치의 원시 로짓 해시와 채점을 검사하고 독립된 ID 전용 호출의 시간을 잰다. 두 호출에서 제안과 확정 통계도 같아야 한다. 이미 기존 실험에서 정답률을 살펴본 패널을 같은 설정으로 재사용한다.

## 지수 예외를 복원하는 연산 비교

[측정 결과와 예외](rust.md#예외-지수를-한-번씩만-풀면) · [시간과 속도비](gb10-01/escape-tiles/summary.csv)

64개 가중치마다 최대 8개의 예외를 4비트씩 저장한다. [이전 커널](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/cc2e587c0b485f8b0624ec98f933d2eeabd714f6/kernels/gb10-qwen4-lowbit/src/exponent.rs)은 다음 네 값에 맞춰 예외 비트를 이동하며 복원했다. 새 커널은 여덟 예외를 두 레지스터에 미리 펼친다. 네 개 중 몇 개가 예외인지 바이트별로 누적해 `prmt.b32`가 읽을 위치를 구한다. 한 묶음에서 최대 여덟 개이므로 누적값을 8배해도 다음 바이트에 올림이 넘어가지 않는다. 예외용 공간이 부족하거나 지정 범위를 벗어난 묶음은 기존과 같은 전체 지수 배열을 사용한다.

[연산 실험](../../kernels/gb10-qwen4-lowbit/expert_tiles.py)은 저장 규격과 수치 계산을 고정한 비교도 제공한다. 기존 12.25비트 경로, 새 지수 복원, 이전 지수 복원을 한 프로세스에 올린다. 두 지수 형식은 패킹한 모든 버퍼가 같아야 한다. [38개 조건](experts-plan.md#전문가-연산과-별도-평가)마다 가능한 여섯 가지 실행 순서를 두 차례씩 돌려, 각 구현이 각 순서에 네 번씩 오게 한다. 각 조건의 속도비는 12쌍의 중앙값이다. 복원 코드와 커널 실행 구성이 함께 바뀐다. 모든 연산은 별도 PyTorch 계산과 BF16 비트가 일치해야 한다.

## 재현

[환경과 원본 기록](experts-plan.md#실행)을 준비하고 저장소 루트에서 실행한다. 새 네 패키지는 같은 커밋에서 빌드한다. 이전 저비트 패키지도 별도 디렉터리에서 같은 버전의 Kernel Builder로 빌드한다. `PREV`는 비어 있는 절대 경로, `RUN`은 측정 폴더다.

```bash
git worktree add --detach "$PREV" cc2e587c0b485f8b0624ec98f933d2eeabd714f6
previous="$PREV/kernels/gb10-qwen4-lowbit"
(cd "$previous" && bash build.sh)
cd kernels/gb10-qwen4-lowbit
python expert_tiles.py "$CKPT" "$RUN/escape-tiles" --records "$raw" --previous "$previous"
python -BES expert_tiles_check.py "$RUN/escape-tiles" --records "$raw" --git --write
python expert_run.py "$CKPT" "$raw" "$private" "$prior" "$PUBLIC" "$RUN/wide" --wide
python -BES expert_check.py "$RUN/wide" --wide --records "$raw" --prior "$prior" --git --write
python rust_evaluation.py "$CKPT" "$raw" "$private" "$holdout" "$RUN/wide-evaluation" --wide
python -BES rust_check.py "$RUN/wide-evaluation" --wide --records "$raw" --holdout "$holdout" \
    --response "$response" --git --write
```
