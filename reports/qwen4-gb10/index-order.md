# 32K 캐시에서 희소 어텐션의 마지막 네 키가 바뀐 이유

[수정한 내적](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/5f9f627efa86e363947ef9b900fce3966332a876/kernels/gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/ranking.py) · [회귀 시험](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/5f9f627efa86e363947ef9b900fce3966332a876/kernels/gb10-qwen4-attention/tests/test_ranked.py) · [장치 실행](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/5f9f627efa86e363947ef9b900fce3966332a876/kernels/gb10-qwen4-lowbit/index_order_run.py) · [기록 검사](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/5f9f627efa86e363947ef9b900fce3966332a876/kernels/gb10-qwen4-lowbit/index_order_check.py) · [GB10 원자료](gb10-01/selector/index-order.json)

**32,768칸을 예약하고 네 질의를 한꺼번에 계산하면 단독 질의와 FP32 덧셈 순서가 달랐다.** 실제 입력 길이가 2,052여도 발생한다. 잘못될 수 있는 부분은 상위 512개 그룹을 선택하기 **전**의 점수다. 선택 과정에서 네 키를 다른 네 키로 바꾸는 입력을 만들었다. 네 질의에서 마스크 32개와 어텐션 출력 16,384개가 원본과 달랐다. 수정 후 두 차이는 모두 0이었다. 이 실험으로 자연어 답변이 달라지는 빈도를 추정할 수는 없다.

[해당 변경 전](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/68bada5dc6409841698fee5cec79147f7b7e9089/kernels/gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/ranking.py)의 32K 캐시 결과는 검사한 입력에만 적용된다. 2,048칸을 쓰는 짧은 문맥에서는 이 점수로 그룹을 제거하지 않는다.

[보정 후 32,257토큰을 읽고 실제 답변을 대조한 결과](ranked-suffix.md)

## 숫자 세 개로 차이를 재현하기

Qwen 4는 연속한 네 키를 한 그룹으로 묶는다. 그룹 점수는 헤드 네 개에서 길이 128인 내적을 각각 구한 뒤 음수를 0으로 잘라 합하고 √128로 나눈다. 다음 수치는 공통 배율을 적용하기 전이다.

1. 첫 헤드의 질의에서 인덱스 0, 1, 16에만 1을 둔다. 나머지 헤드는 전부 0이다. 0부터 시작하는 그룹 0~510의 점수는 1, 그룹 511의 점수는 2⁻²⁶이다.
2. 그룹 512의 세 성분은 `1, 2⁻²⁵, −1`이다. 단독 질의는 `(1 − 1) + 2⁻²⁵`이므로 그룹 512가 마지막 자리를 차지한다. 네 질의를 한 번에 계산한 기존 경로는 `(1 + 2⁻²⁵) − 1`이다. 첫 덧셈에서 FP32 반올림으로 작은 항이 사라진다. 그룹 511을 선택한다.
3. 일반 어텐션의 Q와 K는 0으로 만들어 보이는 키에 같은 확률을 준다. 그룹 512의 V만 1이다. 위치 2,051~2,054에서 [Transformers의 그룹 선택](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/5f9f627efa86e363947ef9b900fce3966332a876/kernels/gb10-qwen4-attention/tests/test_ranked.py)과 PyTorch의 단일 위치 SDPA로 구한 BF16 출력은 2⁻⁹이다. 기존 경로는 0이었다. 4개 위치 × 16개 헤드 × 256개 성분 전부가 바뀐다.

## 왜 최대 세 질의인가

최대 8,192개 그룹의 키를 준비한 행렬에서는 **최대 세 질의, 즉 12개 행**씩 곱한다. 1,024·2,048·4,096개 그룹에서는 기존처럼 네 질의씩 곱한다. 분할은 헤드 점수만 만들 때 일어나며, 실제 답을 만들 때 비교용 계산이나 CPU로 값을 전송하는 단계는 없다.

- 128개 성분 중 세 개를 고르는 341,376가지 조합마다 `+2³⁵`와 `−2³⁵`를 넣고 나머지 한 곳에 1을 놓는 세 가지 경우를 실행했다. 1이 남는 위치를 확인한다. [기존 프리필 검사](../../kernels/gb10-qwen4-attention/SELECTOR.md)와 달리 여기서는 짧은 질의 행 수를 그대로 두고 키의 열에 시험값을 넣었다. 4개 예약 크기와 1~4개 질의를 조합한 16가지로 비교했다.
- 단독 질의에 맞는 순서는 열 번호를 16으로 나눈 나머지별로 8개씩 차례로 더하고 그 16개 부분합을 차례로 더하는 방식이다. 예외 한 가지는 열 0~63과 64~127을 각각 차례로 더한 뒤 합치는 순서와 일치했다. 변경 후 전체 16가지에서 단독 질의와 같은 지문을 얻었다.
- 임의 BF16 입력은 1~8개와 16개 질의를 사용했다. 전체 3,194,880개 내적의 FP32 비트가 수정 후 단독 실행과 일치했다. 다음은 8,192개 그룹을 둔 경우다. 점수 차이 수와 실제 마스크가 바뀌는 횟수는 구별해야 한다.

| 질의 수 | FP32 내적 수 | 수정 전 차이 | 수정 후 차이 |
| ---: | ---: | ---: | ---: |
| 1 | 32,768 | 0 | 0 |
| 3 | 98,304 | 0 | 0 |
| 4 | 131,072 | 74,166 | 0 |
| 7 | 229,376 | 74,166 | 0 |
| 8 | 262,144 | 146,492 | 0 |
| 16 | 524,288 | 296,137 | 0 |

실제 길이로 줄인 단일 질의 행렬곱도 별도로 계산했다. 513~8,192개 그룹 각각에 한 질의를 골라 네 헤드의 점수 전체를 대조했다. **7,680개 길이에서 133,708,800개 FP32 결과**가 예약 공간에서 계산한 유효 열과 모두 일치했다. 이 순서는 장치와 라이브러리 버전, 형상에 의존한다. 다른 실행 환경에서도 동일할 것이라고 가정하지 않는다.

## 재현

GPU 없이 원자료를 검사하려면 저장소 루트에서 실행한다. 전체 커밋 이력이 없으면 `--git`을 뺀다.

```bash
python3 -BES kernels/gb10-qwen4-lowbit/index_order_check.py --git
```

하드웨어 검사는 [측정 커밋](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/5f9f627efa86e363947ef9b900fce3966332a876/kernels/)에서 네 패키지를 빌드한 후 `kernels/gb10-qwen4-lowbit`에서 실행한다. `RUN`은 빈 결과 디렉터리다. 합성 BF16 입력을 사용하며 모델 파일이 필요 없다.

```bash
python -B index_order_run.py "$RUN/index-order.json"
python -BES index_order_check.py "$RUN/index-order.json" --git
```
