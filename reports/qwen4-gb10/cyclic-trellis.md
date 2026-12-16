# 트렐리스 양자화에서 경로의 끝을 처음과 연결하면

[비교 대상과 부호 탐색](signed-scales-plan.md) · [인코더](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/trellis.py) · [두 가지 저장 배치의 복원](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/tc_matrix.py) · [디코딩 투영](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/tc_project.py)

## 같은 32개 기호로 시작 상태까지 표현하기

2비트 또는 3비트로 양자화한 전문가의 각 가중치를 복원할 때는 현재 기호와 이전 4비트를 함께 본다. 기존 방법은 32개 기호마다 처음 4비트를 0으로 고정했다. 이 때문에 첫 두 위치는 사용할 수 있는 값이 제한된다. 이번에는 마지막 두 기호에서 얻은 4비트를 처음에도 사용한다. 128개짜리 묶음마다 독립적인 경로가 네 개다. 처음과 끝이 연결되면 경로마다 상태를 따로 저장할 필요가 없다.

[CPTC 3.2절](https://arxiv.org/pdf/2611.22019#page=6)의 순환 경로(tail-biting)와 두 차례의 탐색에서 착안했다. GB10 실험에서는 [기존 트렐리스](trellis-plan.md)의 16개 상태와 합성 정규분포 코드북, 두 기호씩 얻는 표와 채널별 가중치를 유지한다. CPTC의 코드북과 모델 성능 수치를 가져오지 않았다.

1. 모든 시작 상태의 비용을 0으로 놓는다. 기호 16~31과 0~15를 차례로 처리하며 경로를 찾는다. 뒤쪽 16개 기호를 처리한 시점의 상태를 이후 각 생존 경로에 붙여 전달한다.
2. 마지막에 비용이 가장 낮은 경로의 중간 상태를 고른다. 원래 순서로 다시 탐색하되 시작과 끝을 모두 그 상태로 고정한다. 이 방법이 16개 초기 상태를 모두 시도한 최적해를 보장하지는 않는다. [NumPy 구현](../../kernels/gb10-qwen4-lowbit/tests/test_cyclic.py)은 경로를 역추적해 이 중간 상태와 기호를 독립적으로 구한다.
3. 양·음 스케일 후보와 보정을 같은 방법으로 비교한다. 열별 크기, FP16 스케일, 코드북, 묶음 크기와 저장할 기호 수가 그대로다. 일반 배치에서는 첫 기호를 복원할 때 같은 묶음의 마지막 기호 쌍을 읽는다. 워프에 맞춘 배치에서는 레지스터에 읽은 마지막 쌍을 사용한다.
4. 이전 캐시와 해석 규칙이 달라서 [파일 형식](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/cache.py)을 구분한다. 128개 기호가 한 경로인 PLE는 그대로 둔다. 경로가 달라지는 것은 2·3비트 전문가뿐이다. 원본 모델의 무손실 추론 설정은 이 실험의 영향을 받지 않는다.

## 측정 전에 정한 비교

- **가중치 표본**에서는 Qwen4-35B-A3B 40개 층에서 층 번호 `i`를 0부터 세고 `(73 * i + 19) % 256`번 전문가를 택한다. 이들은 모두 서로 다른 번호다. 각 전문가의 게이트·상향 투영과 하향 투영 전부를 2비트와 3비트로 각각 변환한다. 그룹 크기는 128이다. [표본 검사](../../kernels/gb10-qwen4-lowbit/cyclic_weights.py)에서 125,829,120개 원본 가중치와 비교한다. 일반 및 워프 배치, 두 경로의 복원 결과를 각각의 독립 복원값과 비트로 비교한다.
- **오차**는 각 투영·비트 폭에서 원본 대비 제곱 오차의 합을 원본 제곱합으로 나눈 값이다. 주 지표에서는 양쪽에 학습된 가중치로부터 구한 [채널 중요도](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/moments.py)를 곱한다. 표본에서는 가중치를 곱하지 않은 값도 표시한다. 입력 문장이나 활성값으로 조정하지 않는다. 설계 과정에서 네 층의 일부 가중치로 상태 탐색 방법을 비교했다.
- **전체 모델**에서는 부호를 탐색하는 `signed-fit3`과 `cyclic-fit3`을 비교한다. [검사 코드](../../kernels/gb10-qwen4-lowbit/signed_weights.py)는 두 캐시에서 전문가 32,212,254,720개 원소를 복원해 각 묶음의 오차를 구한다. 오차가 커진 묶음도 센다. 전문가 코드와 스케일을 뺀 나머지 텐서는 바이트를 대조한다.
- **답변 평가**는 WikiText-2의 예측 297,047개와 앞 32개 블록을 제외한 231,543개, 한국어 객관식 250문항과 JSON 32문항을 사용한다. 모델별로 같은 저비트 가중치를 BF16으로 복원한 기준과 압축 경로의 비트 일치를 검사한다. 손실 양자화 모델과 원본 BF16의 출력 차이는 따로 본다. 오차만으로 품질이나 속도를 추정하지 않는다.

## 재현

[공통 셋업](../../kernels/gb10-qwen4-lowbit/README.md)과 `signed-fit3` 측정이 끝난 상태에서 진행한다. `RUN`은 새 결과 폴더이며 `PRIVATE`에는 원본에서 변환한 두 비공개 캐시를 둔다.

```bash
cd kernels/gb10-qwen4-lowbit
python cyclic_weights.py "$CKPT" "$RUN" --records "$RECORDS"
python -BES cyclic_check.py "$RUN" --records "$RECORDS" --git --write
python study.py "$CKPT" cyclic-fit3 "$RECORDS" "$PRIVATE" --cache --repeats 3
python open_answers.py "$CKPT" cyclic-fit3 "$RECORDS" "$PRIVATE"
python signed_weights.py "$CKPT" cyclic-fit3 "$PRIVATE" "$RUN" --records "$RECORDS"
python -BES signed_weights_check.py cyclic-fit3 --folder "$RUN" --records "$RECORDS" --private "$PRIVATE" --git --write
python -BES quant_compare.py --records "$RECORDS" --output "$RUN/quantization.json" --git --write
```
