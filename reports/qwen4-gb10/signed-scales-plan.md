# 같은 저장량에서 스케일의 부호까지 탐색하면

[양자화 계획](trellis-plan.md) · [인코더](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/trellis.py) · [캐시 전수 검사](../../kernels/gb10-qwen4-lowbit/signed_weights.py) · [CPU 기록 검사](../../kernels/gb10-qwen4-lowbit/signed_weights_check.py)

## 목적과 범위

캘리브레이션 문장이나 모델 활성값을 수집하지 않고, 복원된 가중치 오차와 실제 답변 품질을 따로 측정한다. [QTIP](https://arxiv.org/abs/2406.11235)의 트렐리스와 [CurveTQ](https://arxiv.org/abs/2610.09212)의 원래 좌표에서 경로 비용을 다르게 주는 방법을 참고했다. 여기서는 입력 자료로 헤시안을 추정하지 않는다. [학습 가중치로부터 계산한 채널 중요도](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/moments.py)를 기존 변환과 동일하게 사용한다.

경로마다 초기 상태를 추가로 저장하면 복원기와 메타데이터도 달라진다. 이번 비교에서는 초기 상태를 0으로 고정하고 **이미 저장하던 FP16 스케일의 부호**를 활용한다. 합성 정규분포로 만든 유한한 코드북은 부호에 대해 완전히 대칭일 필요가 없다. 같은 비트 수로 다른 경로를 선택할 여지가 있다. 논문의 알고리즘을 그대로 재현한 실험은 아니다.

## 변환 규칙

1. 원래 가중치의 RMS로 시작하는 기존 후보를 먼저 만든다. 2비트와 3비트 전문가에 대해 부호를 뒤집은 후보 하나, 원래 RMS의 1.5배로 시작하는 양·음 후보 둘을 더 만든다. PLE 행에서는 RMS 크기를 유지한 두 부호만 비교한다. 4비트 전문가는 그대로 둔다.
2. 각 후보의 경로 탐색, 스케일 적합과 행별 보정을 기존과 똑같이 진행한다. 음의 후보에서는 입력에 마이너스를 붙여 같은 양수 인코더로 처리한 뒤, 보정이 끝난 스케일의 부호를 바꾼다. 반올림한 스케일로 복원한 BF16 값을 사용한다.
3. 128개가 한 묶음이다. 전문가에서는 각 오차에 채널 중요도를 곱한 다음 제곱합을 구한다. PLE는 균등 가중이다. 64개당 스케일이 하나일 때도 같은 경로에 속한 두 스케일과 기호를 함께 선택한다. 동률에서는 먼저 계산한 후보를 유지한다. 선택 후 재보정하지 않는다.
4. 캐시에서 각 묶음을 독립적으로 다시 풀어 위 목적함수가 커진 묶음을 집계한다. FP32로 계산한 이 지표에서 악화된 묶음이 있으면 통과시키지 않는다. 관련 코드·스케일을 제외한 원본 텐서의 바이트도 대조한다. 같은 정밀도에서 변환 시간이 늘어나는 비용과 추론 시간을 구분한다.

## 먼저 정한 비교

주 비교는 `trellis-fit3`과 `signed-fit3`이다. 둘 다 전문가 40개 층에 2·3비트를 섞고 128개 단위 그룹과 2비트 PLE를 쓴다. 스케일, 코드북, 시각부를 포함한 가중치 20,971,890,528바이트, 파라미터당 약 2.998비트로 고정한다. 전문가와 PLE 총 52,692,713,472개 원소를 비교한다. `signed-small`과 `signed-4`는 각각 `trellis-small`, `trellis-4`에 같은 규칙을 적용하는 보조 설정이다.

- 설계 중 네 층의 일부 전문가 가중치와 PLE 표본에서 시작 상태·부호·초기 크기를 탐색했다. 따라서 가중치 전수 검사는 개발에 사용한 행을 포함한다. 원래 모델의 학습 자료, 평가 정답, 질의 또는 활성값은 변환에 쓰지 않는다.
- 실제 Qwen 4의 텍스트 디코더 40개 층을 실행한다. 각 저비트 모델에서 압축 커널과 독립적으로 전부 BF16으로 복원한 모델의 로짓·생성·캐시 및 평가 결과를 검사한다. 원본 BF16 모델과의 차이는 별도로 집계한다. 손실 양자화 경로가 원본과 같은 비트를 보장하지는 않는다.
- [기존 계획](trellis-plan.md)에 따라 WikiText-2 전체 297,047개 예측과 앞 32개 블록을 뺀 231,543개 예측을 함께 공개한다. 한국어 250문항의 첫 토큰, A~D 선택, 첫 줄 및 JSON 32문항에서 맞고 틀림이 바뀐 수를 기록한다. 가중치 오차가 개선돼도 언어모델의 품질이 나아진다고 가정하지 않는다.

## 재현

[공통 셋업](../../kernels/gb10-qwen4-lowbit/README.md)과 원본 및 `trellis-fit3`의 측정 기록이 필요하다. `PRIVATE`는 변환한 모델과 임시 복원본을 둘 비공개 경로다. 기존 캐시를 덮어쓰지 않는다.

```bash
cd kernels/gb10-qwen4-lowbit
python study.py "$CKPT" signed-fit3 "$RECORDS" "$PRIVATE" --cache --repeats 3
python open_answers.py "$CKPT" signed-fit3 "$RECORDS" "$PRIVATE"
python signed_weights.py "$CKPT" signed-fit3 "$PRIVATE" "$RUN" --records "$RECORDS"
python -BES signed_weights_check.py signed-fit3 --folder "$RUN" --records "$RECORDS" --private "$PRIVATE" --git --write
python -BES quant_compare.py --records "$RECORDS" --output "$RUN/quantization.json" --git --write
```
