# Qwen 4의 압축 크기를 고정하고 순환 경로만 다시 고르면

[CUDA Rust로 경로 탐색](ring-trellis.md) · [순환 방식의 표본](cyclic-trellis.md) · [원래 비트 배분](trellis-plan.md) · [실험 설정](../../kernels/gb10-qwen4-lowbit/plans.py) · [독립 검사](../../kernels/gb10-qwen4-lowbit/signed_weights_check.py)

[두 경로를 함께 계산한 실측](ring-pairs.md#실제-40개-층에서-확인한-속도와-비트-일치)에서 같은 기호와 변환 결과를 확인했다. 이후 전체 변환에서는 이 빠른 탐색으로 `ring-fit3`을 준비한다.

## 먼저 정한 비교

Qwen4-35B-A3B 텍스트 디코더 40개 층에서 `cyclic-fit3`과 `ring-fit3`을 비교한다. 두 모델 모두 2·3비트 전문가와 2비트 PLE 코드를 사용한다. 스케일, 코드북, 나머지 투영과 시각부를 포함한 가중치는 20,971,890,528바이트다. 전체 55,964,637,040개 파라미터당 2.998비트이며 일부 연산에는 더 높은 정밀도가 남는다. 양자화할 때 예시 문장이나 활성값을 수집하지 않는다.

| 통제 대상 | 두 설정의 조건 |
| --- | --- |
| 비트 배분과 복원 | 같은 층별 비트 폭, 128개당 스케일 1개, 같은 순환 코드북과 복원 커널 |
| 바뀔 수 있는 부분 | 전문가 가중치 32,212,254,720개의 기호에 해당하는 10,703,863,808바이트 |
| 고정하는 부분 | 파라미터 외 버퍼 280바이트를 포함해 10,268,027,000바이트를 캐시에서 직접 대조 |
| 바꾸는 방법 | 저장할 스케일에서 시작 상태 16개를 모두 탐색한 뒤 가중 오차가 줄어든 묶음만 선택 |

1. 두 캐시를 각각 만들고 읽는다. 전문가 스케일 251,658,240개는 FP16 비트로 대조해 양의 0과 음의 0도 구별한다. PLE, 열별 보정, 코드북과 나머지 가중치를 포함해 고정 영역이 바뀌면 실패한다. 이전 실험에서 얻은 `cyclic-fit3`의 캐시 SHA-256, 대상별 가중치 수와 에너지, 음의 스케일 수 및 오차도 다시 검사한다.
2. 원본 BF16 전문가와 두 복원본을 스케일 1개당 128개씩 비교한다. 채널 중요도를 곱한 오차의 제곱합이 증가한 묶음이 하나라도 있으면 실패한다. 동률과 개선을 따로 센다. 이 조건은 첫 상태를 0으로 고정한 `signed-fit3`과 비교할 때까지 적용되지 않는다.
3. 두 방법 모두 **각자 변환한 가중치를 별도로 BF16으로 복원한 모델**과 압축 커널의 출력 비트를 대조한다. 원본 BF16에서 저비트로 바뀌면서 생긴 로짓·생성 차이와 구별한다. 무손실 경로의 기본값은 바꾸지 않는다.
4. WikiText-2 전체 297,047개 예측과 초기 탐색에 사용한 앞 32블록을 뺀 231,543개 예측을 각각 비교한다. 한국어 250문항의 첫 토큰, 제한 선택, 자연 생성 첫 줄, JSON 32문항에서 개선과 악화를 짝지어 센다. 같은 질문의 생성 ID 전체가 일치한 수도 기록한다. 가중치 오차만으로 품질 향상을 판단하지 않는다.
5. 변환·저장·다시 읽기를 포함한 준비 시간과 저장된 가중치로 추론하는 시간을 나눈다. 같은 장치에서 같은 커널을 순차 실행하므로 작은 처리량 차이를 새 복원 알고리즘의 효과로 해석하지 않는다.

## 재현

[셋업](../../kernels/gb10-qwen4-lowbit/README.md) 후 `RECORDS`에는 원본부터 `cyclic-fit3`까지의 측정 기록, `RUN`에는 `cyclic-fit3.json` 가중치 비교 기록이 필요하다. `PRIVATE`는 두 캐시를 함께 둘 비공개 경로다.

```bash
cd kernels/gb10-qwen4-lowbit
python -B -m pytest -q tests/test_ring_profile.py
python study.py "$CKPT" ring-fit3 "$RECORDS" "$PRIVATE" --cache --repeats 3
python open_answers.py "$CKPT" ring-fit3 "$RECORDS" "$PRIVATE"
python signed_weights.py "$CKPT" ring-fit3 "$PRIVATE" "$RUN" --records "$RECORDS"
python -BES signed_weights_check.py ring-fit3 --folder "$RUN" --records "$RECORDS" --private "$PRIVATE" --git --write
python -BES quant_compare.py --records "$RECORDS" --output "$RUN/quantization.json" --git --write
```
