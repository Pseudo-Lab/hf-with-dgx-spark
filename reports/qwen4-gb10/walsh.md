# 8개 가중치의 위치마다 부호를 바꾸면

**같은 저장 폭에서 전문가 가중치의 상대 제곱오차가 2.5비트는 3.85%, 3.5비트는 1.56% 줄었다.** Qwen4-35B-A3B의 전문가 투영 80개에서 가중치 6,553,600개를 따로 떼어 확인했다. 보정용 문장과 활성값은 사용하지 않았다. 이 수치는 가중치 복원 오차다. [두 값씩 복원했던 실험](pair-tables.md)에서는 가중치 오차를 더 줄이고도 450문항의 정답 수가 감소했다. 이 지표만으로 답변 품질을 판단할 수 없다.

[표본·학습 이력과 BF16 복원표](gb10-01/walsh-fit/fit.json) · [합계](gb10-01/walsh-fit/summary.json) · [직전 복원표](lane-tables.md) · [독립 검산](../../kernels/gb10-qwen4-lowbit/walsh_fit_check.py) · [CUDA Rust](../../kernels/gb10-qwen4-lowbit/src/lane_words.rs)

| 8개당 데이터 | 위치 무관 | 위치별 부호 | 감소율 | 개선된 행렬 | 선택한 갱신 횟수 |
|---|---:|---:|---:|---:|---:|
| 2비트 기호 × 8 + 4비트 표 번호 | 0.05525742 | 0.05312951 | 3.85% | 80/80 | 1 → 64 |
| 3비트 기호 × 8 + 4비트 표 번호 | 0.01422718 | 0.01400583 | 1.56% | 78/80 | 32 → 32 |

두 비트 폭은 **전문가 코드만** 센 값이다. 한 묶음의 20비트나 28비트를 32비트에 그대로 담는 대조군은 둘 다 가중치당 4비트다. 복원에 쓰는 표는 GPU에서 투영당 256바이트다. 같은 표를 80개 투영에 복제하면 20,480바이트다. 어텐션·공유 전문가·임베딩과 메모리 할당 비용은 별도다.

## 한 태그로 여덟 부호 지정하기

[SHq의 부호 대칭 표](https://arxiv.org/html/2611.02966v1#S2)와 [FASQ의 보정 데이터 없는 부분 벡터 양자화](https://arxiv.org/html/2605.04084v1)를 참고했다. 이 실험은 KREW의 [스레드별 묶음](lane-tables.md#스레드가-읽는-순서로-묶은-이유)을 유지한 채 부호 선택 규칙만 바꾸고 양쪽 복원표를 다시 맞춘다. 두 논문의 원래 수치나 설정을 재현한 실험은 아니다.

1. 4비트 표 번호 `t`와 묶음 안의 위치 `j = 0…7`에 대해 `t XOR (popcount((t >> 1) AND j) mod 2)`번 행을 읽는다. 인접한 짝수·홀수 행은 부호 비트만 다르다. 예를 들어 `t = 2`면 2, 3, 2, 3, 2, 3, 2, 3번 행을 읽는다. Walsh 행의 부호 규칙만 쓰므로 추론 때 행렬 변환은 필요하지 않다.
2. [호스트 코드](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/lane_tables.py)는 반대 부호의 BF16 값이 정확히 대응하는지 검사한다. GPU에는 짝수 행의 값과 두 태그에 쓸 부호 마스크를 저장한다. 복원할 때 각 BF16의 상위 바이트에 마스크를 XOR한다. 이때 +0과 −0도 구별한다.
3. [CPU Rust](../../kernels/gb10-qwen4-lowbit/fit_lanes.rs)에서 기존 표를 공통 초기값으로 썼다. 같은 16개 태그, 같은 기호 수와 갱신 규칙을 양쪽에 적용했다. 태그별로 FP32 오차를 같은 순서로 더하며 동점이면 앞의 번호를 고른다. 측정은 복원한 BF16 값에 대한 제곱오차 합을 원본 제곱합으로 나눈 값이다. 원소별 비율의 평균을 쓰지 않았다.

40개 층별 확장·축소 투영의 기존 네 표본 중 첫째에서 표를 갱신하고 둘째에서 0, 1, 2, 4, 8, 16, 32, 48, 64, 96회 중 오차가 가장 낮은 횟수를 골랐다. 셋째는 사용하지 않았다. 넷째는 이 갱신과 횟수 선택에 쓰지 않았다. [앞선 실험에서도 보고한 같은 표본](lane-tables.md#초기값과-묶음-순서가-미치는-영향)이므로 완전히 새로운 독립 표본으로 해석해서는 안 된다.

## 재현

[표를 만든 소스](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/7c6d69503c623714489e96f234a9a1daa59b7350/kernels/gb10-qwen4-lowbit)에서 `CKPT`를 [고정한 Qwen 4 체크포인트](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)로 지정한다. `NEW`는 새 출력 디렉터리다. CPU 학습은 [기존 실험의 복원표](gb10-01/lane-fit/result.json)를 읽는다. 기록 검산만 할 때는 첫 세 줄로 충분하다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES walsh_fit_check.py --git
python3 -BES test_walsh_fit_check.py
CUDA_VISIBLE_DEVICES="" python3 -B walsh_fit.py --root "$CKPT" --folder "$NEW"
python3 -BES walsh_fit_check.py --folder "$NEW" --git
```

[GPU 시험 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/12c76da963a14910761dd2afdd1412466a97ed02/kernels/gb10-qwen4-lowbit)에서 CLI·스트림 검사 295개와 복원표·중첩 투영 관련 검사 67개가 통과했다. `tests/test_lane_tables.py -k walsh`로 선택한 16개는 Compute Sanitizer의 memcheck, initcheck, synccheck, racecheck에서 장치 오류와 경쟁 경고가 0건이었다. 동기화·경쟁 검사는 `walsh`로 시작하는 커널만 추적했다. CUDA API 진단은 끄고 장치 접근을 검사했다. 이는 [같은 압축 데이터를 복원하는 연산의 비트 검사](../../kernels/gb10-qwen4-lowbit/tests/test_lane_tables.py)로, BF16 원본과 양자화된 모델의 출력이 같다는 뜻은 아니다.
