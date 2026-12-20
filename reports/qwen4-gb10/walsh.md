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

## 8개 가중치에 표 번호 7비트를 쓸 때

**2.875비트에서 위치별 부호의 효과가 더 컸다.** 표 번호를 7비트까지 늘리고 세 방식 모두 128개 표·같은 비트 수를 썼다. [여섯 번의 학습 기록](gb10-01/sign128-fit/fit.json)에서 두 비트 폭 모두 Walsh의 상대 제곱오차가 가장 작았다. 아래 감소율은 **같은 행 안에서 위치 무관 방식 대비** 계산한 값이다.

| 전문가 코드 | 위치 무관 | 짝수 패리티 | Walsh | 짝수 패리티 감소율 | Walsh 감소율 |
|---|---:|---:|---:|---:|---:|
| 2.875비트 | 0.03650855 | 0.03136613 | 0.03109221 | 14.09% | 14.84% |
| 3.875비트 | 0.00837172 | 0.00801188 | 0.00799716 | 4.30% | 4.47% |

[행렬별 합계를 검산](gb10-01/sign128-fit/summary.json)하면 짝수 패리티는 두 폭에서 모두 80개 행렬 전부 위치 무관 방식보다 오차가 작았다. Walsh와 직접 비교하면 결과가 달라졌다. 짝수 패리티가 Walsh보다 낮았던 행렬은 각각 6개와 32개였다. 오차를 전체 원소 기준으로 합치면 짝수 패리티가 Walsh보다 각각 0.881%, 0.184% 높았다.

**왜 더 많은 부호가 오히려 불리할 수 있나.** 짝수 패리티는 첫 7개 부호를 정하고 마지막으로 부호 반전 횟수를 짝수로 맞춘다. 128개 태그가 서로 다른 128개 부호 조합을 이룬다. Walsh는 `j`가 0~7이라서 태그의 아래 네 비트만 부호를 결정한다. 부호 조합은 16개지만 같은 부호 조합에 서로 다른 크기의 복원표를 8개씩 배정할 수 있다. 두 방식은 부호의 다양성과 크기 선택 폭을 다르게 나눈다. 이 실험만으로 차이의 원인을 확정할 수는 없다.

- [MXCode](https://arxiv.org/abs/2611.00403)의 코드북 저장 비용, [CubicQuant](https://arxiv.org/abs/2608.06763)의 정수 코드와 복원값 구분, [변환과 양자화 형식에 관한 연구](https://arxiv.org/abs/2608.25188)를 검토했다. 여기서는 동일한 정수 코드 배치에서 복원 규칙을 비교했다. MXFP4 코드북이나 3차 곡선을 적용한 결과로 볼 수 없다.
- [표본과 초기화](../../kernels/gb10-qwen4-lowbit/fit_lanes.rs)는 비트 폭별로 같다. 기존 16행 표를 복제해 결정적으로 조금씩 바꾸고 BF16으로 반올림했다. 첫 두 패널만 학습과 갱신 횟수 선택에 쓴다. 여섯 조합 모두 선택 오차가 가장 낮았던 시점이 탐색 상한 96회였다. 수렴을 보장하는 값은 아니다. 위의 16행 시험과는 표 크기·초기화·규제 강도까지 달라졌다.
- [CUDA Rust](../../kernels/gb10-qwen4-lowbit/src/sign_words.rs)에서 기호 8개에 표 번호 7비트를 붙이면 23비트 또는 31비트다. 32개 묶음의 표 번호는 따로 7개의 32비트 단어에 저장한다. 4비트 대조군과 압축 경로가 같은 BF16 피연산자를 생성하는지 대조했다. 복원표는 투영당 2,048바이트, 80개 합계 163,840바이트다. 가중치를 변환할 때만 쓰는 65,536 × 128개의 64비트 조회표 하나는 64MiB다. 이 표를 상주 가중치 크기에 더하지 않았다.

### 처음 두 검사가 실패한 이유

[직접 호출 시험](../../kernels/gb10-qwen4-lowbit/tests/test_lane_tables.py)의 첫 실행에서 두 비트 폭 모두 벡터 경로가 다른 값을 냈다. 실제 모델은 32개 BF16 값을 4 × 4개의 쌍으로 보고 두 축을 맞바꿔 입력한다. 시험은 바꾸지 않은 배열을 벡터 커널에 넘겼다. 입력 재배열을 별도로 계산해 `gather_vectors`와 대조하고, 축소 투영도 같은 규칙으로 검사했다. 기존 바이트 동등 조건과 커널은 그대로다.

[짝수 패리티 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/6747c568e5620183f0654e25e942129055ecf3a2/kernels/gb10-qwen4-lowbit)는 관련 GPU 검사 85개, [Walsh까지 포함한 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/3bf981fa662668e7acd5b0945170402cc561b9a3/kernels/gb10-qwen4-lowbit)는 101개가 통과했다. 각 빌드에서 별도로 CLI·스트림 304개가 통과했다. 경계 입력 두 개씩의 장치 검사에서는 아래와 같이 추적 대상을 바로잡은 후 두 빌드 모두 오류·경쟁 경고 0건이었다.

[측정 커밋](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/c628151e36019212579f183008f2808122a30ae4/kernels/gb10-qwen4-lowbit)의 저비트 패키지 폴더에서 다음을 실행한다. 위의 `NEW`와 다른 빈 폴더를 사용한다.

```bash
python3 -BES walsh_fit_check.py --git --expanded
python3 -BES test_walsh_fit_check.py
CUDA_VISIBLE_DEVICES="" python3 -B walsh_fit.py --expanded --root "$CKPT" --folder "$LARGE"
python3 -BES walsh_fit_check.py --expanded --folder "$LARGE" --git
```

### 초기화 검사에서 쓰기 커널도 추적해야 하는 이유

[Compute Sanitizer의 커널 필터](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#specifying-filters)는 지정한 커널만 추적한다. 처음에는 `initcheck`에 `regex=^sign.*` 필터를 주었다. `sign_dictionary`에서 초기화되지 않은 값을 읽었다는 경고가 나와 해당 실행을 중단했다. 이 필터는 입력을 쓴 PyTorch 커널까지 제외한다. 필터를 제거하고 같은 테스트를 다시 실행하면 경고가 없었다.

[최소 재현](../../docs/verify-init/init.cu)은 GB10의 CUDA 13.0과 Compute Sanitizer 2025.3.1.0에서 먼저 `produce`가 32개 값을 쓰고 `sign_consumer`가 한 번씩 읽어 1을 더한다. 결과 배열은 CPU에서 대조했다. 의도적으로 한 값을 생략한 경우에는 초기화한 31개만 비교했다. [기록](gb10-01/initcheck.json)의 순서는 종료 코드, 일치한 값 수, 전체 오류, 읽기 오류다.

| 쓰기 | 추적 대상 | 일치한 값 | 초기화 경고 |
|---|---|---:|---:|
| 32개 | 필터 없음 | 32 | 0 |
| 32개 | 읽는 커널만 | 32 | 32 |
| 32개 | 두 커널을 모두 지정 | 32 | 0 |
| 31개 | 필터 없음 | 31 | 1 |
| 31개 | 두 커널을 모두 지정 | 31 | 1 |

따라서 실제 투영 검사의 `initcheck`와 `memcheck`에서는 필터를 빼고, `synccheck`와 `racecheck`에서는 대상 CUDA Rust 심볼을 지정했다. 최소 예제와 장치 검사는 `--report-api-errors no`로 API 진단을 제외했다. 정해진 사례와 환경에서 검사한 결과이며 다른 입력에서의 메모리 안전성까지 보증하지 않는다.

저장소 루트에서 [검사기](../../docs/verify-init/check.py)를 실행한다. `--gpu`는 일부러 초기화를 한 번 빠뜨리는 대조 실험까지 포함한다. CUDA 도구 버전에 따라 진단 문구나 집계가 달라질 수 있다.

```bash
python3 -BES docs/verify-init/check.py
python3 -BES docs/verify-init/check.py --gpu
```
