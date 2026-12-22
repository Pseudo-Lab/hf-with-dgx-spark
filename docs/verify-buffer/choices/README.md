# 기준 함수가 실행되기 전에 출력을 확정하는 방법

[Hugging Face Kernels #1124](https://github.com/huggingface/kernels/issues/1124)에서 논의할 두 구현을 같은 입력으로 비교했다. **기준값과 출력의 주소만으로는 둘의 출처를 알 수 없다.** `output_<작업명>()`을 한 번 호출해 실제 결과를 모으는 방식을 제안한다. 기존에 `verify_*` 안에서 실제 출력을 모으던 예제는 그 단계를 옮겨야 한다. 두 파일은 각각 [Kernels 8d5cd42](https://github.com/huggingface/kernels/tree/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b)에 적용한 별도 실험이다. 공식 API나 채택된 수정으로 간주할 수 없다.

[최소 재현](../README.md) · [무조건 복사할 때의 호환성 문제와 비용](../compat/README.md) · [실험 코드](probe.py) · [CPU 원자료](eval-cpu.json) · [GB10 원자료](eval-cuda.json)

## 세 방식이 어떻게 다른가

1. 원본 실행기는 기준 함수를 실행한 뒤 `self.out`과 반환값을 읽는다. 기준 함수가 `self.out`을 덮어쓰면 오답도 맞게 보인다.
2. [메모리 범위를 비교하는 후보](candidate.diff)는 기존 출력을 복사한다. 기준 함수가 새로운 결과를 만들면, 그 결과가 이전 출력과 기준값의 메모리를 모두 피할 때만 받아들인다. 연속 텐서는 실제 바이트 범위를 비교한다. 다른 텐서는 저장 공간 전체를 보수적으로 비교한다.
3. [출력 조립 단계를 분리한 후보](explicit.diff)는 `verify_demo`가 있으면 `benchmark_demo`와 동기화가 끝난 뒤 `output_demo`를 한 번 실행한다. 이 메서드가 없으면 `self.out`을 읽는다. 얻은 텐서를 별도로 복사하고 동기화한 뒤 기준 함수를 실행한다. 비교 허용 오차와 측정 루프는 그대로 둔다. 검증이 없는 작업은 조립이나 복사를 하지 않는다.

예를 들어 출력 두 개를 내는 커널이라면 다음 메서드를 같은 벤치마크 클래스에 추가한다. `verify_demo`는 기준값만 계산하면 된다.

```python
def output_demo(self):
    return torch.cat([self.out1, self.out2], dim=-1)
```

## 오답을 통과시키는 경우와 정답을 거부하는 경우

사전에 결과를 아는 10개 동작에 정상 입력과 잘못된 입력을 하나씩 넣었다. 오답은 `[1, 2]`, 기준은 `[1, 1]`이다. CPU와 GB10에서 각각 아래 결과가 나왔다. 같은 입력을 두 장치에서 반복했으며 모집단에서의 오류율을 추정하지 않는다.

| 검증 방식 | 오답을 통과시킴 / 10 | 정답을 거부함 / 10 | 올바른 판정 / 20 |
|---|---:|---:|---:|
| 원본 | 6 | 0 | 14 |
| 메모리 범위 | 1 | 2 | 17 |
| 조립 단계 분리 | 0 | 0 | 20 |

- `wrap_prior`와 `wrap_ref`에서는 DLPack을 통해 시작 위치가 다른 뷰를 별도 텐서로 감쌌다. 이전 결과나 기준값과 한 원소가 겹쳐도 저장 공간의 시작 주소가 같지 않을 수 있다.
- `interleaved`에서는 한 버퍼의 짝수 위치에 실제 출력을 쓰고 홀수 위치에 기준값을 썼다. 겹치는 원소가 없는데도 메모리 범위로 판단하면 정상 결과를 거부한다.
- `ambiguous`에서는 검증 전에 `self.out`이 비어 있고 기준 함수가 기준값을 그대로 지정한다. 메모리 범위로는 실제 출력이 무엇이었는지 복원할 수 없다. 조립 메서드가 합성 대조군에서 따로 보관한 결과 텐서를 읽도록 했다.
- `copied_ref`에서는 기준값의 복제본을 `self.out`으로 대입한다. 복제본이 다른 주소에 있어도 실제 커널 출력과 무관하다. 메모리 범위 검사에서 이 오답이 통과했다.

나머지 다섯 조건 중 `same_object`와 `strided`는 각각 같은 객체의 저장 공간 교체와 간격이 있는 뷰에 덮어쓰는 경우다. `separate_result`, `no_initial`, `disjoint`는 별도 결과 조립, 최초 출력 없음, 연속된 두 구역 분리다. 조립 단계가 필요한 다섯 조건에만 `output_demo`를 추가했다. 실제 결과를 올바르게 제공한다는 작성자의 책임은 그대로다. 이 검사는 기준값을 조립 함수에서 일부러 반환하거나 커널 자체가 비결정적으로 작동하는 문제까지 판별하지 않는다.

## 기존 스크립트와 시간 측정

[기존 실험](../compat/README.md)의 공개 클래스 4개에서 작업 하나씩, 합성 대조군 6개에 정상·오류 입력을 각각 넣었다. 공개 클래스에는 CPU PyTorch 대체 연산을 썼다. 메모리 범위 후보는 기존 스크립트로 20/20, 조립 단계 후보는 공개 클래스 네 개에만 조립 함수를 덧붙인 뒤 20/20을 올바르게 판정했다. 기존 기준 함수도 그대로 실행하므로 이 비교에서 실제로 걸린 시간은 성능 근거로 쓰지 않는다. 조립 단계를 추가하지 않은 기존 코드에 무조건 복사를 적용하면 발생하는 회귀는 [앞선 표](../compat/README.md#공개-코드와-대조)에서 확인할 수 있다.

- 후보별로 CPU 6건과 GB10 9건에서 복사, 동기화, 비교, 그래프 캡처와 측정 순서를 추적했다. 검증이 실패하면 시간 측정에 진입하지 않았고, 성공하면 측정 전에 복사본의 약한 참조가 사라졌다. 조립 호출 횟수는 별도의 분할 출력 예제로 확인했다. 검증 시 한 번, 생략 시 0회였다. GB10에서는 일반 실행과 CUDA 그래프를 모두 확인했다.
- 업스트림의 `test_cli_benchmark.py`, `test_cli_benchmark_hub.py`, `test_cli_benchmark_jobs.py`에서 후보별로 CPU 57개를 통과했다. CPU에서 제외한 CUDA 전용 3개도 두 후보 모두 GB10에서 통과했다.
- 복사 비용은 기존 [크기별 비용 실험](../compat/README.md#최초안의-시간과-메모리)을 참고한다. 새 후보 전체의 처리량은 측정하지 않았다. 이 실험은 Qwen 4의 추론 속도나 모델 정확도와 별개다.

## 예제를 먼저 바꿔도 될까

공개 클래스 네 개에서 출력 조립이 필요한 작업을 각각 `base`와 `large`로 실행했다. 라우팅은 `routing_base`와 `routing_large`를 사용했다. [전환 순서 실험](rollout.py)은 각 클래스에 대응하는 `output_*` 메서드를 추가한 파생 클래스와 원래 클래스를 번갈아 실행한다. 기존 `verify_*`는 양쪽에서 그대로 유지했다. 각 작업에 올바른 출력 한 건과 첫 값을 바꾼 오답 한 건을 넣었다. 실제 클래스의 준비, 검증, 조립 함수는 CPU에서 돌렸고 장치 연산은 [PyTorch 대체 함수](../compat/compat.py)를 썼다.

| 실행기 | 원래 예제에서 올바른 판정 / 16 | 조립 메서드를 더한 뒤 / 16 | 추가한 조립 메서드의 총 호출 수 |
|---|---:|---:|---:|
| [Kernels 0.19.1](release.json) | 16 | 16 | 0 |
| [개발판 8d5cd42](main.json) | 16 | 16 | 0 |
| [출력 조립을 분리한 후보](main.json) | 6 | 16 | 16 |

수정한 실행기만 먼저 배포하면 원래 예제의 정상 입력 8건이 전부 실패한다. `rotary`의 두 작업에서는 정상과 오류 입력 총 4건이 출력 누락으로 중단된다. 이를 오답 거부 성공으로 세지 않았다. 나머지 세 예제는 정상과 오류를 모두 거부해 오답을 넣은 6건만 올바르게 판정했다.

기존 실행기는 조립 메서드를 호출하지 않았다. 따라서 이 네 예제에서는 **조립 메서드를 먼저 추가하고 기존 기준 함수는 남겨 놓는 순서**가 가능하다. 이후에 실행기를 변경하고, 지원할 최소 버전을 올릴 때 기준 함수 안의 중복 조립을 제거할 수 있다. 예전 Hub 리비전을 고정한 사용자는 여전히 원래 코드로 실행하므로 호환 버전을 명시해야 한다. 다른 예제 전체, 실제 장치 커널의 수치나 속도까지 검증한 결과는 아니다.

## 재현

저장소에서 저장된 자료를 내려받았다면 다음 두 명령은 Python 표준 라이브러리로 실행된다.

```bash
python3 -BES docs/verify-buffer/choices/decisions.py
python3 -BES docs/verify-buffer/choices/test_decisions.py
```

직접 실행할 때는 [환경과 체크아웃 준비](../compat/README.md#검산과-재현)와 같은 `HF_SRC`, `COMMUNITY`, `CPU_PY`, `CUDA_PY`를 사용한다. 두 수정 파일을 각각 원본에 적용한다. CPU 실험만 실행하려면 마지막 명령을 생략한다.

```bash
set -eu
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
d=docs/verify-buffer/choices
out=$(mktemp -d)
rel=kernels/src/kernels/_internals/cli/benchmark.py
for name in candidate explicit
do
  mkdir -p "$out/$name"
  git -C "$HF_SRC" archive 8d5cd42b5e41fb35607737fe3f4a7df6df57f59b "$rel" \
    | tar -x -C "$out/$name"
  patch --batch -d "$out/$name" -p1 < "$d/$name.diff"
done
"$CPU_PY" -B "$d/probe.py" "$out/candidate/$rel" "$out/explicit/$rel" \
  cpu "$out/cpu.json" --community "$COMMUNITY"
"$CUDA_PY" -B "$d/probe.py" "$out/candidate/$rel" "$out/explicit/$rel" \
  cuda "$out/cuda.json"
```

전환 순서도 다시 시험하려면 `RELEASE_PY`에 `kernels[benchmark]==0.19.1`, CPU PyTorch와 동일한 의존성이 있는 별도 Python 경로를 둔다. 예제는 앞서 고정한 `COMMUNITY`의 파일을 그대로 읽는다. 두 명령 모두 CPU에서 실행하며, 출력은 아직 없는 파일을 지정한다.

```bash
OMP_NUM_THREADS=1 "$RELEASE_PY" -B "$d/rollout.py" "$COMMUNITY" "$out/release.json"
OMP_NUM_THREADS=1 "$CPU_PY" -B "$d/rollout.py" "$COMMUNITY" "$out/main.json" \
  --explicit "$out/explicit/$rel"
```
