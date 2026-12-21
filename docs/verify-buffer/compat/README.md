# 검증할 출력은 언제 확정되는가

**오답을 덮어쓰는 검증 오류는 재현된다. 처음 만든 [복사 패치](../../benchmark-snapshot.diff)를 그대로 적용하면 정상적인 공개 벤치마크 4종도 실패한다.** [Hugging Face Kernels #1124](https://github.com/huggingface/kernels/issues/1124)에 이 두 조건을 함께 보고했다. 다음 단계는 `verify_*` 안에서 실제 출력을 조립하는 기존 예제의 동작을 보존하면서, 원래 출력이 기준값으로 덮인 경우를 구분하는 것이다.

[최소 재현](../README.md) · [영문 이슈 사본](../../hf-benchmark-issue.md) · [60건의 비교](controls.json) · [CPU 기록](../cost/cpu.json) · [GB10 기록](../cost/cuda.json)

## 공개 코드와 대조

[실행기](https://github.com/huggingface/kernels/blob/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b/kernels/src/kernels/_internals/cli/benchmark.py#L512-L520)는 `benchmark_*`를 호출한 뒤 `verify_*`를 실행한다. 그 뒤에야 `self.out`과 반환값을 읽어 비교한다. 이 사이에 실제 결과가 지워질 수도 있지만 여러 텐서에서 결과가 새로 만들어질 수도 있다.

[공개 벤치마크](https://github.com/huggingface/kernels-community/tree/0d37d3404139f08337764dd6a77ee28be0775de9)에서 실제 클래스와 메서드를 가져와 표의 작업 하나씩을 실행했다. [실험 코드](compat.py)는 내려받은 파일의 Git 객체 ID를 확인한다. CPU용 PyTorch 2.14.1로 장치 연산만 대체하고 올바른 출력과 한 원소에 10을 더한 출력을 각각 넣었다. 장치 커널 자체의 정확도나 속도를 조사한 실험은 아니다.

| 벤치마크 | 실행한 작업 | 검증 직전 `out` | 원본에서 정상 입력 | 무조건 복사할 때 정상 입력 |
|---|---|---|---|---|
| [rotary](https://github.com/huggingface/kernels-community/blob/0d37d3404139f08337764dd6a77ee28be0775de9/rotary/benchmarks/benchmark.py#L58-L72) | base | `None` | 통과 | `detach` 호출 시 예외 |
| [aiter-rope](https://github.com/huggingface/kernels-community/blob/0d37d3404139f08337764dd6a77ee28be0775de9/aiter-rope/benchmarks/benchmark.py#L16-L25) | base | 출력 조립 전 빈 텐서 | 통과 | 오답으로 거부 |
| [triton-kernels](https://github.com/huggingface/kernels-community/blob/0d37d3404139f08337764dd6a77ee28be0775de9/triton-kernels/benchmarks/benchmark.py#L10-L49) | routing_base | 출력 조립 전 빈 텐서 | 통과 | 오답으로 거부 |
| [gpt-oss-triton-kernels](https://github.com/huggingface/kernels-community/blob/0d37d3404139f08337764dd6a77ee28be0775de9/gpt-oss-triton-kernels/benchmarks/benchmark.py#L10-L49) | routing_base | 출력 조립 전 빈 텐서 | 통과 | 오답으로 거부 |

원본은 네 오답도 모두 거부했다. 무조건 복사할 때 `rotary`는 두 입력 모두 같은 예외로 중단된다. 다른 세 예제는 정상 입력과 오답 모두 거부한다. 빈 텐서를 일정하게 채우도록 `torch.use_deterministic_algorithms(True)`를 켰다. 이 설정이 없다면 아직 쓰지 않은 값은 실행마다 달라질 수 있다.

[두 후속 구현의 대조 실험](../choices/README.md)에서는 메모리 범위로 판정하는 경우와 출력 조립 단계를 분리한 경우를 비교했다.

## 같은 저장공간을 쓰는 경우

별도로, 두 원소짜리 정답 `[1, 1]`과 오답 `[1, 2]`를 합성했다. 표는 **오답을 넣었을 때**의 판정이다. 정답은 세 방식 모두 여섯 경우를 통과했다.

| 기준 함수가 하는 일 | 원본 | 무조건 복사 | 진단용 조건부 비교 |
|---|---|---|---|
| 독립 텐서 반환 | 거부 | 거부 | 거부 |
| 원래 출력에 덮어쓰고 반환 | 통과 | 거부 | 거부 |
| 두 번째 원소가 겹치는 뷰에 덮어쓰기 | 통과 | 거부 | 거부 |
| `self.out`을 기준값으로 바꾸고 반환 | 통과 | 거부 | 거부 |
| 기준값으로 바꾼 뒤 그 뷰를 반환 | 통과 | 거부 | 거부 |
| 원래 출력을 덮어쓴 뷰로 바꾸고 별도 기준값 반환 | 통과 | 거부 | 거부 |

세 번째 방식인 `guard`는 **이 실험에 한정한 진단 코드**다. 검증 전 텐서가 있으면 복사한다. 검증 후 출력이 원래 객체이거나 원래 출력 또는 기준값과 저장공간을 공유하면 복사본을 비교한다. 그 밖에는 검증 후 출력을 쓴다. 이 방식은 공개 예제 네 건의 정답과 오답도 구분했다. 기록의 `same`과 `independent`는 Python 객체가 같은지만 표시한다. 서로 다른 뷰도 `independent`일 수 있다.

다만 서로 다른 텐서가 같은 메모리 일부를 별도로 감쌀 수 있다. 또 기준 함수가 기준값을 한 번 더 복사해 새 출력으로 삼으면 주소만으로는 올바른 조립과 구분할 수 없다. 검증 전 출력이 없을 때에도 이 문제가 남는다. 진단 코드가 `self.out`을 교체하므로 시간 측정용 구현으로 쓸 수 없다. **출력 조립 단계를 명시할지, 기존 동작을 어디까지 유지할지는 이슈에서 협의할 사항**이다.

## 최초안의 시간과 메모리

[측정 코드](../cost/measure.py)는 원본과 최초안의 동작을 CPU 12건, GB10 18건에서 추적했다. 검증을 생략하면 복사는 0회, 최초안으로 검증하면 1회였다. 거부한 작업은 측정으로 넘어가지 않았다. 통과한 작업에서는 그래프 캡처와 호스트·장치 시간 측정에 들어갈 때 약한 참조로 복사본이 사라졌는지 확인했다. GB10은 일반 실행과 CUDA 그래프를 모두 검사했다.

아래는 별도 실험에서 `detach().clone()`과 **추가 동기화 한 번**에 걸린 호스트 시간이다. 각 조건에서 5회 예열한 뒤 21회를 쟀다. P95는 오름차순 20번째다. 대기 중인 앞선 연산은 측정 시작 전에 동기화했다. CPU는 스레드 하나, GB10은 CUDA 13.0이다. 같은 조건에서 원본을 변경해 복사본의 독립성도 검사했다.

| 출력 모양 | 복사한 바이트 | CPU 중앙값 / P95 μs | GB10 중앙값 / P95 μs | CUDA 할당 증가 바이트 |
|---|---:|---:|---:|---:|
| FP32 1×2 | 8 | 2.576 / 7.344 | 8.064 / 8.528 | 512 |
| BF16 1×2,048 | 4,096 | 2.560 / 5.520 | 7.920 / 8.560 | 4,096 |
| FP32 1×248,320 | 993,280 | 29.552 / 39.856 | 9.104 / 9.424 | 993,280 |
| BF16 1,024×1,024, 열 간격 2 | 2,097,152 | 480.612 / 491.076 | 11.984 / 13.856 | 2,097,152 |
| BF16 4,096×1,024 | 8,388,608 | 214.193 / 228.882 | 30.305 / 36.000 | 8,388,608 |
| FP32 128×248,320 | 127,139,840 | 5,033.942 / 5,233.928 | 1,164.648 / 1,230.984 | 127,926,272 |

마지막 열은 복사 직전과 직후의 `torch.cuda.memory_allocated()` 차이다. 해제 뒤에는 여섯 조건 모두 증가량이 0으로 돌아왔다. 할당자가 예약한 전체 메모리나 시스템 전체 사용량은 이 값으로 알 수 없다. 이 시간은 검증 시 추가 연산의 비용이다. CLI 전체 시간, `guard`의 비용, Qwen 4 토큰당 지연 시간으로 해석할 수 없다.

## 검산과 재현

저장소 루트에서 아래 명령으로 저장한 결과를 확인한다. 표준 라이브러리만 사용한다.

```bash
python3 -BES docs/verify-buffer/compat/verify.py
python3 -BES docs/verify-buffer/compat/test_verify.py
python3 -BES docs/verify-buffer/cost/audit.py
python3 -BES docs/verify-buffer/cost/test_audit.py
```

같은 실험을 실행하려면 `HF_SRC`와 `COMMUNITY`에 각각 [Kernels](https://github.com/huggingface/kernels/tree/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b)와 [커뮤니티 저장소](https://github.com/huggingface/kernels-community/tree/0d37d3404139f08337764dd6a77ee28be0775de9)의 해당 리비전 경로를 지정한다. `CPU_PY`와 `CUDA_PY`는 각각 PyTorch 2.14.1+cpu, 2.14.1+cu130과 원본 Kernels 개발판을 `benchmark` 의존성까지 설치한 Python 실행 파일이다. 비용 기록은 AArch64 및 GB10을 확인한다. CPU 호환성 검사만 할 때는 마지막 두 명령을 생략한다. 임시 디렉터리에 복사한 파일에만 패치를 적용한다.

```bash
set -eu
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
out=$(mktemp -d)
git -C "$HF_SRC" archive 8d5cd42b5e41fb35607737fe3f4a7df6df57f59b \
  kernels/src/kernels/_internals/cli/benchmark.py \
  kernels/tests/test_cli_benchmark.py docs/source/cli-benchmark.md | tar -x -C "$out"
patch --batch -d "$out" -p1 < docs/benchmark-snapshot.diff
copy="$out/kernels/src/kernels/_internals/cli/benchmark.py"
d=docs/verify-buffer
"$CPU_PY" -B "$d/compat/compat.py" "$COMMUNITY" "$copy" "$out/controls.json"
"$CPU_PY" -B "$d/cost/measure.py" "$copy" cpu "$out/cpu.json"
"$CUDA_PY" -B "$d/cost/measure.py" "$copy" cuda "$out/cuda.json"
```
