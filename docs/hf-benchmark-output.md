# 기준 함수가 출력을 덮어써도 커널 오류를 검출하기

**[호환성 검증과 복사 비용](verify-buffer/compat/README.md) · [두 수정 후보 비교](verify-buffer/choices/README.md)**

첫 복사 패치를 그대로 쓰면 검증 단계에서 실제 출력을 조립하는 공개 예제 네 건이 실패한다. 아래 결과는 출력이 미리 준비된 조건에서 확인했다.

[기본 수정안](benchmark-snapshot.diff) · [비트 비교를 이미 적용한 경우](benchmark-snapshot-exact.diff) · [인위적 결함을 넣는 실행 코드](check_hf_snapshot_output.py) · [CPU·GB10 기록](../reports/qwen4-gb10/gb10-01/hf-eager-output.json) · [기록 검사](check_hf_output_records.py)

**커널이 1.25를 썼는데 기준 함수가 같은 자리에 1.0을 쓰면 두 값이 같다고 판정된다.** [Hugging Face Kernels 0.19.1](https://github.com/huggingface/kernels/blob/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f/kernels/src/kernels/_internals/cli/benchmark.py)과 [개발판 34d890f](https://github.com/huggingface/kernels/blob/34d890fc3738c1c09389ac7e5efda1028fea4cb8/kernels/src/kernels/_internals/cli/benchmark.py#L512-L520)에서 재현했다. GB10용 Qwen 4 커널은 할당 비용을 줄이기 위해 출력 버퍼를 재사용한다. 이 예제는 그런 커널의 검사 방법을 시험하려고 의도적으로 틀린 값을 넣었다. 아래의 실제 패키지 시험에서는 이 오류가 발견되지 않았다.

## 실제 CLI로 두 값만 검사하기

[예제 폴더](verify-buffer) 하나에 커널과 로컬 메타데이터, 벤치마크를 담았다. `kernels[benchmark]==0.19.1`과 PyTorch를 설치한 뒤 저장소 루트에서 실행한다. 계정, 가중치, GB10이나 빌더가 필요 없다. GPU가 없는 환경에서는 CPU용 PyTorch를 쓴다.

```bash
HF_HUB_OFFLINE=1 DEMO_CASE=shared kernels benchmark ./docs/verify-buffer --iterations 2 --warmup 1 --json
```

[두 값만 쓰는 커널](verify-buffer/torch-universal/__init__.py)은 `[1, 2]`를 만든다. [기준 함수](verify-buffer/benchmarks/benchmark.py)는 같은 텐서를 `[1, 1]`로 채운다. 원본 CLI는 종료 코드 0과 `"verified": true`를 반환했다. 위 명령에서 `DEMO_CASE=independent`로 바꾸면 커널이 같은 두 값을 쓰더라도 기준 함수가 새 텐서를 써서 오류를 검출했다. `DEMO_CASE=correct`는 정답을 쓰는 대조군이다.

| 실행 파일 | 틀림 · 같은 버퍼 | 틀림 · 독립 버퍼 | 맞음 · 같은 버퍼 |
| --- | --- | --- | --- |
| 0.19.1과 34d890f 원본 | 통과 ⚠ | 거부 | 통과 |
| 각각에 출력 보존 수정 적용 | 거부 | 거부 | 통과 |

CPU와 GB10에서 각각 12번씩 실제 `kernels` 명령을 호출했다. 두 환경의 PyTorch는 `2.14.1+cpu`와 `2.14.1+cu130`이다. 로더나 백엔드 탐지 함수를 교체하지 않았다. 거부할 때는 종료 코드 1, `Verification failed for rows`, 결과 JSON 없음까지 확인했다. [검사 스크립트](verify-buffer/check.py)는 세 호출을 연달아 실행하고 성공한 출력의 소스 해시도 대조한다. 수정된 CLI가 실행 경로에 있으면 `--fixed`를 붙인다.

```bash
python3 -BES docs/verify-buffer/check.py
```

## 설치된 패키지로 CPU에서 바로 재현하기

`kernels==0.19.1`과 PyTorch, Git이 설치돼 있으면 이 저장소 루트에서 한 줄로 확인할 수 있다. Python 3.12, PyTorch `2.14.1+cu130`에서 CPU로 실행했다. 모델 가중치, GPU, Hugging Face 소스 체크아웃이나 Rust 빌드가 필요 없다.

```bash
python -B docs/reproduce_hf_output.py
```

```text
kernels 0.19.1 torch 2.14.1+cu130 CPU
Rejected 1.25 instead of 1.0
release   1/5   independent
patched   5/5   independent, same, overlap, transpose, rebind
```

[실행기](reproduce_hf_output.py)는 설치본의 버전과 CLI 해시를 확인한 뒤 임시 폴더에 복사한다. 오프라인 상태에서 원래 코드와 `benchmark-snapshot.diff`의 CLI 변경만 적용한 코드에 각각 20건을 실행한다. 첫 열은 검사한 사본, 다음은 차이가 큰 오류 다섯 건 중 거부한 수, 마지막은 거부한 저장 방식이다. 원본과 수정본의 나머지 15개 판정도 대조한다. 두 실행 모두 끝나면 설치된 CLI 파일의 해시를 다시 확인한다. 이 과정에서 설치 경로를 수정하거나 Hub에 접속하지 않는다.

## 원인과 작은 수정안

1. `benchmark_fn()`이 `self.out`을 채운다. 동기화해도 출력의 사본은 생기지 않는다.
2. `verify_fn()`이 기준값을 만들면서 같은 저장소의 일부를 쓰거나 `self.out`을 다른 객체로 바꿀 수 있다. 0.19.1에서는 기준 함수의 워밍업도 이 시점에 한다.
3. 기존 비교는 기준 함수를 실행한 뒤 `instance.out`을 읽는다. 이미 정답이 쓰였으면 [비트 비교](hf-benchmark-bits.md)를 적용해도 오류를 놓친다.

[수정안](benchmark-snapshot.diff)은 기준 함수가 있을 때만 커널 실행과 동기화 직후 `actual = instance.out.detach().clone()`을 한 번 수행한다. 복사도 동기화한 뒤 기준 함수를 실행하고, `actual`과 반환값을 대조한다. 출력 크기만큼의 임시 저장소와 추가 동기화 한 번이 필요하다. 비교 직후 사본을 해제한다. 복사와 동기화는 측정 구간 밖에 있고 기준값을 구하는 횟수도 그대로다. 새 설정이나 모델 추론 중의 검증 호출이 필요 없다.

한계도 있다. 입력이 훼손됐거나 기준 함수가 커널의 오답을 그대로 반환하면 독립적인 정답을 얻을 수 없다. 반복 호출의 중간 결과와 [CUDA 그래프 재생 뒤의 값](hf-benchmark-replay.md)도 따로 검사해야 한다. 메모리가 큰 벤치마크에서는 출력 복사만큼 최대 메모리가 늘 수 있다.

## 수정 전후에 어떤 결함이 잡히나

동일한 BF16 2×2 문제에 다섯 가지 저장 방식을 적용했다. ① 서로 다른 버퍼 ② 같은 텐서 ③ 네 원소 중 마지막 두 개가 겹치는 뷰 ④ 같은 저장소를 전치한 뷰 ⑤ 기준 함수 안에서 `self.out`을 기준 텐서로 교체. 커널이 쓴 두 번째 행의 실제 비트를 기준 함수 실행 전에 확인한다. 입력은 정답, 1 → 1.25, 1 → 1.0078125, +0 → −0의 네 가지다.

| 비교 방식 | 사본 | 1 → 1.25 검출 | BF16 한 단계 검출 | 0 부호 검출 | 정상 통과 |
| --- | --- | ---: | ---: | ---: | ---: |
| 기본 허용오차 | 없음 | 1/5 | 0/5 | 0/5 | 5/5 |
| 기본 허용오차 | 있음 | **5/5** | 0/5 | 0/5 | 5/5 |
| 비트 비교 | 없음 | 1/5 | 1/5 | 1/5 | 5/5 |
| 비트 비교 | 있음 | **5/5** | **5/5** | **5/5** | 5/5 |

사본이 없을 때 검출에 성공한 것은 버퍼를 분리한 경우다. 기본 허용오차에서 BF16 한 단계와 0의 부호 차이는 허용된다. 표의 각 행은 CPU와 NVIDIA GB10에서 각각 동일하게 재현됐다. 0.19.1에서는 기본 및 비트 비교, 개발판에서는 두 방식 각각에 [재생 검사 패치](benchmark-replay.diff)의 유무도 조합했다. 장치 두 종류 × (2 + 4)개 설정 × 사본 유무 × 5개 저장 방식 × 4개 값으로 총 **480회**다. 전부 일반 호출에서 비교했다.

실행기는 가상 로컬 모듈을 연결한다. CPU에서는 백엔드를 CPU로 고정한다. 계산과 판정은 PyTorch 2.14.1+cu130과 해당 버전의 `run_benchmark_class`를 쓴다. 개발판에서는 실패 시 타이머로 진입하지 않은 것도 확인했다. 0.19.1은 기준 함수의 시간을 먼저 측정하며 같은 타이머 함수가 없다.

## 실제 패키지가 계속 통과하는가

개발판 34d890f의 네 사본에서 모두 이 수정안을 적용했다. [같은 H16 빌드의 63개 작업](hf-benchmark-replay.md#h16-전문가까지-확장한-63개-작업)을 실행해 네 패키지의 정상 출력을 확인했다. 이 시험은 회귀 검사로 설계했다.

| 기준값과 대조하는 방식 | 일반 측정 | CUDA 그래프 | 검증 성공 |
| --- | ---: | ---: | ---: |
| 기본 허용오차 | 30 | 33 | 63/63 |
| 비트 비교 | 30 | 33 | 63/63 |
| 허용오차와 마지막 재생 확인 | 30 | 33 | 63/63 |
| 비트 비교와 마지막 재생 확인 | 30 | 33 | 63/63 |

[252건의 실행 기록](../reports/qwen4-gb10/gb10-01/hf-h16-snapshot.json)에는 CLI 소스 해시와 각 작업의 검증 결과, 5회 예열 뒤 5회 측정한 시간이 있다. `--snapshot`은 저장된 기록을 검사할 때 패치 적용 여부를 구분하는 **이 저장소 검사기의 옵션**이다. 실제 `kernels benchmark` 명령은 그대로다. [재현 절차](hf-benchmark-replay.md#재현)에서 H16 커밋을 고르고 각 CLI에 이 패치를 추가한다. 기본과 재생 검사 환경에는 `benchmark-snapshot.diff`, 비트 검사를 포함한 두 환경에는 `benchmark-snapshot-exact.diff`를 **마지막 패치로** 적용한다. 기록 검사 명령에 `--h16 --replay --snapshot`을 함께 쓴다.

### H16 부호 표를 포함한 67개 작업

[별도 빌드의 H16Experts](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/04eeb17f4be359c1c4c5772c175f25c0a6132553/kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py#L668)는 같은 합성 W3 코드와 H16 잔차를 사용한다. 1개 또는 8개 위치에서 각각 게이트·업과 다운 투영을 실행한다. Triton, CUDA Rust 직접 계산, 64 KiB 표를 쓰는 CUDA Rust가 모두 원래 저장 순서에서 복원한 BF16 행렬의 곱과 일치해야 한다. [별도 재생 검사](../kernels/gb10-qwen4-lowbit/tests/test_hf_replay.py)는 그래프를 다시 캡처하지 않고 입력 부호를 바꾸고, 전문가 ID를 반복하거나 서로 다르게 지정한다.

[전체 268건](../reports/qwen4-gb10/gb10-01/hf-h16-table.json)이 통과했다. 위 네 가지 CLI 각각에서 일반 30개와 CUDA 그래프 37개다. 표는 비트 비교와 마지막 재생 확인을 모두 켠 한 사본의 평균 시간이다. 각 작업을 다섯 번 예열하고 다섯 번 측정했다. 단위는 µs다.

| 위치 수와 투영 | Triton | Rust 직접 | Rust 표 |
| --- | ---: | ---: | ---: |
| 1 · 게이트·업 | 175.60 | 47.95 | 47.96 |
| 1 · 다운 | 94.64 | 24.84 | 22.93 |
| 8 · 게이트·업 | 990.12 | 377.16 | 364.56 |
| 8 · 다운 | 433.36 | 170.16 | 151.08 |

8개 위치의 다운 투영에서는 표를 쓰면 시간이 11.21% 줄었다. [전체 모델로 순서를 번갈아 실행한 96회](../reports/qwen4-gb10/h16-table.md)에서는 이득이 이어지지 않았다. 합성 입력과 실제 전문가 배정이 다르고, 전체 모델은 표와 다른 가중치도 같은 캐시에서 읽는다. 두 시험만으로 각각의 영향을 분리할 수 없다.

같은 리비전으로 KREW 네 패키지를 오프라인 모드의 로컬 Hub 캐시에서 시험했다. 파일 120개를 검사하고 Qwen 4의 생성 ID 32개와 FP32 로짓 7,946,240개를 비교해 일치를 확인했다. 체크아웃을 바꿔 실행하려면 [오프라인 캐시 검사](hf-snapshot.md)를 참고한다.

```bash
python -BES docs/check_hf_benchmark.py --h16 --table --replay --snapshot --git
```

### 16개 위치의 희소 어텐션을 포함한 79개 작업

[123ac6d의 벤치마크](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/123ac6da56d1150eadf28befe88b7c176f35ee2f/kernels/gb10-qwen4-attention/benchmarks/benchmark.py)는 4개 토큰을 한 그룹으로 묶고 점수가 높은 그룹을 최대 512개 선택한 다음, 마스크를 적용해 연속 16개 위치의 어텐션을 계산한다. 같은 값을 가진 키 그룹과 0인 질의를 섞었다. 선택 오류가 BF16으로 반올림한 결과에서 사라질 수 있어 **그룹 선택과 최종 BF16 출력**을 따로 대조했다.

네 환경에서 각각 일반 호출 30개와 CUDA 그래프 49개가 [전체 316건](../reports/qwen4-gb10/gb10-01/hf-ranked.json)에서 검증을 통과했다. 아래 값은 `both`에서 [검증된 CUDA 그래프를 재생](hf-benchmark-replay.md)한 회당 평균 시간이다. 5회씩 실행했고 단위는 µs다. 8개씩 두 번과 16개 한 번은 같은 분할 내적을 사용한다. 마지막 열만 내적을 [CUDA Rust](../reports/qwen4-gb10/index-order.md#단독-질의의-덧셈-순서를-cuda-rust로-구현하기)로 바꾼다.

| 캐시 용량 | 첫 위치 | 8개씩 두 번 | 16개 한 번 | 16개와 Rust 내적 |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 2,045 | 127.97 | 97.15 | 78.92 |
| 8,192 | 4,093 | 156.96 | 135.29 | 118.79 |
| 16,384 | 8,195 | 347.77 | 312.11 | 255.27 |
| 32,768 | 32,257 | 1185.35 | 1236.45 | 1032.70 |

32K에서 기존 내적으로 합치면 오히려 느려진 측정도 있다. 짧은 CLI 반복으로 전체 모델의 향상을 추정하지 않는다. 같은 커밋에서 KREW 네 패키지 파일 120개를 로컬 캐시로 불러와 생성 ID 32개와 FP32 로짓 7,946,240개의 일치도 확인했다.

```bash
python -BES docs/check_hf_benchmark.py --h16 --table --ranked --replay --snapshot --git
```

## 최소 재현과 회귀 검사

아래 명령은 Torch와 Hugging Face Kernels 및 테스트 의존성이 설치된 환경에서 실행한다. `HF_EXT`는 해당 커밋으로 빌드한 `kernels/_rust.abi3.so`의 절대 경로다. `HF_SRC`는 34d890f의 **수정하지 않은** 소스 체크아웃이고 현재 위치는 이 저장소 루트다. 임시 디렉터리의 사본만 변경한다. 첫 검사의 예상 실패는 세 건이다. 같은 절차를 a7d7093에서도 확인했다.

```bash
P="$PWD/docs"
T=$(mktemp -d)
git -C "$HF_SRC" archive HEAD | tar -x -C "$T"
cp "$HF_EXT" "$T/kernels/src/kernels/"
(
  set -eu
  cd "$T"
  export GIT_CEILING_DIRECTORIES="$(dirname "$PWD")"
  export PYTHONPATH="$T/kernels/src" HF_HUB_OFFLINE=1
  git apply --include='kernels/tests/*' "$P/benchmark-snapshot.diff"
  if python -B -m pytest -q kernels/tests/test_cli_benchmark.py -k reference_cannot_hide > red.log 2>&1
  then exit 1
  fi
  grep "3 failed" red.log
  python -B "$P/check_hf_snapshot_output.py" cpu > "$T/before.json"
  git apply --exclude='kernels/tests/*' "$P/benchmark-snapshot.diff"
  python -B -m pytest -q kernels/tests/test_cli_benchmark.py
  python -B "$P/check_hf_snapshot_output.py" cpu --snapshot > "$T/after.json"
)
```

GB10에서는 `cpu`를 `cuda`로 바꾼다. [비트 비교 수정안](benchmark-bitwise.diff)을 먼저 적용했다면 두 `git apply` 명령에 [결합용 패치](benchmark-snapshot-exact.diff)를 사용한다. 개발판에서 재생 검사까지 넣는 순서는 `bitwise → replay → replay-exact → snapshot-exact`다. 수정 전 두 버전에서 테스트만 추가했을 때 저장소 공유, 일부 중복, 출력 교체가 모두 실패했다. 수정 후 GB10에서 0.19.1의 기본 검사 7건과 비트 비교 9건이 통과했다. 개발판은 기본 39건, 비트 비교 41건, 재생 검사 41건, 두 검사를 조합한 43건이 통과했다. CUDA를 끈 환경에서도 각각 7·9건과 36·38·36·38건을 통과했다. 이때 개발판의 CUDA 전용 검사는 차례로 3·3·5·5건을 건너뛰었다.

공개한 기록은 모델이나 GPU 없이 다음과 같이 검사한다. `--checkout`은 지정한 리비전의 Git 객체를 임시 경로에 풀어 패치 조합별 해시를 확인한다. GPU 실측 기록을 남긴 두 버전 외에 [다른 개발판](https://github.com/huggingface/kernels/tree/668d09cb75f62ddd58ee01199b2d058562ac8bd1)에서도 패치 적용을 검사했다.

```bash
python3 -BES docs/check_hf_output_records.py
python3 -BES docs/test_hf_output_records.py
python3 -BES docs/check_hf_benchmark.py --git --h16 --replay --snapshot
python3 -BES docs/check_hf_output_records.py --checkout "$HF_SRC"
```

### XPU 관련 변경이 추가된 개발판

[9f1bae5](https://github.com/huggingface/kernels/tree/9f1bae569e546733c50e822c883962b1c8e71ba3), [0727dcb](https://github.com/huggingface/kernels/tree/0727dcb904951f6f736bb5aea66dc2dbdd69af29), [4bba8ae](https://github.com/huggingface/kernels/tree/4bba8ae1dcd4aa65b15bd0e154690f50476e1b01), [8d5cd42](https://github.com/huggingface/kernels/tree/8d5cd42b5e41fb35607737fe3f4a7df6df57f59b)의 원본에서 [제출 전의 재현 예제](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/a996b2dbbdb79180fd113c055c74960d0f9c0602/docs/hf-benchmark-issue.md)를 그대로 실행했다. CPU와 GB10에서 모두 출력 버퍼를 공유한 오답이 통과했다. [출력 보존 변경만 적용](benchmark-snapshot.diff)한 사본에서는 두 오답을 검출하고 정답을 통과시켰다. 네 버전에서 각각 그 사본의 CPU 벤치마크 테스트 36개도 통과했다. 여러 변경을 조합한 [별도 빌드](hf-patches.md)와 구별해 검사했다.

## Hugging Face에 보고한 재현 결과

[huggingface/kernels#1124](https://github.com/huggingface/kernels/issues/1124)에 재현 코드를 올렸다. [제출한 영문 본문](hf-benchmark-issue.md)에서 모의 객체의 이름과 반복 변수만 정리한 다음 CPU에서 세 대조군을 다시 실행했다. PyTorch와 `kernels[benchmark]==0.19.1`을 설치한 CPU에서도 해당 Python 코드만 복사해 실행할 수 있다. 모의 객체는 로컬 커널 로더만 대체한다. [위의 CLI 예제](#실제-cli로-두-값만-검사하기)는 실제 로더로 같은 문제를 재현한다.

| CPU에서 사용한 코드 | 같은 버퍼에 쓴 오답 | 독립 버퍼로 비교한 오답 | 같은 버퍼에 쓴 정답 |
| --- | --- | --- | --- |
| 0.19.1 및 34d890f | 통과 | 거부 | 통과 |
| 8d5cd42 | 통과 | 거부 | 통과 |
| 각 버전에 [출력 보존](benchmark-snapshot.diff) 적용 | 거부 | 거부 | 통과 |

[기여 절차](https://github.com/huggingface/kernels/blob/34d890fc3738c1c09389ac7e5efda1028fea4cb8/CONTRIBUTING.md#open-an-issue-first)에 따라 먼저 논의할 변경은 기본 검증에서 출력을 복사하는 시점 하나다. 별도 비트 비교와 그래프 재생 정책은 이 제안에서 제외했다. 프롬프트와 비용도 이슈에 남겼으며 코드 PR은 메인테이너의 방향 합의와 추천을 기다린다.
