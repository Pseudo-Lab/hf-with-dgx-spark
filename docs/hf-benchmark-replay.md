# Hugging Face에서 CUDA 그래프의 마지막 출력까지 검사하기

[그래프 검증 제안](benchmark-replay.diff) · [선택적 비트 검사](benchmark-bitwise.diff) · [두 변경을 연결하는 한 줄](benchmark-replay-exact.diff) · [재현 코드](check_hf_replay.py) · [GB10 측정값](../reports/qwen4-gb10/gb10-01/hf-replay.json) · [기록 검사](check_hf_graph_records.py)

## 어떤 출력이 검증을 받았나

Hugging Face [개발판 34d890f의 벤치마크 실행부](https://github.com/huggingface/kernels/blob/34d890fc3738c1c09389ac7e5efda1028fea4cb8/kernels/src/kernels/_internals/cli/benchmark.py#L509-L556)는 일반 호출의 출력과 기준값을 허용오차로 비교한다. 이후 그래프 캡처가 성공하면 [호출 10개를 담은 그래프](https://github.com/huggingface/kernels/blob/34d890fc3738c1c09389ac7e5efda1028fea4cb8/kernels/src/kernels/_internals/cli/benchmark.py#L561-L574)의 재생 시간을 잰다. 여기서 `verified=True`는 처음의 일반 호출이 검사를 통과했다는 뜻이다.

Qwen 4 커널도 한 주소에 출력을 다시 쓰는 그래프로 측정한다. 일반 호출에서는 맞고 캡처 때만 연산이 달라지는 경우를 일부러 만들었다. **아래 결함은 검사를 시험하기 위해 주입했다.** Hugging Face나 Qwen 4가 평소에 그 값들을 잘못 계산했다는 관측은 없다.

1. GB10에서 `Benchmark`가 BF16 네 원소를 채운다. 일반 실행에서는 정답을 쓴다. `torch.cuda.is_current_stream_capturing()`이 참일 때만 값을 바꾼 연산을 캡처한다. 기준 함수는 다른 고정 텐서에서 정답을 복사한다. 드라이버와 PyTorch가 실제로 재생한 BF16 비트를 CPU에서 다시 읽는다.
2. 출력과 기준값이 같은 저장소를 쓸 때와 따로 쓸 때를 모두 시험한다. 같은 저장소에서는 잘못 쓴 출력이 원래 기준값까지 덮어쓰므로 기준값 사본이 필요하다.
3. 기준과 같은 값, 1 → 1.25, 1 → 1.0078125, +0 → −0을 사용한다. 그래프를 끈 대조군에서는 1 → 1.25 결함을 설정해도 출력은 1이다. 로컬 패키지 로더만 대체했다. CUDA 그래프, CLI의 검증·시간 측정 및 PyTorch 비교는 실제 경로를 따른다.

## 54번의 실행에서 나온 판정

세 열의 분모 2는 저장소 분리와 공유를 뜻한다. 숫자는 오류를 검출해 실행을 거부한 횟수다. 마지막 열의 분모 3은 정상 그래프 두 번과 일반 호출 한 번이다.

| CLI와 비교 기준 | 1 → 1.25 | BF16 한 단계 | 0의 부호 | 정상 실행 통과 |
| --- | ---: | ---: | ---: | ---: |
| 원래 코드 | 0/2 | 0/2 | 0/2 | 3/3 |
| 비트 검사 패치, 허용오차 | 0/2 | 0/2 | 0/2 | 3/3 |
| 비트 검사 패치, 비트 비교 | 0/2 | 0/2 | 0/2 | 3/3 |
| 재생 검사 추가, 허용오차 | 2/2 | 0/2 | 0/2 | 3/3 |
| 두 변경 결합, 허용오차 | 2/2 | 0/2 | 0/2 | 3/3 |
| 두 변경 결합, 비트 비교 | **2/2** | **2/2** | **2/2** | **3/3** |

BF16에서 `3f80`은 1, `3fa0`은 1.25, `3f81`은 1.0078125다. `0000`과 `8000`은 부호가 다른 0이다. 허용오차로 비교할 때 마지막 두 차이를 허용하는 것은 기존의 의도다. [비트 검사만 추가](hf-benchmark-bits.md)해도 그 검사가 실행되지 않는 구간의 차이는 찾을 수 없다.

## 제안 범위와 비용

- 독립 수정안은 참조 함수가 있고 CUDA 그래프를 요청한 경우에 한해 일반 호출 기준값을 복사한다. 커널 캡처 직후의 출력 텐서를 보관하고 호스트 시간과 장치 이벤트 측정을 마친 뒤 **마지막 재생의 출력**을 비교한다. 추가 그래프 재생이나 기준 함수 재호출은 없다. 기준값 한 벌의 저장 공간과 복사, 마지막 비교와 동기화 비용은 생긴다. 추가 작업은 개별 시간 표본 밖에서 수행한다.
- 정상적인 일반 호출, 참조가 없는 벤치마크, 캡처 실패 후 일반 호출로 전환하는 경우의 판정 규칙은 그대로다. 그래프가 매번 다른 값을 만드는 작업에는 고정 기준과 마지막 출력의 비교가 적합한지 별도로 판단해야 한다. 첫 재생만 틀리고 마지막은 정상인 오류, 중간 단계가 달라도 최종값이 같은 오류까지 잡지는 못한다. ROCm은 시험하지 않았다.
- 이 변경은 CLI 벤치마크용이다. Qwen 4가 토큰을 만들 때마다 PyTorch 정답을 다시 계산하지 않는다. [전체 모델의 로짓과 캐시 비교](../reports/qwen4-gb10/stream.md)는 별도 검증 실행에서 한다.
- [두 개발판](hf-patches.md)의 고정 Git 객체에서 대상 파일을 꺼내 임시 복사본에 직접 적용했다. 668d09c와 34d890f의 해당 파일 및 결과가 동일했다. GB10에서 실행한 판본은 34d890f다. 이 검토안은 앞의 13개 묶음과 분리했다. 외부 저장소에 제출하지 않았다.

## 실제 배포 형식의 네 패키지에서 정상 경로 검사

[측정 소스](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/42df56a96c07d2b470c61d124ec16a71e65d8735/kernels) · [49개 작업의 정의](hf-benchmark-bits.md#넓은-투영과-순환-부호화의-경계) · [검사 기록 196건](../reports/qwen4-gb10/gb10-01/hf-panels-replay.json) · [기록 대조 코드](check_hf_benchmark.py)

[같은 개발판](https://github.com/huggingface/kernels/tree/34d890fc3738c1c09389ac7e5efda1028fea4cb8)에서 패치 구성만 바꿔, GB10 한 대와 동일한 네 패키지로 49개 작업을 각각 한 번씩 호출했다. 각 작업의 워밍업과 시간 측정은 각 5회다. 입력은 합성했다.

| CLI 사본 | 일반 호출 통과 | CUDA 그래프 통과 | 그래프에서 검사한 결과 |
| --- | ---: | ---: | --- |
| stock | 30/30 | 19/19 | 일반 호출 |
| bits | 30/30 | 19/19 | 일반 호출, 비트 비교 |
| guard | 30/30 | 19/19 | 일반 호출과 마지막 재생 |
| both | 30/30 | 19/19 | 일반 호출과 마지막 재생, 비트 비교 |

그래프 작업은 어텐션 투영 16개와 출력층 선택 3개다. `stock`과 `bits`에서도 그래프로 시간을 재지만 마지막 출력은 별도로 대조하지 않는다. 네 경우 모두 정상 입력을 통과해, 오류를 심은 위 시험과 함께 봐야 차이를 확인할 수 있다. 네 CLI 파일의 SHA-256, 패키지 버전과 벤치마크 소스 해시, 실행 방식, 판정 및 반복 수를 확인했다. 로컬 JSONL 파일을 표준 출력과 비교해 필드가 다르거나 같은 키가 중복되면 거부한다. 작업·장치별 변동이 있으므로 이 측정으로 두 패치의 속도 우열을 정하지 않았다.

## 잔차 혼합까지 확장한 55개 작업

[네 패키지의 소스](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/2e3c250fb4680d9233b063bc8e4a6d39db76c6d2/kernels) · [합성 입력과 기준식](../kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py) · [220건의 기록](../reports/qwen4-gb10/gb10-01/hf-mixers-replay.json) · [전체 모델의 잔차 혼합 측정](../reports/qwen4-gb10/residual-mixer.md)

같은 HF 개발판 네 구성으로 앞의 49개 작업에 `ResidualMixer` 6개를 추가해 전부 다시 실행했다. 한 번에 처리하는 행은 17, 32, 33, 64, 65, 128개다. 한 행 차이로 CUDA Rust 커널 선택이 바뀌는 경계와 최댓값을 포함한다. 그래프는 두 번의 투영과 중간 SiLU를 함께 실행한다. 기준 출력은 원본 BF16 가중치와 행별 계산 `linear(silu(linear(x, down) × 0.25), up)`으로 만든다. 일반적인 값과 지수 범위가 큰 값이 한 가중치에 섞이도록 해, 무손실 압축과 원본 비트로 보관한 블록을 모두 읽는다.

| CLI 사본 | 그래프 외 작업 | 기존 그래프 | 잔차 혼합 그래프 | 합계 |
| --- | ---: | ---: | ---: | ---: |
| stock | 30/30 | 19/19 | 6/6 | 55/55 |
| bits | 30/30 | 19/19 | 6/6 | 55/55 |
| guard | 30/30 | 19/19 | 6/6 | 55/55 |
| both | 30/30 | 19/19 | 6/6 | 55/55 |

검사 대상은 위 표와 같다. 마지막 그래프 출력을 기준값과 비트 단위로 대조한 것은 `both`다. 각 CLI에서 워밍업 5회와 측정 5회를 실행했다. 220건은 합성 입력을 쓴 55개 작업과 네 CLI 사본의 조합이다. 전체 모델 처리량은 링크한 별도 시험에서 측정했다.

같은 커밋의 [로컬 스냅샷](hf-snapshot.md) 네 개는 113개 파일을 포함했다. 별도 프로세스에서 네 커널을 불러와 [실제 Qwen 4 예제](../kernels/gb10-qwen4-lowbit/verify_example.py)를 실행하자 생성 ID 32개와 FP32 로짓 7,946,240개의 SHA-256이 고정된 값과 일치했다. 이 검사에는 패키지를 Hub에 게시하거나 사용자 계정에서 토큰을 읽는 단계가 없다.

공개 기록을 검사할 때는 저장소 루트에서 실행한다.

```bash
python3 -BES docs/check_hf_benchmark.py --git --panels --replay
python3 -BES docs/check_hf_benchmark.py --git --mixers --replay
python3 -BES docs/test_hf_benchmark.py
```

## H16 전문가까지 확장한 63개 작업

[H16Experts](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/fa3b52ad71dda05f5f37f76f1b1ae53afa4b96a7/kernels/gb10-qwen4-lowbit/benchmarks/benchmark.py#L668)는 64개 전문가를 담은 합성 W3 H16 가중치로 게이트·업과 다운 투영을 실행한다. 한 위치에 전문가 8개를 골랐다. 8개 위치가 공유하는 경우에 한 전문가는 8번, 두 전문가는 각각 4번, 나머지 48개는 한 번씩 선택한다. 같은 난수 시드 884215로 Triton과 CUDA Rust에 제공할 값을 생성한다. 입력의 반복 순서와 수가 커널에 주는 영향을 함께 본다.

네 CLI 사본에서 그래프 외 작업 30개와 CUDA 그래프 33개가 모두 통과했다. [총 252건의 기록](../reports/qwen4-gb10/gb10-01/hf-h16-replay.json)에서 비트 검사와 마지막 재생 검사를 함께 적용한 `both`의 **호출당 평균 시간(µs)**은 다음과 같다. 배속은 Triton 시간을 Rust 시간으로 나눴다.

| 투영·위치 수 | Triton | CUDA Rust | 배속 |
| --- | ---: | ---: | ---: |
| 게이트·업 1개 | 195.82 | 51.23 | 3.82배 |
| 다운 1개 | 88.86 | 25.08 | 3.54배 |
| 게이트·업 8개 | 936.93 | 373.01 | 2.51배 |
| 다운 8개 | 449.03 | 163.50 | 2.75배 |

[CLI](https://github.com/huggingface/kernels/blob/34d890fc3738c1c09389ac7e5efda1028fea4cb8/kernels/src/kernels/_internals/cli/benchmark.py#L561-L592)는 그래프에 호출 10개를 넣고 5회 예열한 뒤 5회 측정해 호출당 시간으로 환산한다. 위 시간에는 여러 위치의 라우팅 준비가 포함되며, 미리 복원한 BF16 참조 행렬곱은 빠진다. 5회로 장시간의 차이를 추정하기는 어렵다. [같은 H16 파일을 쓴 전체 모델](../reports/qwen4-gb10/h16-mma.md)에서 실제 처리량과 답변을 따로 측정했다.

[회귀 테스트](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/fa3b52ad71dda05f5f37f76f1b1ae53afa4b96a7/kernels/gb10-qwen4-lowbit/tests/test_hf_replay.py)에서는 출력 버퍼를 매번 `0xff`로 채웠다. 입력의 부호를 바꾸고 같은 전문가 8개를 반복하는 경로와 모두 다르게 선택하는 경로를 재생했다. 참조는 처음 복원한 가중치와 매번 바꾼 입력으로 `torch.bmm`을 다시 실행한다. 모든 출력 바이트가 일치했다. 코드 변환과 이 검사는 추론 중 토큰마다 실행하는 작업에 포함되지 않는다.

같은 커밋의 네 패키지를 로컬 Hub 스냅샷 형식으로 다시 읽었다. 파일 117개를 확인한 후 별도 프로세스에서 [실제 모델](../kernels/gb10-qwen4-lowbit/verify_example.py)의 고정 입력에 대해 ID 32개와 FP32 로짓 7,946,240개가 기준 해시와 일치했다. 이 단계는 패키지 호환성 검사다.

```bash
python3 -BES docs/check_hf_benchmark.py --git --h16 --replay
```

## 재현

저장소 루트에서 Python 표준 라이브러리로 기록을 확인한다. `HF_SRC`는 34d890f 또는 668d09c가 HEAD인 로컬 체크아웃이다. `--checkout`을 빼면 외부 소스 없이 실행한다. 기록 파일의 54개 판정을 하나씩 뒤집은 경우 등도 별도로 거부해야 한다.

```bash
python3 -BES docs/check_hf_graph_records.py --checkout "$HF_SRC"
python3 -BES docs/test_hf_graph_records.py
```

장치 실험에는 각 판본에서 빌드한 `kernels` 패키지, PyTorch, CUDA가 필요하다. 소스 루트에 각각 다음 순서로 적용한다. 각 행에서 패키지의 Python 소스가 해당 복사본을 가리키는지 확인한다. `KREW`는 이 저장소 루트다.

| 결과 이름 | 적용할 `docs/*.diff`의 순서 | GB10 재현 명령 |
| --- | --- | --- |
| stock | 없음 | `python "$KREW/docs/check_hf_replay.py"` |
| bits | benchmark-bitwise | `python "$KREW/docs/check_hf_replay.py"` |
| guard | benchmark-replay | `python "$KREW/docs/check_hf_replay.py" --guard` |
| both | benchmark-bitwise → benchmark-replay → benchmark-replay-exact | `python "$KREW/docs/check_hf_replay.py" --guard` |

각 행의 표준 출력을 `$RUN/stock.json` 등으로 보존하고, 각 소스를 `$RUN/stock/kernels/src` 등의 위치에 두면 `python3 -BES docs/check_hf_graph_records.py --collect "$RUN" --record "$RUN/result.json"`으로 실측값과 소스 해시를 수집할 수 있다. 같은 경로에 `check_hf_replay.py`도 복사한다. 기존 결과 파일은 덮어쓰지 않는다.

PyTorch `2.14.1+cu130`과 GB10에서 `kernels/tests/test_cli_benchmark.py`를 실행했다. 재생 검사만 추가하면 **38/38**, 두 변경을 결합하면 **40/40** 통과했다. CUDA를 끈 실행에서는 그래프 전용 5건씩을 제외한 33건, 35건이 통과했다. 이 중 새 두 검사는 실제 GPU에서만 실행한다. 변경한 CLI와 테스트는 상위 프로젝트의 Ruff 0.15.10 설정을 통과했다.

아래는 위 네 환경에서 패키지 정상 경로를 재실행하는 방법이다. `BUILD_ROOT`에는 [42df56a](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/42df56a96c07d2b470c61d124ec16a71e65d8735/kernels)의 네 패키지를 빌드한다. `RUN`과 `BUILD_ROOT`는 절대 경로다. 새 디렉터리에서 실행해야 `--output` 파일에 이전 행이 섞이지 않는다.

```bash
set -eu
rev=42df56a96c07d2b470c61d124ec16a71e65d8735
dir="$RUN/matrix/$rev"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
for variant in stock bits guard both
do
  export PYTHONPATH="$RUN/$variant/kernels/src"
  for name in gb10-rmsnorm-gated gb10-qwen4-attention gb10-binary-draft gb10-qwen4-lowbit
  do
    task="$dir/$variant/$name"
    mkdir -p "$task"
    cp -r "$BUILD_ROOT/kernels/$name/build" "$task/package"
    (cd "$task" && kernels benchmark ./package --iterations 5 --warmup 5 \
        --json --output observations.jsonl > timing.json)
  done
done
python3 -BES docs/check_hf_benchmark.py --git --panels --replay --runs "$dir" \
  --write --output "$RUN/observed.json"
```

새로 측정할 때 걸린 시간은 바뀐다. `--write`로 별도 파일을 만들면 작업 목록, 검증 여부, 환경과 해시를 대조하고 그 실행의 시간을 저장한다.

잔차 혼합을 포함하려면 `BUILD_ROOT`에서 [2e3c250](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/2e3c250fb4680d9233b063bc8e4a6d39db76c6d2/kernels)의 패키지를 빌드하고 `rev=2e3c250fb4680d9233b063bc8e4a6d39db76c6d2`로 바꾼다. 마지막 명령에는 `--panels` 대신 `--mixers`를 주고 새 경로에 결과를 쓴다.

H16 전문가까지 포함하려면 `BUILD_ROOT`에서 [fa3b52a](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/fa3b52ad71dda05f5f37f76f1b1ae53afa4b96a7/kernels)의 패키지를 빌드하고 `rev=fa3b52ad71dda05f5f37f76f1b1ae53afa4b96a7`로 바꾼다. 마지막 명령에 `--h16 --replay`를 쓰고 `--panels`를 뺀다. 결과는 새 경로에 저장한다.
