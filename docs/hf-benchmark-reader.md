# Hub 형식의 벤치마크 기록을 로컬에서 다시 비교하기

[읽기 수정안과 테스트](benchmark-hub-read.diff) · [원본 파일과 변환본 비교](check_hf_hub_records.py) · [GB10 측정 기록](../reports/qwen4-gb10/gb10-01/hf-hub-format.json) · [비트 단위 결과 검사](hf-benchmark-bits.md)

세 사람이 측정 파일을 주고받기 전에 GB10 한 대에서 [Hub용 벤치마크 저장 기능](https://github.com/huggingface/kernels/pull/1078)의 파일 호환성을 시험했다. [`huggingface/kernels`의 668d09c](https://github.com/huggingface/kernels/tree/668d09cb75f62ddd58ee01199b2d058562ac8bd1)에서 **저장 형태만 바꿔도 같은 실행의 기록을 다시 읽지 못하는 경우**를 재현했다. 이 검사는 로컬 임시 파일을 사용했다. Hub에 데이터셋을 만들거나 기록을 보내지 않았다.

## 어떤 경우에 실패하는가

- [기본 저장](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernels/src/kernels/_internals/cli/benchmark_results.py#L180-L202)에서는 `params`와 `hardware`가 JSON 객체 또는 `null`이다.
- [Hub용 직렬화](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernels/src/kernels/_internals/cli/benchmark_results.py#L242-L250)는 하드웨어별로 서로 다른 필드를 한 데이터셋에 넣기 위해 두 객체를 문자열로 바꾼다. [문서](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/docs/source/cli-benchmark.md#pushing-results-to-the-hub)도 이 형식을 명시한다.
- [비교 명령](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernels/src/kernels/_internals/cli/benchmark_compare.py#L202-L218)이 쓰는 [판독기](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernels/src/kernels/_internals/cli/benchmark_results.py#L259-L274)는 객체만 받는다. 두 필드가 모두 `null`인 행은 이 문제를 일으키지 않는다.

쓰기 형식과 데이터셋 스키마를 유지하고, 입력이 문자열일 때 JSON을 한 번만 푼 뒤 기존 객체 검사를 그대로 적용했다. 패치 적용 전에는 새 테스트의 정상 입력 한 건이 실패했다. 적용 후에는 같은 파일에 두 형식이 섞인 경우, 중첩 객체, 한글, 빈 객체와 누락 필드가 정상적으로 읽혔다. 깨진 문자열, 문자열로 저장된 `null`, 배열, 숫자, 참·거짓 값과 두 번 인코딩한 문자열은 두 필드에서 모두 거부했다. 파일 이름, 줄 번호와 필드가 오류에 남는지도 확인했다.

## GPU 없이 재현하기

기여 대상 리비전의 로컬 가상환경에서 실행한다. 원본 판독기에서는 마지막 줄에서 `expected a dict, got str`이 발생한다. 수정 후에는 두 파일을 읽은 결과가 같다.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from kernels._internals.cli.benchmark_results import (
    SCHEMA_VERSION, read_records, records_to_jsonl, write_records,
)

row = {"schema_version": SCHEMA_VERSION, "params": {"dims": [1, 2048]}}
with TemporaryDirectory() as d:
    local, hub = (Path(d) / f"{s}.jsonl" for s in ("local", "hub"))
    write_records(local, [row])
    hub.write_bytes(records_to_jsonl([row]))
    assert read_records(hub) == read_records(local)
```

`KREW_REPO`는 이 PR의 루트다. 다음 명령은 `huggingface/kernels`의 해당 커밋을 별도 디렉터리에 준비하고 확장을 빌드한 뒤 그 루트에서 실행한다. 테스트만 먼저 적용했을 때 한 건이 실패해야 한다. 전체 행렬을 보려면 `datasets>=5`와 CUDA가 필요하다.

```bash
patch="$KREW_REPO/docs/benchmark-hub-read.diff"
git apply --check "$patch"
git apply --include=kernels/tests/test_cli_benchmark_hub.py "$patch"
(cd kernels && python -m pytest -q tests/test_cli_benchmark_hub.py -k test_read_hub)
git apply --exclude=kernels/tests/test_cli_benchmark_hub.py "$patch"
(cd kernels && python -m pytest -q tests/test_cli_benchmark{,_hub}.py)
```

## Qwen 4의 실제 패키지 네 개로 확인하기

GB10에서 같은 개발판의 기본 CLI와 비트 비교를 추가한 CLI를 각각 실행했다. 패키지마다 5회 예열하고 5회 측정했다. 각 CLI에서 19개 워크로드가 모두 검증을 통과했다. 저장 파일과 표준 출력은 같은 행을 내보냈다. 이번 실행의 `hardware`는 38행 모두 객체였고 `params`는 모두 `null`이었다. `params`가 객체인 경우는 별도 합성 테스트로 검사했다. 원본 판독기는 Hub 형식 파일 8개 중 **8개를 거부**했다. 읽기 수정안을 적용하면 **38/38개 행의 전체 필드**가 일치했다. 각 측정 전후의 비교에서 워크로드, 중앙값, 실행 문맥도 모두 같았다. 로컬 파일과 변환본을 한꺼번에 읽어 `datasets`에서 76행을 확인했다. 76행 중 절반은 같은 기록의 표현만 바꾼 것이다.

추가로 `gb10-qwen4-lowbit` 열 개 워크로드를 담은 CLI 출력과 같은 내용을 Hub 형식으로 바꾼 파일에 `kernels benchmark-compare`를 실행했다. 원본은 첫 행의 `hardware`에서 중단했다. 판독기 수정 후에는 `--fail-on-regression`으로 호출해도 성공했다. 같은 측정을 보관 형태만 바꿔 비교했으므로 빨라진 항목과 느려진 항목은 모두 0개였다.

GB10의 `test_cli_benchmark.py`와 `test_cli_benchmark_hub.py`에서 비트 검사만 적용한 경우 44건, 이 문서의 판독기만 적용한 경우 55건, 두 수정안을 함께 적용한 경우 57건이 통과했다. 외부 서비스 동작은 테스트 대역으로 확인했다. 0ff339e와의 [변경분](https://github.com/huggingface/kernels/compare/0ff339e9ce37e9a02003ae7c2543e74c691fb80e...668d09cb75f62ddd58ee01199b2d058562ac8bd1)에서 바뀌지 않은 Rust 바인딩과 `Cargo.lock`을 대조한 뒤 동일한 빌드의 확장을 재사용했다.

[어텐션 투영을 추가한 기록](../reports/qwen4-gb10/gb10-01/hf-attention-hub.json)으로 한 번 더 확인했다. [303da51](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/303da51c1885a7b925cd4c3b08a75cafd8e96e0a)의 25개 워크로드를 같은 개발판 두 환경에서 실행했다. 원본 판독기가 파일 8개 모두를 거부했고, 수정한 판독기는 **50/50행의 모든 필드**를 보존했다. 두 표현을 합치면 100행이다. 읽기 패치만 적용한 경우와 두 패치를 함께 적용한 경우 모두 통과했다. 25개로 재현하려면 아래에서 빌드 커밋을 바꾸고 `check_hf_hub_records.py`와 `check_hf_benchmark.py` 명령에 `--attention`을 더한다.

[37개로 확장한 패키지](hf-benchmark-bits.md#벡터-읽기와-64개-슬롯의-전문가-배정)도 두 환경에서 재실행했다. [74개 행](../reports/qwen4-gb10/gb10-01/hf-vectors-hub.json)을 Hub 형식으로 변환하니 원본 판독기는 8개 파일을 모두 거부했다. 수정안 단독 및 비트 검사와의 조합에서 모두 74개 행이 원래 필드와 같았고, 두 표현을 합친 데이터세트 148개 행을 읽었다. 재현 시 빌드를 [a3f5341](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/a3f534148e7b4a35f3cd734cae123a001da64863/kernels)로 바꾸고 두 검사기에 `--vectors`를 사용한다.

[49개로 늘린 패키지](hf-benchmark-bits.md#넓은-투영과-순환-부호화의-경계)에서 [98행](../reports/qwen4-gb10/gb10-01/hf-panels-hub.json)과 JSON 문자열로 저장된 객체 98개를 대조했다. CLI의 표준 출력과 `--output`의 로컬 기록이 같은지 먼저 확인했다. Hub 형태로 다시 직렬화한 파일은 원본 판독기가 8개 모두 거부했다. 판독기 수정안 단독과 비트 검사 병용 모두 8개를 읽었다. 모든 필드와 측정 중앙값이 유지됐으며 두 표현 합계 196행을 읽었다. 재현 시 빌드에 [42df56a](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/42df56a96c07d2b470c61d124ec16a71e65d8735/kernels)를, 두 검사기에 `--panels`를 사용한다. Hub로 전송하는 과정은 없다.

[비트 검사 실험](hf-benchmark-bits.md#재현)과 같은 네 패키지를 [ce78fa8](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/ce78fa87153ca2577fe4eee8e6b8589afabf6a58)에서 빌드한다. 같은 개발판의 두 사본을 준비해 기본 CLI를 `stock`, [비트 검사 패치](benchmark-bitwise.diff)를 적용한 CLI를 `exact`로 두고 각각의 환경에서 다음을 실행한다. `BUILD_ROOT`는 빌드한 저장소, `RUN`은 두 실행에 공통으로 쓸 새 결과 폴더의 절대 경로다. `CASE`에는 각각 `stock`, `exact`를 넣는다.

```bash
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
for pkg in gb10-rmsnorm-gated gb10-qwen4-attention gb10-binary-draft gb10-qwen4-lowbit
do
    target="$RUN/$CASE/$pkg"
    mkdir -p "$target"
    cp -r "$BUILD_ROOT/kernels/$pkg/build" "$target/package"
    (cd "$target" && kernels benchmark ./package --warmup 5 --iterations 5 \
        --json --output observations.jsonl >timing.json) || exit 1
done
```

새 실행 기록은 외부에 올릴 필요가 없다. `check_hf_hub_records.py`는 원본 CLI 환경에서 `--original`을 주고 한 번, 읽기 수정안을 적용한 환경에서 옵션을 빼고 한 번 실행한다. 두 환경에서 같은 `RUN` 폴더를 사용한다.

```bash
python "$KREW_REPO/docs/check_hf_hub_records.py" "$RUN" --original
# 판독기 수정안을 적용한 환경으로 바꾼 뒤
python "$KREW_REPO/docs/check_hf_hub_records.py" "$RUN"
python -BES "$KREW_REPO/docs/check_hf_benchmark.py" --hub-format --runs "$RUN" \
    --write --output "$RUN/checked.json" --git
```

공개한 기록은 워크로드별 검증 결과, 평균 시간, 버전과 스크립트 해시만 남겼다. 호스트별 전체 메타데이터와 변환본은 포함하지 않았다. 위 변환 검증에는 원본 CLI 출력 파일이 필요하다. 아래 명령으로 공개한 요약의 무결성과 실행 대상은 별도로 확인할 수 있다.

```bash
python3 -BES docs/check_hf_benchmark.py --hub-format --git
python3 -BES docs/check_hf_benchmark.py --hub-format --attention --git
python3 -BES docs/test_hf_benchmark.py
```

## Draft issue for huggingface/kernels

**Should benchmark-compare accept JSONL files in the Hub dataset format?**

On commit `668d09c`, I tried to reuse the same GB10 workload as a baseline after formatting it for the Hub. Local files store `params` and `hardware` as objects. The Hub writer stores them as JSON strings. The reader used by `benchmark-compare` raises `expected a dict, got str` when either value is present. The small example above reproduces this without a GPU, account or network connection.

Would a reader-only change be appropriate? It could parse exactly one level of JSON when a field with schema type `json` is a string, then apply the existing dictionary check. This keeps both output formats unchanged.

Codex assisted with reproduction, tests and a local prototype. A focused reproduction prompt is “Round-trip a benchmark record through the local and Hub writers, read both files with the comparison reader, and preserve validation for malformed or non-object JSON fields.”
