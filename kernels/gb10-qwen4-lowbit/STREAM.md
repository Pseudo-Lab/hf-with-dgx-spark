# Qwen 4의 단일 요청 검증과 커널 측정 재현

[기본 설치와 첫 실행](README.md) · [외부 런타임 준비](COMMUNITY.md) · [3·4비트 모델 비교](../../reports/qwen4-gb10/quantization.md) · [측정 프로그램](accelerated.py) · [기록 검사](accelerated_summary.py)

모든 명령은 `kernels/gb10-qwen4-lowbit`에서 실행합니다. 각 기여자는 본인 장비의 `gb10-02` 또는 `gb10-03` 폴더에 새로 측정합니다. 같은 장비의 GPU 작업은 하나씩 실행하세요. `private`에는 변환된 가중치와 문항별 생성 ID, 참조 배열이 남으므로 공유하지 마세요. 배포용 파일은 커널 소스와 검증을 통과한 측정 기록뿐입니다.

## 준비

[전체 실험 재현](README.md#전체-실험-재현)에 따라 `CKPT`, `raw`, `private`, `audit` 변수를 설정하고 원본 기준, `lossless-plus`의 대조 기록과 32토큰 응답, 경계 검사, 전체 어휘 해시를 만듭니다. 가중치만 분석하는 아래 명령은 질문과 활성값에 접근하지 않습니다. `moment-costs.json`은 `channel-*`과 `coupled-*`의 비트 배분에만 필요합니다. `hybrid` 등 기존 방식의 혼합 폭은 `spectra.json`에서 결정합니다.

```bash
set -e
umask 077
export HF_HUB_OFFLINE=1 TORCHINDUCTOR_COMPILE_THREADS=1
audit="$(dirname "$raw")"
mkdir -p "$audit/community" "$audit/accelerated" "$private"
python operators.py "$audit/operators.json"
python operator_summary.py "$audit/operators.json" --records "$raw" --git --write
python moment_costs.py "$CKPT" "$raw/moment-costs.json"
for profile in hybrid channel-4 channel-3 coupled-4
do
  python study.py "$CKPT" "$profile" "$raw" "$private" --repeats 3 --cache
  python open_answers.py "$CKPT" "$profile" "$raw" "$private"
done
python summarize.py "$raw" --write
```

- 각 새 프로필은 원래의 `study.py`에서 캐시를 쓰고 다시 읽은 뒤, 독립적으로 복원한 BF16 가중치의 PyTorch 실행과 대조합니다. `--cache`는 같은 이름의 기존 비공개 파일이 있으면 중단합니다. `open_answers.py`는 해당 프로필을 측정한 빌드에서 실행하세요.
- `compact-fast` 등 기본 가이드에서 캐시를 남기지 않은 프로필은 아래 `accelerated.py`에서도 `--cache`를 생략하면 됩니다. 이때 이전 기록의 변환 설정으로 다시 만듭니다.
- `operators.py`는 모델에서 사용하는 크기의 합성 입력을 사용합니다. 32개 입력을 한 그래프에 넣고 실행 순서를 번갈아 12쌍 측정합니다. 각 GPU 이벤트 구간을 32로 나눈 마이크로초 값이 기록됩니다. 별도 [검사기](operator_summary.py)가 56가지 조건의 누락, 시간 오류, 중앙값 비율과 소스 이력을 확인합니다.

[짝지은 저비트 집계](quant_compare.py)는 `summarize.py`의 검증을 통과한 기록만 받습니다. `python quant_compare.py --records "$raw" --output "$audit/quantization.json" --git --write`로 만들고 `--write`를 제외해 다시 확인합니다. 이번 PR의 기록은 `python quant_compare.py --git`으로 확인할 수 있습니다.

## 같은 질문으로 원본과 목표 모델 실행

공개 스크립트는 지정된 SHA-256을 확인한 뒤 문자열 리터럴만 추출합니다. 코드나 서버를 실행하지 않습니다. `DRAFT`는 [RadixArk 체크포인트](README.md#한-번에-여러-토큰-검증하기) 경로입니다. 기본 및 MTP 실행에는 필요하지 않습니다.

```bash
suite="$private/gpuwerk-bench.txt"
quick="$private/bench_quick.py.txt"
curl -fsSL https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/bench.py.txt -o "$suite"
curl -fsSL https://raw.githubusercontent.com/prestonlogan/Qwen4-35B-Single-DGX-Spark/5509c884b65fa7b12868db143a758c9ba4d4b0eb/bench/bench_quick.py -o "$quick"
python public_original.py "$CKPT" "$raw" "$suite" "$quick" "$audit/public-reference.json"

function measure_gb10_stream() {
  local profile=$1 mode=$2
  shift 2
  python accelerated.py "$CKPT" "$profile" "$mode" "$raw" "$private" \
    "$audit" "$suite" "$audit/accelerated" --quick "$quick" "$@"
}

measure_gb10_stream lossless-plus plain
measure_gb10_stream lossless-plus mtp2
measure_gb10_stream lossless-plus dfauto --dflash-root "$DRAFT"
for profile in compact-fast channel-3 channel-4 coupled-4
do
  measure_gb10_stream "$profile" plain --cache
  measure_gb10_stream "$profile" mtp2 --cache
  measure_gb10_stream "$profile" dfauto --cache --dflash-root "$DRAFT"
done

python accelerated_summary.py "$audit/accelerated" --records "$raw" \
  --audit "$audit" --comparisons "$audit/community" --git --write
```

`plain`은 이 프로필의 단일 토큰 기준을 만들고 가중치 역변환과 전체 문서 로짓을 검사합니다. 마지막 단계 도중 중단되어 `plain.candidate`만 생겼다면 같은 명령에 `--resume`을 붙입니다. 완성된 JSON은 덮어쓰지 않습니다. `mtp1`~`mtp3`, `df1`~`df7` 및 `dfauto`는 같은 프로필의 `plain`과 같은 빌드를 요구합니다. 이들은 단계별 로짓과 캐시, 생성 ID를 확인하고 변경이 없는 가중치·문서 검사의 해시를 참조합니다. 초안별로 문서를 반복 처리한 것으로 세지 않습니다.

## 새 문항 450개에서 답변과 로짓 확인

[평가 계획](../../reports/qwen4-gb10/evaluation-plan.md)과 [별도 평가 문항](README.md#별도-평가-문항)의 규칙으로 채점합니다. 먼저 비교할 프로필과 모드를 결정하세요. 원본을 처음에 한 번 실행해야 합니다. 각 명령의 `--resume`은 열 문항 단위로 저장한 중간 결과와 비공개 생성 ID를 대조합니다.

```bash
HF_HUB_OFFLINE=0 hf download kuotient/gsm8k-ko data/test-00000-of-00001.parquet \
  --repo-type dataset --revision 0b63c02fedcdf506c2f98396659084da83471d1a
HF_HUB_OFFLINE=0 hf download openai/gsm8k main/test-00000-of-00001.parquet \
  --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866
folder="$audit/holdout"
python final_eval.py "$CKPT" reference "$folder" "$raw" "$private" --resume
python final_eval.py "$CKPT" lossless-plus "$folder" "$raw" "$private" --engine mtp2 --resume
for profile in compact-fast channel-3 channel-4 coupled-4
do
  python final_eval.py "$CKPT" "$profile" "$folder" "$raw" "$private" --engine mtp2 --cache --resume
done
python final_summary.py "$folder" --records "$raw" --git --regrade "$CKPT" "$private" --write
```

커밋 전에 `--write` 없이 검사기를 다시 실행하세요. `--git`은 빌드에 표시된 원본 커밋을 조회하므로 전체 이력이 필요합니다. 다른 장비의 빌드에서 재현한 경우 그 장비의 결과를 새 폴더로 남기고, 같은 입력인데도 값이 달라진 첫 단계를 기록하세요.
