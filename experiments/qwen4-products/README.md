# Qwen 4로 한국어 제품 세 개 만들기

[실제 결과와 해석](../../reports/qwen4-gb10/products.md) · [기본 계획](plan.md) · [추가 검사](second-pass.md) · [요청별 원자료](../../reports/qwen4-gb10/gb10-01/products/requests.csv)

## 결과 검산

저장소 최상위에서 실행한다. 기본 검사는 표준 라이브러리만 사용하며 모델과 네트워크가 필요 없다. `--git`은 두 실행 버전의 소스 파일도 검산하므로 전체 이력이 필요하다. 얕은 복제에서는 해당 옵션을 생략할 수 있다.

```bash
cd experiments/qwen4-products
python3 -BES test_tasks.py
python3 -BES test_audit.py
python3 -BES audit.py --git
python3 -BES request_times.py
python3 -BES check_local.py
python3 -BES captures.py
python3 -BES measured.py
python3 -BES columns.py
python3 -BES gallery.py
```

모델과 같은 토크나이저가 있으면 `python -B audit.py --tokenizer "$CKPT" --git`으로 각 입력 ID와 출력 텍스트를 다시 만든다. `python3 -BES gallery.py --standalone "$NEW_HTML"`은 기존 파일을 덮어쓰지 않고 PNG를 포함한 비교 화면을 만든다. 화면은 모델 코드를 실행하지 않는다.

[집계기](audit.py)는 각 답변의 원래 바이트, 재구성한 프롬프트, 종료 토큰, 모든 시도의 목록, 테스트 항목, 스크린샷 해시 및 검증 결과를 확인한다. [독립 시간 계산](request_times.py)은 각 `tokens.json`의 `timing.total_ns`와 각 `run.json`의 `test_ns`를 따로 합산하고 CSV 및 요약의 값과 맞춘다. 파일 기록 구간은 생성 직전 디렉터리 생성부터 답변 파일을 기록할 때까지로, 계산 외에도 결과 전달·캐시 확인·디코딩 및 저장을 포함할 수 있다. 별도 시계를 사용해 시간이 비정상적으로 짧게 기록됐는지 확인하는 용도다. 복제한 파일의 시각으로 이 열을 다시 만들지 않는다.

[파일 기록 시각](../../reports/qwen4-gb10/gb10-01/products/timeline.json)은 각 경로의 첫 요청 디렉터리 생성 시각을 0으로 둔다. 매 요청의 시작과 답변 파일 수정 시각, 기본 검사 결과 파일의 수정 시각을 상대 나노초로 기록했다. 마지막 검사 결과가 기록된 다음 프로세스가 끝나기까지의 시간은 포함되지 않는다. 측정 구간을 대조하는 보조 자료로 쓴다. 내부 경로의 첫 토큰 시간도 별도로 표시하며 외부 경로에서 같은 기준을 적용하기 어려우면 비워 둔다.

[캡처 비교](captures.py)의 기본 검사는 원본 PNG의 해시와 크기, 기록한 차이의 범위를 확인한다. 픽셀을 다시 직접 읽으려면 Pillow 13.0.0이 설치된 환경에서 `python -B captures.py --pixels`를 실행한다. 같은 모델 출력도 브라우저가 그리는 픽셀의 일부가 달라질 수 있다.

## 모델 없이 브라우저로 검증하기

리눅스에서 `bubblewrap`, Chrome, 한글 글꼴과 별도 Playwright 파이썬 환경을 사용한다. [격리 실행기](browser.sh)는 네트워크, 사용자 홈과 작업 폴더가 보이지 않는 임시 환경에서 Chrome 자체 샌드박스를 유지한다. 원문은 신뢰할 수 없는 프로그램이다. 웹 서버에 직접 올리거나 기존 로그인 세션에서 실행하지 않는다.

```bash
set -euo pipefail
BROWSER_ENV="$(mktemp -d)"
uv venv --python 3.12 "$BROWSER_ENV/env"
uv pip install --python "$BROWSER_ENV/env/bin/python" playwright==1.66.1
BROWSER_PY="$BROWSER_ENV/env/bin/python"
DATA="$(realpath ../../reports/qwen4-gb10/gb10-01/products)"
env -i HOME=/nonexistent LANG=C.UTF-8 PATH=/usr/bin:/bin \
  "$BROWSER_PY" -Bs acceptance.py bench 2 "$DATA/bf16/bench/r2/response.txt" "$BROWSER_ENV/example"
env -i HOME=/nonexistent LANG=C.UTF-8 PATH=/usr/bin:/bin \
  "$BROWSER_PY" -Bs continuity.py "$DATA" "$BROWSER_ENV/continuity.json"
env -i HOME=/nonexistent LANG=C.UTF-8 PATH=/usr/bin:/bin "$BROWSER_PY" -Bs direct.py "$DATA" "$BROWSER_ENV/direct.json"
```

[로컬 파일 검사](direct.py)는 읽기 전용 사본 하나를 격리 환경에 넣고 실제 파일 주소로 연 뒤 저장, 새 업무, 모바일에서 행 삭제를 확인한다. 이와 별개로 처음 표시된 세 이름이 업데이트 뒤 보이는지 원래의 임시 웹 출처에서 확인한다. 금액과 계산 결과 또는 표 구조가 틀려도 이름은 남아 있을 수 있어 이 검사를 추가했다. 이 보조 검사는 기존 점수에 영향을 주지 않는다.

### 자동 검사가 버튼을 찾지 못한 경우

[버튼 이름으로 재검사](button_check.py)는 추가, 삭제, 삭제 후 복원, 기준 삭제의 네 검사 중 대기 시간이 초과된 문서만 대상으로 한다. 기존 자동화에 필요한 선택자가 없을 때 화면의 ‘추가’나 해당 행의 ‘삭제’를 접근성 이름으로 찾아 누른다. 앱의 소스와 계산 검사는 유지한다. 새 버전의 성공과 실패, 두 화면, 대체 선택자 조회 횟수를 별도 폴더에 쓴다. 원점수와 수정 기회에는 반영하지 않는다.

```bash
env -i HOME=/nonexistent LANG=C.UTF-8 PATH=/usr/bin:/bin "$BROWSER_PY" -Bs button_check.py --run --source "$DATA" --output "$BROWSER_ENV/button-check.json"
python -BES button_check.py
```

### 실제 시간을 앱에서 다시 계산하기

[측정값 입력 검사](measured.py)는 실험 비교 앱의 최종판에 실제 여섯 요청을 입력한다. 원본 BF16과 KREW BF16의 실험 비교 기능 추가·수정 4건, W3 재고 기능 추가·수정 2건이다. 원본 BF16과의 출력 일치 표시를 기준으로 필터를 시험한다. 실행 환경별 처리량을 따로 계산하고 기준 변경과 새로고침 뒤에도 일치하는지 본다. [공개한 화면과 관측값](../../reports/qwen4-gb10/gb10-01/products/measured)은 기본 점수에 합산하지 않는다.

```bash
env -i HOME=/nonexistent LANG=C.UTF-8 PATH=/usr/bin:/bin "$BROWSER_PY" -Bs measured.py --run --source "$DATA" --output "$BROWSER_ENV/measured"
env -i HOME=/nonexistent LANG=C.UTF-8 PATH=/usr/bin:/bin "$BROWSER_PY" -Bs columns.py --run --source "$DATA" --output "$BROWSER_ENV/columns"
```

[열 위치 검사](columns.py)는 같은 여섯 건을 다시 입력하고 기준을 바꾼 직후의 수치를 대조한다. 1,360px와 390px 너비에서 제목 칸의 왼쪽과 오른쪽이 여섯 행 모두와 1 CSS 픽셀 이내로 맞는 열 수를 센다. 모든 행과 가로로 아예 겹치지 않는 제목의 위치도 기록한다. 표 구조가 없으면 계산하지 않는다. 열 경계·내용의 가독성·가로 스크롤은 서로 다른 문제다.

### Channel4 정산 파일의 첫 새로고침

[첫 기록](../../reports/qwen4-gb10/gb10-01/products/local-spot.txt)은 한 브라우저에서 새 컨텍스트 14개를 만들었다. 이어서 [읽기 포함](../../reports/qwen4-gb10/gb10-01/products/local-origin.json)과 [사전 읽기 생략](../../reports/qwen4-gb10/gb10-01/products/local-plain.json)은 시도마다 새 브라우저를 쓴다. 파일로 즉시 새로고침, 임시 웹 주소로 즉시 새로고침, 파일로 1초 있다가 새로고침을 8회씩 순환한다. 화면과 저장된 이름 세 개를 대조한다. 원래의 파일 해시와 일치해야 실행할 수 있다. 재실행 결과가 과거와 같을 필요는 없다. `check_local.py`는 함께 배포한 관측 기록을 검산한다.

```bash
env -i HOME=/nonexistent LANG=C.UTF-8 PATH=/usr/bin:/bin "$BROWSER_PY" -Bs local_spot.py "$DATA"
env -i HOME=/nonexistent LANG=C.UTF-8 PATH=/usr/bin:/bin "$BROWSER_PY" -Bs diagnose_file.py "$DATA" "$BROWSER_ENV/origin.json"
env -i HOME=/nonexistent LANG=C.UTF-8 PATH=/usr/bin:/bin "$BROWSER_PY" -Bs diagnose_file.py "$DATA" "$BROWSER_ENV/plain.json" --skip-before
```

검사 결과를 비교할 때는 `passed`와 `failures`, `browser_issues`부터 본다. 브라우저 버전·글꼴에 따라 캡처와 동작 시간은 달라질 수 있다.

## GB10에서 새 제품 만들기

1. [커널 설치와 모델 준비](../../kernels/gb10-qwen4-lowbit/README.md)에 따라 `CKPT`를 원본 Qwen4-35B-A3B 스냅숏 `c93e56b88723044caa5fb44d752795e41f7a0cc8`으로, `W3`와 `C4`를 각각 ring-mid와 channel4의 사전 변환 파일로 지정한다. `BROWSER_PY`는 위의 독립 실행 환경을 쓴다.
2. 두 실행 버전을 각각 수정 이력 없는 작업 트리에 준비한다. 첫 트리의 커널 네 개를 빌드하고 두 번째 트리는 보조 시험에 쓴다. [외부 엔진 준비](../../kernels/gb10-qwen4-lowbit/COMMUNITY.md)에 있는 Sparkles 소스, CUDA 13.5 경로, H2 파일 폴더와 Hibana 환경을 각각 `SPARKLES_SRC`, `CUDA135`, `H2`, `NV_WORK`에 지정한다. `HF_HOME`은 로컬 스냅숏이 있는 허브 캐시의 상위 폴더다. Sparkles용 초안 `DF`는 `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` 이름을 가진 실제 스냅숏 경로여야 한다.
3. 첫 트리의 `experiments/qwen4-products`에서 시작한다. `EXTRA`는 두 번째 트리의 같은 상대 경로, `CURRENT`는 검산 코드가 있는 현재 트리의 같은 경로다. 모든 경로는 절대 경로다. 결과를 보관할 `WORK`는 저장소 밖의 새 디렉터리로 지정한다. 모든 경로에서 한 GPU를 순차로 사용한다.

```bash
set -euo pipefail
test "$(git rev-parse HEAD)" = 03bda930962613391d65ff32ac9f4dc69599fc38
test "$(git -C "$EXTRA" rev-parse HEAD)" = a8f2459236dedc3c00c51079ea242b6427e3ae98
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.756
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
DATA="$WORK/products"
params=(--folder "$DATA" --root "$CKPT" --browser-python "$BROWSER_PY")
python -BES build_peer.py "$SPARKLES_SRC" "$CUDA135" "$WORK/peer"
python -Bu run.py bf16 "${params[@]}"
python -Bu run.py w3 "${params[@]}" --cached "$W3"
python -Bu run.py channel4 "${params[@]}" --cached "$C4"
python -Bu run.py sparkles "${params[@]}" --peer "$WORK/peer" --draft "$DF" --pack "$H2"
python -Bu run.py native "${params[@]}"
python -Bu run.py w3-scalar "${params[@]}" --cached "$W3"
python -Bu run.py channel4-scalar "${params[@]}" --cached "$C4"
cd "$EXTRA"
unset PYTORCH_ALLOC_CONF
python -Bu extra_peer.py "${params[@]}" --work "$NV_WORK" --hf "$HF_HOME"
env -i HOME=/nonexistent LANG=C.UTF-8 PATH=/usr/bin:/bin \
  "$BROWSER_PY" -Bs continuity.py "$DATA" "$DATA/continuity.json"
cd "$CURRENT"
python -Bu audit.py "$DATA" --write --git --tokenizer "$CKPT"
python -BES request_times.py "$DATA" --capture
env -i HOME=/nonexistent LANG=C.UTF-8 PATH=/usr/bin:/bin "$BROWSER_PY" -Bs direct.py "$DATA" "$DATA/direct.json"
python -BES gallery.py --data "$DATA" --standalone "$WORK/comparison.html"
```

같은 파일로 최초의 대화와 모든 후속 요청을 재구성할 수 있다. 새로 생성한 답변이 달라지면 변경 요청의 입력과 마지막 수정 요청도 달라질 수 있다. `--capture`는 원래 디렉터리 생성 시각을 제공하는 GNU stat과 파일시스템에서 최초 한 번만 쓴다.

## 같은 파일을 맡긴 수정과 역순 재실행

[인수인계 보고서](../../reports/qwen4-gb10/product-updates.md)에서는 세 제품의 원본 파일을 고정했다. [첫 실험](plan.md)의 점수를 수정하지 않는다. [검산기](audit_handoff.py)는 새 결과뿐 아니라 첫 개발의 원본 입력, 출력, 상태 지문과 두 번째 측정도 대조한다.

```bash
python -BES audit_handoff.py --git
python -BES captures.py --handoff
python -BES precision.py
python -BES test_handoff.py
python -BES test_audit_handoff.py
python -BES gallery.py --standalone "$(mktemp -d)/qwen4-maintenance.html"
```

직접 실행하려면 첫 실험과 같은 두 엔진의 체크아웃을 보관하고, [별도 실행기](run_handoff.py)를 커밋 `09e06fba0c9f154cec6176eeabd228334b7ea40f`에서 실행한다. `--original`은 모든 첫 제품과 검증 지문이 있는 디렉터리, `--engine`은 첫 실험에 사용한 변경 없는 엔진 저장소의 최상위 디렉터리다. 아래의 `SOURCE`, `ENGINE`, `BROWSER_PYTHON`, `OUTPUT`, `CKPT`에는 절대 경로를 넣는다. `OUTPUT`은 새 결과용 디렉터리다.

```bash
mkdir -p "$OUTPUT/before"
for c in bench trip stock
do
    env -i HOME=/nonexistent LANG=C.UTF-8 PATH=/usr/bin:/bin \
        "$BROWSER_PYTHON" -Bus accept_handoff.py "$SOURCE" "$c" \
        "$SOURCE/bf16/$c/r3/response.txt" "$OUTPUT/before/$c"
done
python -Bu run_handoff.py bf16 --root "$CKPT" --original "$SOURCE" \
    --engine "$ENGINE" --browser-python "$BROWSER_PYTHON" --folder "$OUTPUT"
```

실행 순서는 `bf16`, `w3`, `channel4`, `sparkles`, `hibana`, `native`, `w3-scalar`, `channel4-scalar`다. 추가 인자는 첫 실험과 같다. `hibana`는 두 번째 엔진을 지정하고 `--work`와 `--hf` 경로를 넘긴다. 단일 토큰 검산은 동일한 저비트 설정의 결과가 기록된 뒤 실행한다. 새 자료를 검산할 때는 최신 검산기에 결과 경로와 `--products "$SOURCE" --write --git --tokenizer "$CKPT"`를 넘긴다. 이후 `captures.py "$OUTPUT" --handoff --write --pixels`를 실행한다. `replays.csv`에서 시간 차이는 역순 재실행에서 처음 시간을 뺀 정수 나노초다.

실제 시간을 다섯 가지 자릿수로 입력한 진단은 [precision.py](precision.py)에서 재현한다. 첫 납품과 수정 결과가 모두 있어야 한다. 격리된 동일 브라우저를 사용한다. 검사용 초는 정수 나노초에서 한 번만 반올림한다. 입력 직후와 새로고침 뒤 두 행의 초와 처리량을 다시 읽는다. 첫 점수에는 반영하지 않는다.

```bash
env -i HOME=/nonexistent LANG=C.UTF-8 PATH=/usr/bin:/bin \
    "$BROWSER_PYTHON" -Bus precision.py --source "$SOURCE" --updates "$OUTPUT" --run
python -BES precision.py --source "$SOURCE" --updates "$OUTPUT"
```

[BF16 12쌍의 대응표](../../reports/qwen4-gb10/gb10-01/product-updates/bf16-pairs.csv)는 처음 개발한 아홉 건과 인수인계 세 건의 초, 나노초, ID·응답·HTML·검산 로짓·상태 지문을 한 줄씩 맞췄다. 인수인계에는 그 단계에서 역순으로 반복한 시간이 없으므로 재측정 열을 비워 두었다.

## 코드 입력 검색과 같은 요청의 재실행

[결과와 한계](../../reports/qwen4-gb10/code-edits.md) · [고정한 요청과 실행 순서](edit-plan.md) · [요청별 시간](../../reports/qwen4-gb10/gb10-01/code-edits/requests.csv) · [108쌍의 원시 시간](../../reports/qwen4-gb10/gb10-01/code-edits/pairs.csv)

```bash
python3 -BES test_audit_edits.py
python3 -BES audit_edits.py --git
python3 -BES test_file_times.py
python3 -BES file_times.py
```

`audit_edits.py`는 원래 출력·전체 어휘 로짓·마지막 캐시와 각 제안의 수락 이력을 검산한다. `file_times.py`는 첫 개발과 인수인계 당시 디스크에 남은 71개 응답 파일의 시각을 저장된 표와 맞춘다. 처음 측정할 때의 파일이 없는 복제 환경에서는 [공개된 시간표](../../reports/qwen4-gb10/gb10-01/product-file-times.csv)와 해시를 확인한다.

## CUDA Rust로 전체 어휘에서 다음 토큰 선택하기

[전체 모델 결과와 한계](../../reports/qwen4-gb10/product-choices.md) · [고정한 실행 순서](pick-plan.md) · [216개 실측 요청](../../reports/qwen4-gb10/gb10-01/product-choices/requests.csv) · [검산 코드](audit_pick.py)

```bash
python3 -BES test_pick.py
python3 -BES test_audit_pick.py
python3 -BES audit_pick.py --git
```

실험은 동일한 12개 앱 수정 의뢰를 세 프로필·세 선택 방식으로 순방향과 역방향에서 생성했다. 시간 측정 216건과 독립 출력·전체 어휘 로짓·캐시 검산 108건을 구분했다. 실행기는 [고정한 전체 모델](run_pick.py)을 불러온다. `--rust-choice`는 사전 등록된 전체 어휘 BF16 검증 버퍼에만 적용되며, 첫 토큰과 등록되지 않은 입력에는 기존 경로를 사용한다. 검산기는 저장된 공개 증거만 읽으며 모델을 다시 실행하지 않는다.

## 남은 두 앱 오류를 전체 파일과 변경분으로 고치기

[24개 제출과 납품 시간](../../reports/qwen4-gb10/product-patches.md) · [고정한 요청·실행 순서](patch-plan.md) · [요청별 원시 시간](../../reports/qwen4-gb10/gb10-01/product-patches/requests.csv) · [재시작 검사](../../reports/qwen4-gb10/gb10-01/product-reopen/patch.json)

```bash
python3 -BES test_patch.py
python3 -BES test_audit_patch.py
python3 -BES audit_patch.py --git
python3 -BES test_reopen.py
python3 -BES reopen_check.py
python3 -BES test_compare_clocks.py
python3 -BES compare_clocks.py
```

앞선 인수인계 뒤 결함이 남은 두 HTML을 고정하고, 여섯 전체 모델 경로에 완성 파일과 줄 단위 변경분을 한 번씩 요청했다. [적용기](patch_plan.py)는 변경 위치가 유일할 때만 원문에 반영한다. 브라우저에서 기존 20개와 새 데스크톱·모바일 시나리오 2개를 검사한다. 측정 뒤 BF16은 원본과, 두 KREW 저비트 경로는 같은 양자화 가중치의 단일 토큰 실행과 전체 로짓·캐시를 다시 대조했다. 공개 검산기는 저장된 증거만 읽는다. [재시작 검사 코드](reopen_chrome.py)는 앞 단계의 합격 파일도 Chrome 종료 후 다시 열어 저장과 삭제를 확인한다.

## 새 프로세스에서 앱 세 요청을 마칠 때

[프로세스 시작부터 마지막 응답까지의 결과](../../reports/qwen4-gb10/product-launch.md) · [실험 계획과 재현 명령](launch-plan.md) · [12개 원시 시계](../../reports/qwen4-gb10/gb10-01/product-launch/launches.csv) · [폭별 합계와 제안 이력](../../reports/qwen4-gb10/gb10-01/product-launch/summary.json)

```bash
python3 -BES test_launch.py
python3 -BES test_audit_launch.py
python3 -BES audit_launch.py --git
```

같은 실험 비교 앱에서 BF16과 W3가 각각 이전 개발에 사용한 첫 작성·기능 추가·오류 수정 입력 ID를 고정했다. 각 가중치에서 1,024·512·128·128·512·1,024행 순서로 새 CLI 프로세스를 실행했다. [실행기](run_launch.py)는 첫 파일, 세 번째 JSONL 응답과 종료 시점을 다른 시계로 남긴다. 뒤의 여섯 프로세스는 원본 BF16 또는 같은 W3 가중치의 단일 토큰 기준과 전체 로짓·캐시를 별도로 대조한다. 검산기는 저장된 기록만 읽으며 GPU를 다시 쓰지 않는다.

## 같은 답변을 생성하는 동안의 GPU 에너지

[측정 결과](../../reports/qwen4-gb10/product-energy.md) · [측정 범위와 실행 순서](energy-plan.md) · [원시 계수기 기록](../../reports/qwen4-gb10/gb10-01/product-energy/requests.csv)

```bash
python3 -BES test_energy.py
python3 -BES test_audit_energy.py
python3 -BES audit_energy.py --git
```

Hibana fast의 원래 계측 실행기는 여섯 응답을 측정한 뒤 `run.json`을 저장할 폴더가 없어 종료됐다. 결과표에는 새 프로세스에서 다시 측정한 여섯 응답을 사용했다. 재현할 때는 엔진과 연구 코드를 각각 고정 커밋 `a8f2459236dedc3c00c51079ea242b6427e3ae98`, `42581cc4ab00ca12887c831dff4f12ab12bb6735`의 깨끗한 체크아웃에 두고 아래 래퍼를 실행한다. 래퍼는 마지막 부가 기록의 폴더만 만든다. `OUTPUT`은 비어 있는 새 출력 경로다.

```bash
python3 -Bu retry_energy_hibana.py hibana --study "$STUDY" --engine "$PEER" \
    --folder "$OUTPUT" --root "$CKPT" --source "$SOURCE" \
    --updates "$UPDATES" --edits "$EDITS" --work "$WORK" --hf "$HF_CACHE"
```
