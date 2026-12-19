# 한 대의 GB10에서 외부 Qwen 4 구현과 비교하기

[전체 비교](../../reports/qwen4-gb10/matchup.md) · [원본과의 비트 검사](STREAM.md) · [veloGB10 비교 실행](VELO.md)

[패키지 설명](README.md)에 따라 세 커널을 빌드하고 `CKPT`, `raw`, `private`와 원본 대조군을 준비하세요. 셸 명령은 이 폴더에서 실행합니다. 두 번째와 세 번째 장비의 기록은 각각 `gb10-02`, `gb10-03` 아래에 둡니다. 모델 파일, 초안 가중치, 토큰화한 평가 입력과 서버 로그는 개인 폴더에만 둡니다.

## 입력과 시간 구간

1. [짧은 질문과 코드](../gb10-rmsnorm-gated/benchmark_model.py)는 생각 모드를 끄고 정수 ID 49개와 847개를 직접 넣습니다. 요청을 한 번에 하나씩 보냅니다. 매번 새 문맥으로 128토큰을 생성합니다. 모델별로 한 라운드를 예열하고 두 입력의 측정 순서를 바꿔 가며 세 번씩 잽니다.
2. [KMMLU와 JSON](../gb10-rmsnorm-gated/quality.py)은 각각 32토큰과 48토큰을 한도로 두고 EOS에서 멈춥니다. 첫 한 글자, [첫 줄에 제시된 선택지](grading.py), 마지막까지 완결된 JSON의 정답 수를 구분합니다. 결과 파일에는 생성 ID가 남습니다.
3. [GPUwerk의 벤치마크](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/bench.py.txt)는 다른 조건입니다. 기본 생각 모드로 코드 4개, 산문 4개, JSON 2개와 추론 2개를 두 라운드 돌립니다. 원문에서 질문만 읽고 고정한 요청 식별자를 붙입니다. [입력 준비 코드](public_suite.py)가 다운로드의 SHA-256을 대조하고 `PROMPTS` 리터럴만 읽습니다. 각 변형의 입력 ID 해시도 대조합니다. 외부에서 보고한 속도에는 다른 실행 옵션이나 식별자가 들어갈 수 있습니다.
4. 디코딩은 첫 토큰 이후의 `(N−1) / 초`입니다. llama.cpp 고정 길이에서는 서버 내부 시간을, 공개 문항에서는 추론 내용까지 포함한 첫 텍스트 조각부터 마지막 조각까지를 사용합니다. 스트림 조각 하나에 토큰 여러 개가 올 수 있습니다. 전체 호출 시간에는 로컬 HTTP 왕복이 들어갑니다. KREW는 프로세스 내 스트리머로 첫 토큰과 끝 토큰을 기록합니다. 각 런타임의 시계와 호출 경계가 다르므로 디코딩과 호출 전체를 함께 보세요.

모델별로 GPU를 독점하게 하세요. 같은 계열 안에서도 초안, 엔진, 가중치 또는 반올림 순서가 바뀌면 출력이 달라질 수 있습니다. 속도 측정의 반복 간 ID 일치와, 동일한 타깃에 초안을 더했을 때의 일치를 별도로 기록합니다. 두 검사는 원본 BF16 로짓과의 비트 동등성을 나타내지 않습니다.

## llama.cpp와 GGUF

[소스](https://github.com/ggml-org/llama.cpp/tree/84bfd4ac407f18f337ba0ec67afac53b8b383d81), [본체와 MTP](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06), [DFlash2](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/tree/90c21e219ee542ceaf02bb5e55adaf34688e7c56)의 고정 버전을 사용합니다. 저장소 안에 다시 내려받을 필요가 없도록 `private`를 개인 작업 폴더로 지정합니다. 변환 전후 실제 파일의 길이와 해시는 [목록](fixtures/gguf.json)과 대조합니다.

```bash
set -e
umask 077
export out=$(realpath "$private")
export rows=$(realpath "$raw")
export dest="$(dirname "$rows")/community"
mkdir -p "$dest"
export ll="$out/llama.cpp" lb="$out/build-llama"
export gg="$out/gguf" df="$out/draft"
export suite="$out/gpuwerk-bench.txt"
git clone https://github.com/ggml-org/llama.cpp "$ll"
git -C "$ll" checkout --detach 84bfd4ac407f18f337ba0ec67afac53b8b383d81
cmake -S "$ll" -B "$lb" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=121 -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_SUBPROCESS=OFF
cmake --build "$lb" --parallel 8 --target llama-server llama-quantize
curl -fLsS https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/bench.py.txt -o "$suite"
HF_HUB_OFFLINE=0 hf download ggml-org/Qwen4-35B-A3B-GGUF \
  --revision 3491e7cd686ae33d406931faf76db98fc6cb9c06 --local-dir "$gg" \
  --include '*-Q2_K-*.gguf' '*-Q4_K_M-*.gguf' 'mtp-Qwen4-35B-A3B-Q8_0.gguf'
HF_HUB_OFFLINE=0 hf download foobarbif/Qwen4-35B-A3B-DFlash2-GGUF \
  --revision 90c21e219ee542ceaf02bb5e55adaf34688e7c56 --local-dir "$df" \
  dflash2-Qwen4-35B-A3B-Q8_0.gguf
mtp="$gg/mtp-Qwen4-35B-A3B-Q8_0.gguf"
light="$out/mtp-q8-head-q2.gguf"
"$lb/bin/llama-quantize" --allow-requantize --output-tensor-type q2_k "$mtp" "$light" Q8_0 6
PYTHONPATH="$ll/gguf-py" python footprint.py "$CKPT" "$gg" "$dest/footprint.json"
```

[비교 실행기](community.py)는 자동 할당한 루프백 포트와 실험 조건마다 새로 시작하는 서버를 사용합니다. 한 실행 안에서는 모델을 한 번만 로드합니다. 질문별 접두사 캐시는 비웁니다. 초기 응답 중 일부 UTF-8 바이트가 빠지지 않게 고정 길이와 채점용 출력의 ID는 비스트리밍 응답에서 받습니다.

```bash
function measure_gguf() {
  local tag="$1" dtype="$2"
  shift 2
  python community.py --server "$lb/bin/llama-server" --root "$CKPT" \
    --model "$gg/Qwen4-35B-A3B-$dtype-00001-of-00003.gguf" \
    --log "$out/$tag.server" --out "$dest/$tag.json" --tokens 128 --repeats 3 \
    --quality 250 --public-suite "$suite" --ubatch 2048 --lazy off "$@"
}
measure_gguf gguf-q4 Q4_K_M
measure_gguf gguf-q2 Q2_K
measure_gguf gguf-head Q4_K_M --draft "$light" --spec mtp --depth 3 --p-min .3
measure_gguf gguf-mtp Q4_K_M --draft "$mtp" --spec mtp --depth 3 --p-min .3
measure_gguf gguf-dflash Q4_K_M --draft "$df/dflash2-Qwen4-35B-A3B-Q8_0.gguf" \
  --spec dflash2 --depth 7
```

[말뭉치 측정](gguf_quality.py)은 서버와 같은 리비전으로 [C++ 어댑터](teacher.cpp)를 빌드해 사용합니다. 원본 `reference.py`를 실행할 때 저장한 `wiki` 폴더가 필요합니다. 각 블록에서 문맥을 초기화하고 모든 입력과 출력의 위치를 확인합니다. GGUF는 런타임의 FP32 로짓을 읽으므로 차이에는 가중치 오차와 추론 구현 차이가 함께 들어갑니다.

```bash
g++ -std=c++17 -O3 -shared -fPIC -I"$ll/include" -I"$ll/ggml/include" \
  teacher.cpp -L"$lb/bin" -Wl,-rpath,"$lb/bin" -lllama -o "$out/teacher.so"
for quant in Q4_K_M Q2_K
do
  name=q4
  if [ "$quant" = Q2_K ]; then name=q2; fi
  python gguf_quality.py --server "$lb/bin/llama-server" --library "$out/teacher.so" \
    --model "$gg/Qwen4-35B-A3B-$quant-00001-of-00003.gguf" \
    --root "$CKPT" --wiki "$out/wiki" --out "$dest/$name-ppl.json"
done
```

## KREW와 대조하고 결과 확인하기

`public_local.py`는 `study.py`에서 검증한 프로필만 받습니다. 가중치, 그래프 빌드와 두 고정 길이 추적이 대조군과 같아야 합니다. 개인 폴더에 변환본을 만들어 두었다면 `compact-fast`에만 `--cache`를 추가할 수 있습니다.

```bash
for name in compact-fast lossless-plus
do
  python public_local.py "$CKPT" "$name" "$rows" "$out" "$suite" \
    "$dest/public-$name.json"
done
python regrade.py "$CKPT" "$dest"/gguf-*.json
python community_summary.py --directory "$dest" --controls "$rows" --sources --write
python community_summary.py --directory "$dest" --controls "$rows" --sources
```

기존 장비의 결과만 확인하려면 `python community_summary.py --sources`를 실행하세요. 원래 프롬프트, 정답과 토크나이저가 있으면 `regrade.py`로 출력 ID를 다시 채점할 수 있습니다. [검사기](community_summary.py)는 원본 입력, 호출 조건, 요약, 체크섬, 종료와 채점의 일관성을 확인합니다.

## NVFP4 모델과 GPTQ 3비트 전문가

이 실험은 별도의 [오프라인 실행기](compare_engines.sh)로 진행합니다. 매번 원본 토크나이저로 만든 정수열을 입력합니다. [기록 코드](engines.py)에서 예열 후 128토큰 6회, 한국어 250개와 JSON 32개, GPUwerk 24회, [공개 빠른 시험](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark/blob/5509c884b65fa7b12868db143a758c9ba4d4b0eb/bench/bench_quick.py)의 산문과 코드 각각 3회를 실행합니다. 마지막 두 시험에서는 요청마다 512토큰 이내에서 종료합니다. 입력에 모델별 서비스 템플릿을 다시 씌우지 않습니다. 시간 범위가 같은지 확인할 수 있도록 각 엔진의 측정 지점도 함께 기록합니다.

Hibana 두 구현의 기본 예열은 배치 상한이 1이어도 합성 요청 세 개를 동시에 열어 DFlash2 할당 한도를 초과했습니다. [실행기](engines.py)는 난수 시드 11의 300토큰 입력으로 한 요청에서 32토큰을 예열하고 캐시를 비웁니다. 이 결과와 각 고정 길이의 첫 실행은 집계에서 뺍니다. 측정 중에는 예열 때와 같은 동시성 1을 유지합니다.

아래 명령은 각 체크포인트의 고정 리비전을 Hugging Face 캐시에 설치합니다. `NV_WORK`는 이 캐시와 같은 파일시스템의 **비어 있는 개인 폴더**로 지정하세요. 원본 모델과 다른 런타임을 모두 쓰면 추가 용량이 필요합니다. Hibana 설정을 미리 지정하지 않은 새 셸에서 실행하세요. 외부 구현은 각 저장소의 사용 조건을 따릅니다.

```bash
set -euo pipefail
umask 077
export NV_WORK="$out/nv"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$NV_WORK/vllm"
cp "$suite" "$NV_WORK/gpuwerk-bench.txt"
export pinned=https://raw.githubusercontent.com/prestonlogan/Qwen4-35B-Single-DGX-Spark/5509c884b65fa7b12868db143a758c9ba4d4b0eb
curl -fsSL "$pinned/bench/bench_quick.py" -o "$NV_WORK/bench_quick.py.txt"
curl -fsSL "$pinned/tools/hibana-fast.env" -o "$NV_WORK/hibana-fast.env"
curl -fsSL "$pinned/tools/apply_dflash2_taps.py" -o "$NV_WORK/vllm/apply_dflash2_taps.py"
function fetch_weights() {
  HF_HUB_OFFLINE=0 hf download "$1" --revision "$2"
}
fetch_weights RadixArk/Qwen4-35B-A3B-NVFP4 7d83fac3c8f038eebf69d6373e332853fb5001a7
fetch_weights RadixArk/Qwen4-35B-A3B-NVFP4 b5e5f103d0413640b83981af5b9cb932fd0e6d53
fetch_weights RadixArk/Qwen4-35B-A3B-Dflash2 cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
fetch_weights RadixArk/Qwen4-35B-A3B-Dflash2 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8
fetch_weights prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana 4c786e3ed901beeb9f6b9c5f6fcf13f19f45fb68
git clone https://github.com/sharar-project/hibana "$NV_WORK/hibana"
git -C "$NV_WORK/hibana" checkout --detach c572dd1b2a811ffab69172aa747e35649d409a8e
git clone https://github.com/prestonlogan/hibana "$NV_WORK/preston-hibana"
git -C "$NV_WORK/preston-hibana" checkout --detach 4073e1ff7abb5bf0632420f66b09fe9a9e75f5a0
(cd "$NV_WORK/hibana" && unset VIRTUAL_ENV && uv sync --frozen --python 3.12)
docker pull vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
bash compare_engines.sh prepare
bash compare_engines.sh taps
```

`prepare`는 원본 입력을 만들고 [가중치 검사기](nv_payload.py)로 두 NVFP4 본체와 두 DFlash2의 파일 해시·텐서 범위, GPTQ 전문가 80개의 해시를 검사합니다. `taps`는 일회성 작업입니다. [고정 패치](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark/blob/5509c884b65fa7b12868db143a758c9ba4d4b0eb/tools/apply_dflash2_taps.py)의 해시를 확인한 뒤 네트워크가 차단된 컨테이너에서 `patch_config`와 `patch_model`만 실행합니다. 결과는 두 파일의 사본에만 씁니다. DFlash2에서만 이 사본을 사용합니다. 초안 출력층 FP8 변환과 별도 양자화 패치는 적용하지 않습니다.

```bash
modes=(hibana-0 hibana-7 hibana-fast-12 vllm-0 vllm-7)
for mode in "${modes[@]}"; do
  bash compare_engines.sh "$mode" --smoke
done
for mode in "${modes[@]}"; do
  bash compare_engines.sh "$mode"
  install -m 644 "$NV_WORK/$mode.json" "$dest/$mode.json"
done
install -m 644 "$NV_WORK/nv-sizes.json" "$(dirname "$dest")/nv-sizes.json"
python regrade.py "$CKPT" "$dest"/hibana-*.json "$dest"/vllm-*.json
python community_summary.py --directory "$dest" --controls "$rows" --sources --write
python community_summary.py --directory "$dest" --controls "$rows" --sources
```

- [Hibana 원본](https://github.com/sharar-project/hibana/tree/c572dd1b2a811ffab69172aa747e35649d409a8e)의 `exact`는 이 런타임의 NVFP4 설정 이름입니다. 요청마다 캐시를 비우고 제안 0개 또는 DFlash2 7개를 지정했습니다. `prefill_seconds`와 `decode_seconds`는 엔진 내부 시계이며 전체 시간은 `generate` 호출 전후입니다.
- [Hibana 파생판](https://github.com/prestonlogan/hibana/tree/4073e1ff7abb5bf0632420f66b09fe9a9e75f5a0)은 [고정 설정](https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark/blob/5509c884b65fa7b12868db143a758c9ba4d4b0eb/tools/hibana-fast.env)을 데이터로 읽고, [GPTQ 전문가](https://huggingface.co/prestonlogan/Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana/tree/4c786e3ed901beeb9f6b9c5f6fcf13f19f45fb68)를 사용합니다. DFlash2 최대 12개, n-gram `6:15`, 초안 어휘 98,304개와 전문가 예산 `20:64`를 유지합니다. 두 Hibana 모두 텍스트 한 요청, 최대 문맥 8,192, KV 풀 16,384, 디스크 캐시·비전·완화 채택 끄기를 사용합니다.
- vLLM은 컨테이너에서 동시성 1, 최대 문맥 8,192, BF16, Marlin, 접두사 재사용 끄기로 실행합니다. 엔진이 기록한 첫 토큰 지연 및 첫 토큰과 마지막 토큰의 시간 차이를 사용하고 전체 시간은 오프라인 `LLM.generate` 호출 전후입니다. 중간 선점, 프롬프트 재사용 또는 토큰 수 불일치가 있으면 측정을 거부합니다.

## 외부 모델도 별도 450문항에 채점하기

[대상과 문항 고정 규칙](../../reports/qwen4-gb10/evaluation-plan.md)을 따릅니다. [원본 실행](STREAM.md#새-문항-450개에서-답변과-로짓-확인)과 위의 1차 엔진 실행이 끝나면 숫자 입력만 각 런타임에 넘깁니다. 같은 요청 안에서 이전에 생성한 토큰은 사용할 수 있습니다. 요청이 끝나면 캐시를 비웁니다. 외부에서 실행하는 [생성 코드](external_eval.py)에는 정답과 원본 로짓이 필요하지 않습니다. 입력 파일, 생성 정수열과 로그는 모두 개인 폴더에 둡니다.

```bash
export audit="$(dirname "$rows")"
mkdir -p "$NV_WORK/samples"
python external_eval.py prepare --root "$CKPT" --out "$NV_WORK/heldout-inputs.json"
for mode in gguf-q4 gguf-head; do
  extra=()
  if [[ "$mode" = gguf-head ]]; then extra=(--draft "$light"); fi
  python external_eval.py gguf --input "$NV_WORK/heldout-inputs.json" \
    --server "$lb/bin/llama-server" --log "$NV_WORK/$mode-450.server" \
    --model "$gg/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" \
    --out "$NV_WORK/samples/$mode-450.json" "${extra[@]}"
done
for mode in hibana-7 vllm-7 hibana-fast-12; do
  bash compare_engines.sh "$mode" --evaluation
done
python external_summary.py "$audit/external" --complete --write \
  --base "$audit/holdout" --controls "$dest" --records "$rows" \
  --root "$CKPT" --grade "$NV_WORK"/samples/*-450.json
python external_summary.py "$audit/external" --complete \
  --base "$audit/holdout" --controls "$dest" --records "$rows" \
  --root "$CKPT" --grade "$NV_WORK"/samples/*-450.json
```

[재채점과 검사](external_summary.py)는 원래 토크나이저로 생성 결과를 읽고 정답과 대조합니다. 원본과 같은 입력, 앞서 측정한 엔진의 설정과 같은지 확인합니다. `--complete`를 쓰면 다섯 조합 중 하나라도 빠지면 실패합니다. 공개 파일에는 원래 질문이나 생성문을 복원할 배열을 저장하지 않습니다. 외부 응답은 생성한 ID와 정답률을 비교합니다. 어휘 전체 점수가 필요한 선택지 제한 실험과 로짓 비트 일치 주장은 KREW 실험에만 해당합니다.

## TensorFold와 NInfer의 공개 입력으로 길게 생성하기

[입력 17개](input_grid.py)의 원문 대신 커밋을 고정한 URL, 파일 해시, 템플릿 적용 후의 토큰열 해시를 사용합니다. [측정기](grid_run.py)는 외부 프로그램과 도구를 실행하지 않습니다. Qwen 4 원본은 입력당 한 번, KREW는 세 번 생성합니다. 동일한 가중치와 그리디 설정에서 17개 모두 토큰 ID와 종료 사유가 같아야 합니다. `reference`는 별도 프로세스로 먼저 실행합니다. KREW의 타이밍 구간에서는 원본 모델을 호출하지 않습니다.

아래 명령은 `--capacity`와 `--screen-head`를 지원하는 빌드를 대상으로 합니다. `DRAFT`는 [검증한 초안](STREAM.md) 폴더입니다. 생성 ID는 재채점용으로만 개인 폴더에 둡니다. 공개 결과는 `grid` 아래 JSON과 요약표입니다.

```bash
set -e
umask 077
inputs="$private/frozen"
grid="$(dirname "$raw")/community-inputs"
mkdir -p "$inputs" "$grid"
curl -fLsS 'https://raw.githubusercontent.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986/tensorfold/prompts/suite.json' -o "$inputs/suite.json"
curl -fLsS 'https://raw.githubusercontent.com/Neroued/ninfer/c64a4600f9603ab41c2455845907d754b33c495b/examples/cli/messages/scenario_structured_jsonl.json' -o "$inputs/scenario_structured_jsonl.json"
python input_grid.py "$CKPT" "$inputs"
for method in reference plain screen-plain screen-mtp2 screen-dfauto; do
  python grid_run.py "$CKPT" "$method" "$raw" "$private" "$inputs" "$grid" \
    --dflash-root "$DRAFT"
done
python grid_check.py "$grid" --records "$raw" --git --write --regrade "$CKPT" "$private/grid"
python grid_check.py "$grid" --records "$raw" --git
```

문장·코드 등 14개, 도구 2개, JSONL 1개를 따로 집계합니다. `mean_tok_s`는 요청별 단순 평균, `weighted_tok_s`는 첫 토큰을 제외한 전체 토큰 수를 디코딩 시간의 합으로 나눈 값입니다. `end_to_end`는 첫 토큰을 포함하며 GPU 동기화와 호스트 전달이 끝날 때까지 잽니다. 프롬프트 변환, 복호화, 검사와 모델 로딩은 시간에서 제외합니다. 입력 16개에는 4,096칸, 마지막 입력에는 16,384칸을 할당합니다. 원본은 자체 동적 캐시를 씁니다.

[마지막 요청 검사](grid_fixture.py)에서 생성된 숫자는 가상의 테스트 값입니다. 줄별 JSON 파싱, 8개 필드, ID 순서, 두 모델의 교대, 다섯 줄마다 상태 수 4대 1, 숫자별 등차수열을 확인합니다. 수치의 시작점과 증가량, 첫 모델과 경고 위치는 고정하지 않습니다. 중복 키, 비유한수, 불완전한 줄은 인정하지 않습니다. `prefix`는 첫 줄부터 스키마·ID·교대가 연속으로 맞는 길이입니다. 잘린 답변은 앞부분이 모두 유효해도 완성으로 집계하지 않습니다. 이 과제의 한도는 원문 조건인 8,192토큰입니다. 외부 엔진이 일부 초만 잘라 보고한 값과 직접적인 속도 비율을 계산하지 않습니다.

## 저비트 모델도 같은 공개 입력으로 실행하기

재사용할 모델은 [가중치 복원과 커널 검사](STREAM.md)를 먼저 통과해야 합니다. `--lowbit`은 무손실 결과의 하위 폴더에 가중치별로 기록합니다. 같은 저비트 모델에서 한 토큰씩 생성한 `plain`을 먼저 실행합니다. 두 초안 방식이 `plain`과 전체 ID 및 종료 사유까지 일치해야 합니다. 원본 BF16과 일치하는 문항 수도 따로 기록합니다.

```bash
for mode in plain mtp2 dfauto; do
  python grid_run.py "$CKPT" "$mode" "$raw" "$private" "$inputs" "$grid" \
    --lowbit compact-fast --dflash-root "$DRAFT"
done
python grid_check.py "$grid" --records "$raw" --git --write --regrade "$CKPT" "$private/grid"
python grid_check.py "$grid" --records "$raw" --git
```

## 빠르게 생성한 수학 예제의 출처와 재측정

[UniRound-Tec의 TensorFold 공개 코드](https://github.com/UniRound-Tec/Qwen4-35B-A3B-EXLR8-K4-TensorFold-DGX-Spark/blob/51ecba35b7f521d29585d5756b57ac28a8382994/scripts/benchmark_decode.py)와 [세 번의 공개 기록](https://github.com/UniRound-Tec/Qwen4-35B-A3B-EXLR8-K4-TensorFold-DGX-Spark/tree/51ecba35b7f521d29585d5756b57ac28a8382994/evidence)을 [자료 읽기 코드](peer_text.py)로 확인한다. 매번 바뀌는 세션 번호에 사용한 Unix 시각은 공개 기록에 없다. 우리 실험에서는 태그를 유지하고 고정한 세 숫자를 넣는다. 각 입력의 **토큰 수**는 외부 자료와 같아야 한다. ID가 완전히 같은 비교는 이 실험 안의 실행 경로 사이에서만 가능하다.

- 중복된 영어 입력을 한 번만 써서 영어, 중국어, 코드, 산술 각 하나씩 3세트다. 이미지와 도구 호출은 다루지 않는다. 산술에서만 생각 모드를 켜고 최대 512개, 나머지는 끄고 최대 192개를 생성한다. 원격 코드나 생성 코드는 실행하지 않는다.
- 공개 기록의 `GSM8K`는 같은 제과점 문제 한 개다. [검사기](peer_check.py)는 실제로 종료한 응답의 마지막 숫자가 계산값 625인지 확인한다. 정답 수가 아닌 개별 출력 확인용이다. 코드는 완성도나 실행 성공 여부를 평가하지 않는다.
- 원본은 세트당 1회, KREW는 3회다. 생성은 매번 새 대화에서 시작한다. 같은 세트의 모든 반복에서 출력 ID와 종료 조건이 같아야 한다. 무손실의 대조군은 Transformers, 저비트의 대조군은 각 목표의 `plain`이다. 가중치 파일 하나를 공유하는 여러 커널의 동등성 확인은 [전체 모델 실험](STREAM.md)을 참고한다.

```bash
umask 077
s="$audit/scenario-inputs"
o="$audit/scenarios"
mkdir -p "$s" "$o" "$private/scenarios"
base=https://raw.githubusercontent.com/UniRound-Tec/Qwen4-35B-A3B-EXLR8-K4-TensorFold-DGX-Spark/51ecba35b7f521d29585d5756b57ac28a8382994
curl --fail --location "$base/scripts/benchmark_decode.py" -o "$s/benchmark_decode.py.txt"
for f in bench_before_boost bench_final_boost bench_decode_after_prefill_nobulk
do
    curl --fail --location "$base/evidence/$f.json" -o "$s/$f.json"
done
# $private에는 STREAM.md에서 검증한 저비트 가중치 캐시가 있어야 한다.
python peer_run.py "$CKPT" "$raw" "$private" "$s" "$o" reference reference
python peer_run.py "$CKPT" "$raw" "$private" "$s" "$o" lossless-plus screen-plain
python peer_run.py "$CKPT" "$raw" "$private" "$s" "$o" lossless-plus screen-dfauto --dflash-root "$DRAFT"
python peer_run.py "$CKPT" "$raw" "$private" "$s" "$o" compact-fast plain
python peer_run.py "$CKPT" "$raw" "$private" "$s" "$o" compact-fast dfauto --dflash-root "$DRAFT"
python peer_check.py "$o" --git --records "$raw" --regrade "$CKPT" "$s" "$private/scenarios"
```

## Sparkles H2

[측정 결과](../../reports/qwen4-gb10/sparkles.md)에는 원본과 같은 입력 ID를 사용한 세 조건을 넣었습니다. 이 실험에는 CUDA 13.5, 위의 `CKPT`와 공개 질문 파일 `suite`, 오프라인으로 읽을 수 있는 [450문항](README.md)과 전체 Git 이력이 필요합니다. `sparks`는 새 디렉터리로 잡습니다. 설치된 CUDA 13.5 툴킷 경로를 `cuda135`에 넣으세요. Python 쪽 PyTorch와 확장 모듈은 원본 실험과 같은 환경을 사용합니다.

```bash
# kernels/gb10-qwen4-lowbit에서 시작
set -euo pipefail
sparks="$(realpath -m ../../.local/sparkles-run)"
panel="$(realpath ../../reports/qwen4-gb10/gb10-01)"
mkdir -m 700 -p "$sparks"
git clone https://github.com/devteapot/Sparkles "$sparks/src"
git -C "$sparks/src" checkout --detach bf2a4200b581ca44c1eee9452d0b4f9660a45121
python -B sparkles_build.py "$sparks/src" "$cuda135" "$sparks/build"
HF_HUB_OFFLINE=0 hf download carlid/Sparkles qwen4_recipe_b_plus_h2.q4gb10 qwen4_ple_fp8.bin \
  --revision 9d194c4f291b8f776d1e8aa811b168bdd5c3aa5e --local-dir "$sparks/pack"
HF_HUB_OFFLINE=0 hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors \
  --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir "$sparks/draft"
export HF_HUB_OFFLINE=1
for mode in base df mtp; do
  python -Bu sparkles_run.py "$CKPT" "$suite" "$sparks/pack" "$sparks/draft" \
    "$sparks/build" "$panel" "$sparks/private" "$sparks/results" "$mode"
done
python -B sparkles_check.py "$sparks/results" --panel "$panel" --git \
  --regrade "$CKPT" "$sparks/private" "$suite" --write
python -BES sparkles_chart.py "$sparks/results" --write
```

[sparkles_build.py](sparkles_build.py)는 소스 커밋을 검사하고 별도 경로에서 CLI와 [측정기](sparkles_driver.cpp)를 빌드합니다. 실행기는 본체와 PLE, 초안 설정과 가중치의 바이트 수와 SHA-256을 확인합니다. `private`에는 토큰 ID가 있으므로 로컬에 둡니다. 이미 공개한 결과의 검사에는 GPU, 체크포인트, 외부 소스가 필요하지 않습니다.

## qwengine에서 같은 24개 공개 질문과 450개 평가 문항 실행하기

[결과와 해석](../../reports/qwen4-gb10/qwengine.md) · [입력 검증](qwengine_check.py) · [외부 엔진을 호출하는 코드](qwengine_driver.cpp)

작업 위치와 `CKPT`, `suite`, `cuda135`, 450문항 및 Git 이력은 위의 Sparkles 실험과 같습니다. CMake 3.28 이상과 NVTX3 헤더를 포함한 CUDA 13.5 개발 도구를 사용합니다. 툴킷에서 NVTX3를 분리했다면 `nvtx3/`의 상위 디렉터리를 `CPATH`에 추가하세요. `qwe`는 새 경로로 잡습니다.

```bash
set -euo pipefail
umask 077
qwe="$(realpath -m ../../.local/qwengine-run)"
panel="$(realpath ../../reports/qwen4-gb10/gb10-01)"
mkdir -m 700 -p "$qwe"
git clone https://github.com/satellitedown/qwengine "$qwe/src"
git -C "$qwe/src" checkout --detach 40c0f48d412d5ba582bab9be8947e54bb14d8a61
export CUDA_HOME="$cuda135" CUDACXX="$cuda135/bin/nvcc"
export PATH="$cuda135/bin:$PATH"
export LD_LIBRARY_PATH="$cuda135/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -BES qwengine_build.py "$qwe/src" "$qwe/build"

HF_HUB_OFFLINE=0 hf download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --revision b5e5f103d0413640b83981af5b9cb932fd0e6d53 --local-dir "$qwe/target"
HF_HUB_OFFLINE=0 hf download RadixArk/Qwen4-35B-A3B-Dflash2 config.json model.safetensors \
  --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir "$qwe/draft"
export HF_HUB_OFFLINE=1
for mode in df base mtp; do
  python -Bu qwengine_run.py "$CKPT" "$suite" "$qwe/target" "$qwe/draft" \
    "$qwe/build" "$panel" "$qwe/private" "$qwe/results" "$mode"
done
python -B qwengine_check.py "$qwe/results" --panel "$panel" --git --write \
  --regrade "$CKPT" "$qwe/private" "$suite"
python -BES qwengine_splits.py "$qwe/results" --panel "$panel" --git --write \
  --private "$qwe/private"
python -BES qwengine_paths.py "$qwe/results" --panel "$panel" --git --write
```

프롬프트와 답변의 토큰열을 담은 `private`은 로컬에 둡니다. 이미 공개한 결과는 아래 세 명령으로 확인합니다. 최초 불일치 위치를 직접 재계산할 때만 위의 `--private` 입력도 필요합니다.

```bash
python -BES qwengine_check.py --git
python -BES qwengine_splits.py --git
python -BES qwengine_paths.py --git
```
