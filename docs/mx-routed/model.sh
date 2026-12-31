#!/usr/bin/env bash
# Run the six model passes on a single idle GB10. The build checkout and
# published inputs are deliberately separate so earlier kernels stay pinned.
set -euo pipefail
if [[ $# != 6 ]]; then
    echo 'Usage: bash model.sh BUILD_ROOT CHECKPOINT LOCAL_CACHE W4_DIR PTXAS NEW_DIR' >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$1")
model=$(realpath "$2")
shared=$(realpath "$3")
bank=$(realpath "$4")
assembler=$(realpath "$5")
inputs="$src/../../reports/qwen4-gb10/gb10-01"
test "$(git -C "$repo" rev-parse HEAD)" = 48fb0cd5c6d51a22899eb0e8484ef2a3b71c01ee
test -z "$(git -C "$repo" status --porcelain)"
test -s "$model/tokenizer-compat/tokenizer.json"
test -s "$shared/ring-mid.safetensors"
test -x "$assembler"
test -s "$bank/manifest.json"
test -s "$inputs/holdout/reference.json"
mkdir "$6"
out=$(realpath "$6")
cp "$bank/manifest.json" "$out/"
cd "$repo/kernels/gb10-qwen4-lowbit"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.676
export PYTHONPATH="$PWD:$PWD/torch-ext:$PWD/../gb10-qwen4-attention/torch-ext:$PWD/../gb10-rmsnorm-gated/torch-ext${PYTHONPATH:+:$PYTHONPATH}"
for mode in smoke mtp-smoke score mtp; do
    extra=()
    case $mode in
        mtp-smoke) extra=(--match "$out/smoke.json") ;;
        mtp) extra=(--match "$out/score.json") ;;
    esac
    python3 -PBu "$src/full.py" --assembler "$assembler" \
        --root "$model" --private "$shared" --weights "$bank" \
        --inputs "$inputs" --output "$out/$mode.json" \
        --mode "$mode" --split 2 1 "${extra[@]}"
done

python3 -PBu "$src/expanded.py" --assembler "$assembler" \
    --root "$model" --private "$shared" --weights "$bank" \
    --inputs "$inputs" --output "$out/expanded.json" --match "$out/score.json"

python3 -PBu "$src/choice.py" --assembler "$assembler" \
    --root "$model" --private "$shared" --weights "$bank" \
    --inputs "$inputs" --output "$out/letter.json" --match "$out/score.json" \
    --mode mtp --split 2 1
