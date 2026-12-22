#!/usr/bin/env bash
set -euo pipefail

# PTXAS and all paths can be absolute or relative to the current working directory.
if [[ $# != 4 ]]; then
    echo "Usage: bash sanitize.sh CHECKPOINT EXPERT_CACHE PTXAS NEW_LOG_DIR" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
mkdir "$4"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
args=(python3 -IBu "$src/bounds.py" --assembler "$3" --cache "$2" --root "$1")
"${args[@]}" >"$4/all.log" 2>&1
"${args[@]}" --quick >"$4/once.log" 2>&1
for tool in memcheck initcheck synccheck racecheck; do
    flags=(--kernel-name 'regex=^((pack|gemm)_(up|down)(16|64)|(vector|compress|expand|round)_(up|down)|jobs(16|64)).*')
    if [[ $tool = initcheck ]]; then flags=(); fi
    if [[ $tool = synccheck ]]; then flags+=(--num-cuda-barriers 64); fi
    compute-sanitizer --tool "$tool" "${flags[@]}" --error-exitcode 47 \
        --report-api-errors no --target-processes all "${args[@]}" --quick \
        >"$4/$tool.log" 2>&1
done
python3 -BES "$src/bounds_report.py" --cache "$2" --logs "$4" --output "$4/bounds.json"
