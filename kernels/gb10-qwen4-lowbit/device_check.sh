#!/usr/bin/env bash
# Run from this checkout after building all three HF packages.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
compute-sanitizer --version
for tool in memcheck initcheck racecheck synccheck; do
    options=()
    args=()
    case "$tool" in
        memcheck)
            # Python's CUDA bindings probe optional driver symbols. Suppress
            # only API return-value reports. Keep all memory-access checks.
            options=(--report-api-errors no)
            ;;
        racecheck|synccheck)
            args=(--quick)
            ;;
    esac
    echo "Running $tool"
    compute-sanitizer --error-exitcode 87 --tool "$tool" "${options[@]}" \
        python -u device_check.py "${args[@]}"
done
