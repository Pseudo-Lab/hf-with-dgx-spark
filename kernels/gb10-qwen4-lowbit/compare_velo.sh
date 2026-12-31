#!/usr/bin/env bash
# Use an isolated loopback interface for the server and its only client.
set -euo pipefail
umask 077
root="$(realpath "${VELOCITY_WORK:?set VELOCITY_WORK}")"
mode=${1:?choose a variant}
case "$mode" in
  bf16|bf16-mtp|bf16-warp) base=original ;;
  v335-warp) base=VeloQ1-3.35bpw ;;
  v226-warp) base=VeloQ1-2.26bpw ;;
  *) exit 2 ;;
esac
case "${2:-}" in
  --smoke) suffix=-smoke ;;
  '') suffix= ;;
  *) exit 2 ;;
esac
image=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
cd "$(dirname "$0")"
echo "a43412abc07707e94e9d6830fa52fa0a955db8b9bff289625c400401b8141f71  $root/velogb10/gb10_inference" | sha256sum -c -
test -s "$root/input.json"
test -d "$root/mounts/$base"
mkdir -p "$root/out/cache"
if [[ -f "$root/out/$mode$suffix.json" && -z "$suffix" ]]; then
    echo "Record exists. Use a new output folder." >&2
    exit 2
fi
draft=()
if [[ $mode = *-warp ]]; then
    dir=DotH-DWarp-v2-NVFP4
    test -f "$root/mounts/$dir/nvfp4.safetensors"
    draft=(-v "$root/mounts/$dir:/weights/$dir:ro")
fi
docker run --rm --network none --read-only --cap-drop ALL --security-opt=no-new-privileges \
    --gpus all --shm-size=2g --tmpfs /tmp:rw,nosuid,nodev,size=2g \
    --user "$(id -u):$(id -g)" --entrypoint python3 -w /app \
    -e HOME=/out/cache -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=6 \
    -v "$root/out:/out:rw" -v "$root/input.json:/inputs.json:ro" \
    -v "$root/velogb10:/app:ro" -v "$root/mounts/$base:/weights/$base:ro" \
    -v "$PWD/velo_probe.py:/probe.py:ro" "${draft[@]}" "$image" -Bu /probe.py "$@"
