#!/usr/bin/env bash
# Pin the source, weight files and execution boundary before timing.
set -euo pipefail
umask 077
src="$(realpath "${FOLD_WORK:?define FOLD_WORK}")"
root="$(realpath "${FOLD_DRAFT:?define FOLD_DRAFT}")"
cd "$(dirname "$0")"
case "${1:-}" in
  df2|bare) ;;
  *) exit 2 ;;
esac
case "${2:-}" in
  --smoke) suffix=-smoke ;;
  '') suffix= ;;
  *) exit 2 ;;
esac
test "$#" -le 2
image=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
mkdir -p "$src/zout" "$src/zcache"
test "$(git -C "$src/zsrc" rev-parse HEAD)" = "51ecba35b7f521d29585d5756b57ac28a8382994"
test -z "$(git -C "$src/zsrc" status --porcelain --untracked-files=all --ignored)"
test -s "$src/zinput.json"
test -s "$src/zverified.json"
if [[ -f "$src/zout/$1$suffix.json" && -z "$suffix" ]];then
    echo "Choose a new output directory for a new run." >&2
    exit 2
fi
echo "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f  $root/config.json" | sha256sum -c -
echo "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d  $root/model.safetensors" | sha256sum -c -
python tensorfold_files.py "$src/zmodel" "$src/zverified.json"
docker run --rm --pull never --network none --read-only --cap-drop ALL --security-opt=no-new-privileges \
    --gpus all --shm-size=2g --tmpfs /tmp:rw,nosuid,nodev,size=2g \
    --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
    --user "$(id -u):$(id -g)" --entrypoint python3 -w /recipe \
    -e HOME=/cache -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=6 -e MAX_JOBS=4 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    -v "$src/zout:/out:rw" -v "$src/zcache:/cache:rw" -v "$src/zinput.json:/inputs.json:ro" \
    -v "$src/zsrc:/recipe:ro" -v "$src/zmodel:/model:ro" \
    -v "$(realpath "$root/config.json"):/draft/config.json:ro" \
    -v "$(realpath "$root/model.safetensors"):/draft/model.safetensors:ro" \
    -v "$PWD/tensorfold_probe.py:/probe.py:ro" "$image" -Bu /probe.py "$@"
