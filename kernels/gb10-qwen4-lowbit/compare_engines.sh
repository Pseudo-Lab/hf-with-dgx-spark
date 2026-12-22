#!/usr/bin/env bash
# Serial offline runners. Run from kernels/gb10-qwen4-lowbit with the KREW Python active.
# Keep source, caches and complete input IDs outside the published reports.
set -euo pipefail
umask 077
here="$(pwd -P)"
work="$(realpath "${NV_WORK:?set NV_WORK to a private working folder}")"
hf="$(realpath "${HF_HOME:-$HOME/.cache/huggingface}")"
engine=${1:?choose prepare, hibana-0, hibana-7, hibana-fast-12, vllm-0, or vllm-7}
q=250
repeats=3
if [[ ${2:-} == --smoke ]]; then
    q=2
    repeats=1
elif [[ ${2:-} == --evaluation ]]; then
    q=450
elif [[ $# -ne 1 ]]; then
    echo 'Expected a runner name and optionally --smoke or --evaluation' >&2
    exit 1
fi
export HF_HUB_OFFLINE=1
image=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
target="$hf/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots"
draft="$hf/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2/snapshots"
experts="$hf/hub/models--prestonlogan--Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana/snapshots/4c786e3ed901beeb9f6b9c5f6fcf13f19f45fb68"
vtarget=b5e5f103d0413640b83981af5b9cb932fd0e6d53
vdraft=162f0a55c9d0649a91eaf7d4514df15f6c5c95c8
hdraft=cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
site=/usr/local/lib/python3.14/dist-packages/vllm
vc="$work/vllm"
suite=(--root "${CKPT:?set CKPT}" --public-suite "$work/gpuwerk-bench.txt" --quick "$work/bench_quick.py.txt")
measure=(--quality "$q" --repeats "$repeats")
entry=engines.py
input="$work/full.json"
if [[ "$q" = 450 ]]; then
    entry=external_eval.py
    input="$work/heldout-inputs.json"
    measure=()
fi
tag="$engine-$q"
samples="$work/samples"
mkdir -p "$samples"
case "$engine" in
    prepare)
        python engines.py prepare "${suite[@]}" --out "$work/full.json"
        python external_eval.py prepare --root "$CKPT" --out "$work/heldout-inputs.json"
        python nv_payload.py "$work/nv-sizes.json" --scan "$target" "$draft" "$experts"
        exit
        ;;
    taps)
        # The patch writes only to two disposable copies. Never modify the container image.
        cd "$vc"
        echo '3b37d3eebf3c3d8fa4cd179b10a352fb749534f9b28bf8679408ec942e109f5b  apply_dflash2_taps.py' | sha256sum -c -
        mkdir -p target/snapshots draft/snapshots taps
        # Hardlink only on the same volume. These two trees are mounted read-only.
        [[ ! -e "target/snapshots/$vtarget" && ! -e "draft/snapshots/$vdraft" ]] || {
            echo "Use a fresh taps folder" >&2
            exit 1
        }
        cp -rL --link "$target/$vtarget" "target/snapshots/$vtarget"
        cp -rL --link "$draft/$vdraft" "draft/snapshots/$vdraft"
        safe=(--rm --network none --read-only --cap-drop ALL --user "$(id -u):$(id -g)")
        docker run "${safe[@]}" --entrypoint /bin/sh -v "$vc/taps:/taps:rw" "$image" -ec \
            "cp $site/model_executor/models/config.py /taps/config.py; cp $site/models/qwen4_exp/nvidia/model.py /taps/model.py"
        docker run "${safe[@]}" --entrypoint python3 \
            -v "$vc/apply_dflash2_taps.py:/work/patch.py:ro" \
            -v "$vc/taps/config.py:$site/model_executor/models/config.py:rw" \
            -v "$vc/taps/model.py:$site/models/qwen4_exp/nvidia/model.py:rw" \
            "$image" -B -c 'import sys;sys.path.insert(0,"/work");import patch;patch.patch_config();patch.patch_model()'
        exit
        ;;
    hibana-0|hibana-7|hibana-fast-12)
        upstream="$work/hibana"
        impl="$upstream"
        more=()
        if [[ "$engine" = hibana-fast-12 ]]; then
            impl="$work/preston-hibana"
            more=(--recipe "$work/hibana-fast.env" --experts "$experts")
            cmp "$upstream/pyproject.toml" "$impl/pyproject.toml"
            cmp "$upstream/uv.lock" "$impl/uv.lock"
        else
            export HIBANA_PROFILE=exact HIBANA_SSD=0 HIBANA_VISION=0 HIBANA_KV_POOL_TOKENS=16384
        fi
        (
            cd "$impl"
            unset VIRTUAL_ENV
            export PATH="$upstream/.venv/bin:$PATH" PYTHONPATH="$impl" HIBANA_HF_CACHE="$hf"
            "$upstream/.venv/bin/python" -u "$here/$entry" "${engine%-*}" --depth "${engine##*-}" \
                --draft "$draft/$hdraft" --input "$input" "${measure[@]}" "${more[@]}" --out "$samples/$tag.json"
        )
        ;;
    vllm-0|vllm-7)
        mkdir -p "$vc/compile"
        patches=()
        if [[ "$engine" = vllm-7 ]]; then
            patches=(-v "$vc/taps/config.py:$site/model_executor/models/config.py:ro"
                     -v "$vc/taps/model.py:$site/models/qwen4_exp/nvidia/model.py:ro")
        fi
        docker run --rm --network none --gpus all --shm-size=8g --user "$(id -u):$(id -g)" --entrypoint python3 \
            -v "$here/engines.py:/work/engines.py:ro" -v "$input:/work/schema.json:ro" \
            -v "$here/external_eval.py:/work/external_eval.py:ro" \
            -v "$samples:/results:rw" -v "$vc/compile:/work/cache:rw" \
            -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_DO_NOT_TRACK=1 -e HOME=/work/cache \
            -e OMP_NUM_THREADS=6 -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
            -v "$vc/target:/target:ro" -v "$vc/draft:/draft:ro" "${patches[@]}" "$image" \
            -u "/work/$entry" vllm --root "/target/snapshots/$vtarget" --draft "/draft/snapshots/$vdraft" \
            --depth "${engine##*-}" --input /work/schema.json "${measure[@]}" --out "/results/$tag.json"
        ;;
    *) echo "Unknown engine $engine" >&2; exit 1 ;;
esac
if [[ "$q" = 250 ]]; then
    python engines.py score "${suite[@]}" --input "$samples/$tag.json" --out "$work/$engine.json"
fi
