# Hugging Face Kernel Builder의 GPU 아키텍처 설정 확인

[우리 빌드 설정](../kernels/gb10-binary-draft/build.toml) · [0.19.1 파서](https://github.com/huggingface/kernels/blob/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f/kernels-common/src/config/v6.rs) · [기여 절차](https://github.com/huggingface/kernels/blob/0ff339e9ce37e9a02003ae7c2543e74c691fb80e/CONTRIBUTING.md#open-an-issue-first)

KREW의 GB10 전용 Rust 커널을 패키징하는 중 `[torch-noarch]` 설정에서 문서와 파서가 다른 키를 사용함을 확인했다. 이 차이는 커널 실행 속도와 무관하다. `cuda_capabilities = ["12.1"]`을 사용해 실제로 빌드했고 `build/torch-cuda/metadata.json`의 `backend.archs` 값이 `["12.1"]`인지 확인했다. 아키텍처 제한을 해제하면 이 사실을 확인할 수 없으므로 제한을 유지한다.

다음은 유지보수자와 논의할 때 쓸 초안이다. [소스와 문서](https://github.com/huggingface/kernels/tree/0ff339e9ce37e9a02003ae7c2543e74c691fb80e)는 두 번째 리비전에서도 확인했다. 실행한 버전은 첫 번째 리비전이다. 상위 프로젝트는 변경 전 이슈 논의를 요청한다. 외부 이슈나 PR은 작성하지 않았다.

## 유지보수자 검토를 위한 문서 수정안

현재 파서를 따르기로 하면 [세 줄의 수정안](torch-noarch-spelling.diff)을 사용할 수 있다. `torch-noarch` 문단만 고치며 다른 백엔드와 파서는 바꾸지 않는다. 두 리비전에서 `git apply --check`가 통과했고 `0ff339e`의 문서 복사본에 적용해 해당 문단 밖의 변화가 없는지 확인했다. 유지보수자가 하이픈 별칭도 받기로 하면 호환성과 테스트 범위를 다시 논의해야 한다. 검토하는 사람이 아래 명령으로 적용 가능 여부만 확인할 수 있다.

```bash
git -C "$HF_KERNELS" apply --check "$KREW_REPO/docs/torch-noarch-spelling.diff"
```

## Draft issue for huggingface/kernels

**Edition 6 torch-noarch rejects the documented architecture keys**

I ran into this while packaging a GB10-specific PTX kernel using the Torch JIT path. The problem can be reproduced with just a config file, without the model, Rust compiler or GPU.

- Tested on Linux aarch64 with `hf-kernel-builder 0.19.1` from [a7d7093](https://github.com/huggingface/kernels/commit/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f).
- At [0ff339e, docs](https://github.com/huggingface/kernels/blob/0ff339e9ce37e9a02003ae7c2543e74c691fb80e/docs/source/builder/writing-kernels.md#L309-L328), the option list uses hyphens. The preceding paragraph also spells the CUDA option `cuda-capabilites`.
- At [0ff339e, source](https://github.com/huggingface/kernels/blob/0ff339e9ce37e9a02003ae7c2543e74c691fb80e/kernels-common/src/config/v6.rs#L136-L146), `TorchNoarch` rejects unknown fields and declares both options with underscores. I checked the source of that revision without running its binary.

### Reproduction

Run the following in Bash with the pinned `kernel-builder` on PATH.

```bash
(
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  kernel-builder --version
  for field in cuda-capabilities cuda-capabilites cuda_capabilities rocm-archs rocm_archs
  do
    mkdir "$tmp/$field"
    backend=cuda
    arch=12.1
    if [[ "$field" == rocm* ]]; then backend=rocm; arch=gfx942; fi
    cat > "$tmp/$field/build.toml" <<EOF
[general]
name = "gb10-binary-draft"
version = 1
edition = 6
license = "Apache-2.0"
backends = ["$backend"]

[general.hub]
repo-id = "huggingface-KREW/gb10-binary-draft"

[torch-noarch]
pyext = ["py", "pyi", "ptx"]
$field = ["$arch"]
EOF
    if kernel-builder check-config "$tmp/$field"; then
      echo "OK $field"
    else
      echo "FAIL $field"
    fi
  done
)
```

### Observed results

| Key | `check-config` |
| --- | --- |
| `cuda-capabilities` | Unknown field |
| `cuda-capabilites` | Unknown field |
| `cuda_capabilities` | OK |
| `rocm-archs` | Unknown field |
| `rocm_archs` | OK |

Only the CUDA variant was built. The ROCm result concerns config parsing only. The successful CUDA build included the requested SM version in the metadata.

### Expected behavior

The names in the user guide should pass `check-config`. Would the maintainers prefer documenting the accepted spellings or also accepting hyphenated aliases while retaining the existing keys? A small regression test could parse the example for each backend and assert the exported architecture list. The scope here is `[torch-noarch]` only.

### AI assistance

This reproduction and issue draft were developed with Codex during a request to build and benchmark CUDA Rust kernels on GB10 and investigate any improvements needed in Hugging Face Kernels.
