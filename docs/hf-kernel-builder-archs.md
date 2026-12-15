# Hugging Face Kernel Builder의 GPU 아키텍처 설정 확인

[우리 빌드 설정](../kernels/gb10-binary-draft/build.toml) · [0.19.1 파서](https://github.com/huggingface/kernels/blob/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f/kernels-common/src/config/v6.rs) · [기여 절차](https://github.com/huggingface/kernels/blob/0ff339e9ce37e9a02003ae7c2543e74c691fb80e/CONTRIBUTING.md#open-an-issue-first)

KREW의 GB10 전용 Rust 커널을 패키징하는 중 `[torch-noarch]` 설정에서 문서와 파서가 다른 키를 사용함을 확인했다. 이 차이는 커널 실행 속도와 무관하다. `cuda_capabilities = ["12.1"]`을 사용해 실제로 빌드했고 `build/torch-cuda/metadata.json`의 `backend.archs` 값이 `["12.1"]`인지 확인했다. 아키텍처 제한을 해제하면 이 사실을 확인할 수 없으므로 제한을 유지한다.

다음은 유지보수자와 논의할 때 쓸 초안이다. [소스와 문서](https://github.com/huggingface/kernels/tree/0ff339e9ce37e9a02003ae7c2543e74c691fb80e)는 두 번째 리비전에서도 확인했다. 최초의 패키지 빌드에는 첫 번째 리비전을 사용했다. 상위 프로젝트는 변경 전 이슈 논의를 요청한다. 외부 이슈나 PR은 작성하지 않았다.

[아키텍처 제한을 도입한 PR](https://github.com/huggingface/kernels/pull/668)은 하드웨어에 따라 달라지는 패키지를 메타데이터에서 구분하는 목적을 설명한다. [668d09c](https://github.com/huggingface/kernels/tree/668d09cb75f62ddd58ee01199b2d058562ac8bd1)에서도 설정 파서와 해당 문서의 내용은 `0ff339e`와 같았고 두 수정안의 `git apply --check`가 각각 통과했다. 아래 빌더 실행 수는 앞서 검사한 두 리비전만 센다.

## 유지보수자 검토를 위한 문서 수정안

현재 파서를 따르기로 하면 [세 줄의 수정안](torch-noarch-spelling.diff)을 사용할 수 있다. `torch-noarch` 문단만 고치며 다른 백엔드와 파서는 바꾸지 않는다. 두 리비전에서 `git apply --check`가 통과했고 `0ff339e`의 문서 복사본에 적용해 해당 문단 밖의 변화가 없는지 확인했다. 검토하는 사람이 아래 명령으로 적용 가능 여부만 확인할 수 있다.

```bash
git -C "$HF_KERNELS" apply --check "$KREW_REPO/docs/torch-noarch-spelling.diff"
```

## 기존 설정을 유지하면서 하이픈 표기도 허용하는 수정안

[파서와 회귀 테스트 수정안](torch-noarch-aliases.diff)을 두 리비전의 별도 소스 사본에서 시험했다. **두 수정안 중 하나만 선택한다.** 기존 패키지의 설정은 현재 파서가 읽는 밑줄 표기를 유지한다.

- `TorchNoarch`의 두 필드에만 Serde의 `alias`를 추가한다. `cuda-capabilities`와 `rocm-archs`로 읽은 설정을 저장해도 기존 밑줄 표기로 출력된다. 해당 값이 백엔드별 아키텍처 목록으로 전달되는지도 검사한다.
- 다른 이름을 허용하는 범위를 늘리지 않는다. 두 표기를 한 파일에 중복 기입하면 실패하며, 문서에 있던 오타 `cuda-capabilites`도 실패해야 한다. 이 오타만 문서에서 바로잡는다.
- 먼저 테스트만 적용하면 두 리비전 모두 `unknown field`로 실패했다. 파서까지 적용한 뒤에는 아래와 같았다. `check-config`는 각 리비전에서 빌드한 실행 파일을 사용했다. CUDA 패키지의 실제 빌드는 앞서 설명한 `0.19.1`의 기존 문법을 썼고, ROCm은 설정 검사에만 포함했다.

| 원본 리비전 | `kernels-common` 라이브러리 테스트 | 수정 후 정상 설정 | 수정 후 잘못된 설정 거부 |
| --- | ---: | ---: | ---: |
| [0.19.1](https://github.com/huggingface/kernels/tree/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f) | 129/129 | 4/4 | 5/5 |
| [0.20.0-dev0](https://github.com/huggingface/kernels/tree/0ff339e9ce37e9a02003ae7c2543e74c691fb80e) | 132/132 | 4/4 | 5/5 |

[설정 검사기](check_noarch.py)는 CUDA와 ROCm에서 각 표기를 한 번씩 쓰고, 두 표기를 함께 넣은 두 순서와 CUDA 오타까지 총 9개 입력을 만든다. 수정 전에는 밑줄 두 건만 통과하고 나머지 7건은 `Unknown field`로 실패했다. 수정 후에는 두 종류의 표기를 모두 받아들였다. 중복 네 건은 `Duplicate field`로, 오타 한 건은 `Unknown field`로 거부했다. 두 리비전 모두 수정 전후 18건씩, 총 36건의 종료 상태와 오류 종류를 확인했다.

검토용으로 따로 받은 깨끗한 소스 디렉터리에서 아래 명령을 실행한다. Cargo와 C/C++ 빌드 도구, OpenSSL 개발 헤더가 필요하다. `KREW_REPO`는 이 저장소의 절대 경로다.

```bash
patch="$KREW_REPO/docs/torch-noarch-aliases.diff"
git apply --check "$patch"
cargo build --locked -p hf-kernel-builder --bin kernel-builder
python3 -BES "$KREW_REPO/docs/check_noarch.py" target/debug/kernel-builder
git apply --include=kernels-common/src/config/mod.rs "$patch"
# 새 테스트만 적용한 이 시점에는 실패해야 한다.
cargo test --locked -p kernels-common --lib v6_torch_noarch_arch_keys
git apply --exclude=kernels-common/src/config/mod.rs "$patch"
cargo test --locked -p kernels-common --lib
cargo build --locked -p hf-kernel-builder --bin kernel-builder
python3 -BES "$KREW_REPO/docs/check_noarch.py" target/debug/kernel-builder --expect-aliases
export PATH="$PWD/target/debug:$PATH"
```

아래의 `Reproduction` 명령으로 각 사례를 직접 확인할 수도 있다. 로컬 검증에만 사용했으며 외부 저장소에 변경을 올리지 않았다.

## Draft issue for huggingface/kernels

**Edition 6 torch-noarch rejects the documented architecture keys**

I ran into this while packaging a GB10-specific PTX kernel using the Torch JIT path. The problem can be reproduced with just a config file, without the model, Rust compiler or GPU.

- Tested on Linux aarch64 with `hf-kernel-builder 0.19.1` from [a7d7093](https://github.com/huggingface/kernels/commit/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f).
- At [0ff339e, docs](https://github.com/huggingface/kernels/blob/0ff339e9ce37e9a02003ae7c2543e74c691fb80e/docs/source/builder/writing-kernels.md#L309-L328), the option list uses hyphens. The preceding paragraph also spells the CUDA option `cuda-capabilites`.
- At [0ff339e, source](https://github.com/huggingface/kernels/blob/0ff339e9ce37e9a02003ae7c2543e74c691fb80e/kernels-common/src/config/v6.rs#L136-L146), `TorchNoarch` rejects unknown fields and declares both options with underscores. I built and ran `kernel-builder` from both revisions, before and after the alias patch. The two original binaries reject the hyphenated keys. Both patched binaries accept either spelling and reject duplicates in either order.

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

The names in the user guide should pass `check-config`. Would the maintainers prefer documenting the accepted spellings or also accepting hyphenated aliases while retaining the existing keys? I tested a small, local Serde alias change on both revisions. It preserves the original serialized names and rejects conflicting spellings. A regression test also checks that both forms produce the same per-backend architecture lists. The scope here is `[torch-noarch]` only.

### AI assistance

This reproduction and issue draft were developed with Codex during a request to build and benchmark CUDA Rust kernels on GB10 and investigate any improvements needed in Hugging Face Kernels.

A focused reproduction prompt is “Test the documented `torch-noarch` architecture keys with `kernel-builder check-config`, preserve current spellings and duplicate-key errors, and show the smallest documentation or parser change.”
