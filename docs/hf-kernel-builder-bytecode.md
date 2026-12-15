# 빌드 검증 중 생성된 Python 캐시를 업로드 목록에서 제외하기

[로컬 수정안과 단위 테스트](kernel-builder-bytecode.diff) · [네 패키지의 배포 전 검사](hf-snapshot.md)

`kernel-builder`로 빌드한 디렉터리에서 Python 모듈을 불러오면 `__pycache__`가 생길 수 있다. [해시 계산](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernels-common/src/digest.rs#L95-L110)과 [다운로드](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernels/src/kernels/_internals/resolver.py#L26)는 이 디렉터리와 `.pyc`를 제외한다. 반면 [업로드 파일 목록 작성](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernel-builder/src/upload.rs#L807-L840)에 쓰이는 [재귀 탐색](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernel-builder/src/upload.rs#L929-L937)은 일반 파일을 모두 수집한다.

## 어떤 목록이 생성되는가

[패키지 네 개의 원본 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/ce78fa87153ca2577fe4eee8e6b8589afabf6a58/kernels)를 복사해 각 변형의 모든 Python 파일을 CPython 3.12의 `py_compile`로 한 번씩 컴파일했다. 캐시가 생긴 경로에서 Rust 함수 `collect_build_commit_ops`에 기존 원격 파일이 없는 경우를 입력했다. 실제 저장소를 만들거나 업로드 명령을 실행하지 않았다. 카드와 벤치마크는 이 함수의 대상 밖이다.

| 패키지 | 수정 전 추가 파일 | 수정 후 추가 파일 | 빠진 바이트코드 |
| --- | ---: | ---: | ---: |
| RMSNorm | 14 | 8 | 6 |
| 어텐션 | 67 | 35 | 32 |
| 초안 | 13 | 8 | 5 |
| 저비트 추론 | 89 | 46 | 43 |
| 합계 | 183 | 97 | 86 |

[안정 버전 0.19.1](https://github.com/huggingface/kernels/tree/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f)과 [개발 버전 668d09c](https://github.com/huggingface/kernels/tree/668d09cb75f62ddd58ee01199b2d058562ac8bd1)에서 회귀 테스트만 추가했을 때 두 번 모두 캐시 경로가 섞여 실패했다. 패치를 적용하면 `kernel-builder` 바이너리의 테스트가 각각 64/64개, 34/34개 통과한다. 별도의 로컬 테스트로 네 패키지의 추가 경로를 전부 대조했다. 두 버전 모두 수정 전에는 캐시가 포함된 183개 경로, 수정 후에는 원래 빌드의 97개 경로와 정확히 일치했다.

모듈을 일부만 사용하거나 `-B`로 실행하면 실제 캐시 수는 달라진다. 수정안은 탐색 중 `__pycache__`를 건너뛰고 파일 확장자가 `pyc`인 항목만 추가로 거른다. `kernel.pyc.txt` 같은 일반 파일은 보존한다. 기존의 같은 변형에 남은 파일을 정리하는 규칙과 다른 변형에 손대지 않는 규칙은 유지한다.

## 네트워크 없이 회귀 검사하기

의존성이 로컬에 준비된 별도 소스 사본에서 실행한다. `PATCH`에는 이 저장소의 `docs/kernel-builder-bytecode.diff` 절대 경로를 지정한다.

```bash
git apply --check "$PATCH"
git apply "$PATCH"
cargo test --locked --offline -p hf-kernel-builder --bin kernel-builder
```

네 실물 패키지의 파일까지 대조하려면 이 저장소의 [경로 검사기](check_hf_upload.py)로 재현할 수 있다. 검토한 [안정 버전 소스](https://codeload.github.com/huggingface/kernels/tar.gz/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f)와 [개발 버전 소스](https://codeload.github.com/huggingface/kernels/tar.gz/668d09cb75f62ddd58ee01199b2d058562ac8bd1)의 `.tar.gz`와 네 개의 깨끗한 로컬 빌드, Python 3.12, Rust와 오프라인 빌드 의존성이 필요하다. `KERNELS_ARCHIVE`를 한 아카이브의 경로로 두고 이 저장소 루트에서 실행한다.

```bash
python3 -BES docs/check_hf_upload.py "$KERNELS_ARCHIVE"
```

검사기는 두 아카이브의 SHA-256만 허용한다. GitHub가 압축 파일을 다시 만들면 같은 커밋이라도 거부될 수 있다. 임시 폴더에 소스와 패키지를 풀고 수정 전후에 한 번씩 경로 대조용 Rust 테스트를 넣어 `cargo test --offline --locked`로 실행한다. 이 테스트는 로컬 측정에만 쓰며 제안한 패치에는 합성 입력용 회귀 테스트만 넣었다. 새 커널이 추가되면 표의 숫자도 달라질 수 있다.

### Suggested issue for discussion

**Kernel Builder can include generated Python bytecode in build upload operations**

After import or local tests, a kernel variant may contain Python bytecode. The digest implementation and download filters already exclude these paths. The upload file walker still adds them. Could we align the upload walker with the existing exclusions? A minimal offline test can create a variant with a module, a sibling .pyc and a nested __pycache__, then inspect the paths produced by collect_build_commit_ops. No Hub account or network is needed.

AI disclosure — Codex assisted with the local reproduction, tests and a prototype. A focused reproduction prompt is “Compare the upload file list of a local kernel build before and after compiling its Python modules. Preserve metadata, PTX, ordinary Python files and unrelated variants.”
