# GB10에 맞는 CUDA 커널만 미리 받기

[상위 이슈 #698](https://github.com/huggingface/kernels/issues/698) · [검토용 수정안과 테스트](kernels-cuda-target.diff) · [KREW 빌드와 공개 빌드 재현](check_hf_target.py) · [빌드할 때 GPU 명시하기](hf-kernel-builder-archs.md)

**호스트에 대상 GPU가 없어도 미리 받을 파일이 그 GPU를 지원하는지 확인**하는 제안이다. [기존 설치 함수](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernels/src/kernels/_internals/install.py)는 환경에 맞는 빌드를 고른 다음 스냅샷을 요청한다. [로더](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernels/src/kernels/_internals/load.py)는 현재 GPU의 아키텍처도 검사한다. 빌드와 실행 장소가 다르면 실행할 GPU의 정보를 배포 준비 단계에서 명시할 수 있어야 한다.

## 바꿀 범위

- Python의 `install_kernel(..., cuda_capability="12.1")`은 선택된 빌드와 의존성 트리 전체를 확인한다. `kernels download . --cuda-capability 12.1`은 `kernels.lock`의 모든 항목이 통과하면 그때부터 스냅샷을 받는다. 중간에 맞지 않는 항목이 있으면 앞에서 통과한 파일도 내려받지 않는다. `--all-variants`와는 같이 쓸 수 없다.
- 인수는 실행할 GPU의 계산 능력(major.minor)이다. 플랫폼, Torch 버전, CUDA 백엔드, ABI와 빌드 우선순위는 기존 선택을 따른다. CUDA용 Torch가 설치된 환경에서 GPU를 가리고 시험했다. 다른 플랫폼의 빌드를 대신 고르거나 한 바이너리 안에서 아키텍처별 코드를 분리하는 기능은 포함하지 않는다.
- 명시한 대상에서는 CPU 빌드를 거부한다. CUDA 빌드는 [기존 호환성 판정](https://github.com/huggingface/kernels/blob/668d09cb75f62ddd58ee01199b2d058562ac8bd1/kernels/src/kernels/_internals/archs.py)의 일반, `a`, `f`, `+PTX` 규칙을 재사용한다. 목록이 비었거나 전부 알 수 없는 표기이면 기존처럼 통과한다. 메타데이터와 실제 바이너리가 다르면 실행까지 보장할 수 없다. 실행 장치에서 원래 하던 검사는 계속 수행한다.
- 인수를 생략하면 기존 동작을 유지한다. 저장소 목록, 빌드 메타데이터를 읽는 비용은 남는다. 검사는 이후 전송이 실패할 때 설치 전체를 원상 복원하지 않는다.

## 실제 파일에서 확인한 차이

[공개 ReLU 커널의 고정 리비전](https://huggingface.co/kernels/kernels-community/relu/tree/00cd73396b10c19697b541e59af1dfcdae72bb71/build/torch214-cu130-aarch64-linux)을 새 임시 캐시로 받았다. `torch214-cu130-aarch64-linux`의 메타데이터에는 `7.5`부터 `12.1+PTX`까지의 항목이 있다.

| 같은 캐시에서 순서대로 호출 | 결과 | 해당 스냅샷의 파일 수 | 파일 크기 합계 |
| --- | --- | ---: | ---: |
| `7.0` 지정 | 지원하지 않는 대상임을 보고 | 1 | 1,083바이트 |
| `12.1` 지정 | 설치 완료 | 7 | 305,001바이트 |

첫 호출 뒤에는 `metadata.json`만 남았다. 다음 호출에서 메타데이터가 동일했고 내용 해시가 명시된 파일 5개 모두 SHA-256이 같았다. 나머지 두 파일은 메타데이터와 서명 파일이다. 이 검사는 내려받은 파일을 임포트하거나 실행하지 않는다. 위의 크기는 캐시에 있는 논리적인 파일 크기다. 압축, 프로토콜 오버헤드, 재시도에 따른 회선 전송량은 재지 않았다.

## KREW 패키지 네 개를 함께 확인하기

[로컬 빌드 eaeb594](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/eaeb59450b7e1a0546691f51b7f6f78942d91179/kernels)의 실제 파일과 메타데이터를 사용했다. [기존 검사기](check_hf_snapshot.py)로 출처·내용·구성을 먼저 확인했다. Hub 전송만 로컬에서 대체하고, Python 및 CLI 진입점, Rust의 잠금 파일 해석과 메타데이터 읽기, 빌드 선택은 그대로 썼다. 장치의 계산 능력을 읽으려 하면 검사에 실패한다.

| 방법과 지정 값 | 메타데이터 요청 | 스냅샷 요청 | 메타데이터 외에 선택된 파일 크기 |
| --- | ---: | ---: | ---: |
| Python 또는 CLI, 미지정 | 4 | 4 | 9,085,850바이트 |
| Python 또는 CLI, `12.1` | 4 | 4 | 9,085,850바이트 |
| Python 네 번, `12.0`·`9.0`·`13.0` 각각 | 4 | 1 | 21,659바이트 |
| CLI 한 번, `12.0`·`9.0`·`13.0` 각각 | 1 | 0 | 0바이트 |

세 전용 패키지는 `12.1`을 선언한다. RMSNorm은 대상 밖 입력을 처리할 대체 경로가 있어 아키텍처 제한을 선언하지 않는다. 독립적으로 네 번 설치하면 이 하나만 통과했다. CLI는 해당 잠금 파일에서 첫 항목부터 맞지 않아 중단했다. 앞에 통과한 항목이 있는 경우도 [회귀 테스트](kernels-cuda-target.diff)에 따로 넣었다. `13.0`은 호환성 분기를 확인하는 합성 입력이다.

## 재현

[0.19.1](https://github.com/huggingface/kernels/tree/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f)과 [개발판 668d09c](https://github.com/huggingface/kernels/tree/668d09cb75f62ddd58ee01199b2d058562ac8bd1) 사본에 같은 패치를 적용했다. 두 버전에서 위 표가 같았다. 대상 지정, 의존성, CLI의 잘못된 인수, 백엔드 충돌을 검사하는 19개 테스트를 추가했다. GPU를 가리고 아래 다섯 파일을 시험한 결과는 각각 **1,406개 통과, 1개 건너뜀**과 **1,405개 통과, 1개 건너뜀**이다. 건너뛴 항목은 실제 GPU에서 로더의 거부 동작을 확인하는 기존 테스트다.

각 리비전의 Rust 확장과 테스트 의존성, CUDA용 Torch를 준비한다. `HF_KERNELS`는 별도 소스 사본, `KREW_REPO`는 이 저장소와 같은 버전의 빌드가 있는 경로다. 원본에 없는 선택 기능이고 외부에 제출하지 않았다.

```bash
cd "$HF_KERNELS"
git apply --check "$KREW_REPO/docs/kernels-cuda-target.diff"
git apply "$KREW_REPO/docs/kernels-cuda-target.diff"
export PYTHONPATH="$HF_KERNELS/kernels/src"
CUDA_VISIBLE_DEVICES="" python -B -m pytest -q kernels/tests/test_{archs,validate,cli_variants,variants,data_kernel_lock}.py
python -B "$KREW_REPO/docs/check_hf_target.py" --packages "$KREW_REPO/kernels"
# 고정된 공개 파일을 읽는 별도 검사, Linux aarch64와 Torch 2.14 CUDA 13.0
python -B "$KREW_REPO/docs/check_hf_target.py" --public
```

위 테스트 중 공개 빌드 목록을 읽는 한 건과 `--public` 명령에 인터넷 연결이 필요하다. 일반 로컬 검사에서는 임시 경로를 만들고 사용자 토큰을 쓰지 않는다. 커널이나 모델을 업로드하지 않는다.
