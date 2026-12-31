# GB10 커널의 게시 전 검사

[판정과 사례](README.md) · [배포 파일 검사기](../check_krew_release.py) · [빌더 전송 목록](rehearsal.json) · [라이선스를 추가한 로컬 목록](preview.json)

2026년 12월 31일에 NVIDIA GB10 한 대에서 검사했습니다. Linux aarch64, 드라이버 580.196.07, CUDA 13.0, PyTorch 2.14.1+cu130, Triton 3.8.0, Transformers 5.27.1, kernels 및 kernel-builder 0.19.1을 사용했습니다. 표의 파일 수는 Hub의 자동 관리 파일을 제외한 값입니다.

| `huggingface-KREW/` 아래 후보 | 빌더가 보낸 v1 파일 | 보완 후 v1 파일 | 보완 후 v1 바이트 |
| --- | ---: | ---: | ---: |
| `gb10-rmsnorm-gated` | 10 | 11 | 40,444 |
| `gb10-qwen4-attention` | 45 | 46 | 7,219,822 |
| `gb10-binary-draft` | 10 | 11 | 395,860 |
| `gb10-qwen4-lowbit` | 127 | 128 | 31,052,811 |
| 합계 | 192 | 196 | 38,708,937 |

검사 대상은 [소스 3d7f466](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/3d7f466296f12d84a603170d99658949ce900012/kernels)와 [빌더 a7d7093](https://github.com/huggingface/kernels/blob/a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f/kernel-builder/src/upload.rs#L701-L833)입니다. [모의 서버](rehearse.py)는 외부 네트워크가 차단된 컨테이너에서 `test-only/fixture`라는 가상 저장소의 빈 `main`과 `v1`을 사용합니다. 빌더가 요청한 유형은 `kernel`, 공개 설정은 `private=true`였습니다. `main`에는 카드 1개, `v1`에는 카드와 벤치마크, 빌드가 들어갔습니다. 실제 Hub 권한·브랜치 생성·대용량 전송은 검증하지 않았습니다.

네 저장소 모두 [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) 전문이 소스에 있지만 기본 전송 목록에서는 빠졌습니다. 로컬 미리보기는 두 브랜치에 `LICENSE`를 각각 추가합니다. `NOTICE`가 있으면 같이 복사합니다. 실제 배포 담당자는 두 브랜치에 필요한 고지를 반영하고 다시 확인해야 합니다. 프로젝트 전체나 다른 저작물에 동일한 라이선스를 부여하지 않습니다.

### 사용자 환경에서 추가로 필요한 것

`metadata.json`에서 네 패키지 모두 `python-depends`와 `kernel-depends`는 빈 목록입니다. [Hub의 추가 의존성 목록](https://huggingface.co/docs/kernels/kernel-requirements#allowed-dependencies)에 넣을 수 있는 패키지는 제한됩니다. 실제 사용자 환경에서 무엇이 설치되는지 확인하고 필수·선택 경로를 카드에 구분합니다.

- 이 장비의 Linux용 PyTorch 2.14.1+cu130은 Triton 3.8.0과 CUDA 바인딩을 함께 설치했습니다. RMSNorm의 단독 실행과 Transformers 연동은 다른 예시로 제공합니다.
- 어텐션과 저비트 모델 실행에는 [고정한 Transformers와 cuBLAS](../../kernels/gb10-qwen4-attention/README.md#패키지-빌드)를 확인합니다. 저비트 패키지는 경로에 따라 safetensors와 tokenizers도 사용합니다. 초안과 저비트 카드의 로컬 빌드 예시에는 게시한 각 저장소의 리비전으로 불러오는 예시를 추가해야 합니다.
- 저비트의 선택 기능 [mapped-grams](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/gram_transfer.py#L162-L189)는 실행 중 호스트의 `cc`로 C11 도우미를 컴파일해 임시 공유 라이브러리를 로드합니다. 이 경로를 제공하려면 컴파일러와 임시 디렉터리 조건을 명시하고 검증합니다. 첫 RMSNorm 후보에는 이 코드가 포함되지 않습니다.

[첫 후보의 단독 실행 검사](standalone.py)는 기존 설치에서 PyTorch와 kernels의 기본 의존성만 임시 경로에 연결하고 새 Python 프로세스에서 실행합니다. Transformers·safetensors·tokenizers·NumPy·PyArrow가 보이지 않는지 확인합니다. PyTorch가 NumPy 초기화 경고를 표시했지만, 입력 길이 1·49·256·847에 해당하는 네 합성 입력에서 BF16 값 4,722,688개가 일치했습니다. 전용 커널은 네 번 호출됐고 준비 이후 폴백은 없었습니다. 패키지 관리자로 처음부터 설치하는 시험은 별도로 필요합니다.

## 소스와 파일을 재현하기

저장소 루트에서 [GB10 환경과 고정 Rust 도구](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)를 준비합니다. 기존 `build/`에 여러 빌드의 파일이 섞일 수 있어 별도 복제본을 씁니다. 아래는 **로컬 실험**입니다. 공개 배포에는 다음 절의 샌드박스 검사를 먼저 적용합니다.

```bash
set -eu
audit=$PWD
work=$(mktemp -d)
revision=3d7f466296f12d84a603170d99658949ce900012
git clone --quiet --local "$audit" "$work/src"
git -C "$work/src" checkout --quiet --detach "$revision"
packages="$work/src/kernels"
export PYTHONDONTWRITEBYTECODE=1
for name in gb10-rmsnorm-gated gb10-qwen4-attention gb10-qwen4-lowbit gb10-binary-draft
do
  bash "$packages/$name/build.sh" >"$work/$name.log" 2>&1
done
test -z "$(git -C "$work/src" status --porcelain)"
python3 -BES "$packages/gb10-qwen4-lowbit/check_ptx.py" --build --recompile
python3 -BES docs/test_hf_snapshot.py
python3 -BES docs/check_krew_release.py --packages "$packages" --revision "$revision" \
  --stage "$work/preview" > "$work/preview.json"
diff -u docs/hf-krew/preview.json "$work/preview.json"
python -IB docs/hf-krew/standalone.py --packages "$packages" --revision "$revision"
```

미리보기는 이름·소스 커밋·빌드 해시·카드·라이선스·파일 구성을 확인합니다. 빌드에 남은 바이트코드, 알 수 없는 추가 파일, 연결된 파일과 기존 출력 디렉터리를 거부합니다. `--kernel gb10-rmsnorm-gated`로 첫 패키지만 검사할 수 있습니다. `--stage`를 생략하면 JSON만 출력합니다. `inventory_sha256`은 경로별 파일 해시를 정렬해 만든 비교값입니다. 작성자나 빌드 환경을 인증하지 않습니다.

### 실제 빌더의 파일 선택을 확인하기

위 빌드가 만든 Nix 캐시와 Docker 이미지를 그대로 사용합니다. 테스트용 서버가 모든 파일을 인라인으로 받습니다. 실제 Hub의 `.gitattributes`, Xet과 기존 파일 삭제는 이 모의 실험 범위 밖입니다.

```bash
image=$(sed -n 's/^image=//p' "$packages/gb10-rmsnorm-gated/build.sh")
docker run --rm --network=none --read-only --user "$(id -u):$(id -g)" \
  --cap-drop=ALL --security-opt=no-new-privileges --tmpfs /tmp:rw,nosuid,nodev,size=1g \
  -v krew-gb10-nix-236:/nix:ro -v "$packages:/src/kernels:ro" \
  -v "$audit/docs:/src/docs:ro" "$image" bash -euc '
    py=(/nix/store/*-python3-*/bin/python3)
    "${py[0]}" -IBS /src/docs/hf-krew/rehearse.py "$1"
  ' bash "$revision" > "$work/rehearsal.json"
diff -u docs/hf-krew/rehearsal.json "$work/rehearsal.json"
```

### 실제 모델과 비교하기

`CKPT`는 [Qwen4-35B-A3B의 고정 리비전](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)을 준비한 로컬 경로입니다. GPU를 사용하는 명령은 프로젝트 가상 환경에서 따로 실행합니다.

```bash
for name in gb10-rmsnorm-gated gb10-binary-draft gb10-qwen4-attention gb10-qwen4-lowbit
do
  (cd "$packages/$name" && HF_HUB_OFFLINE=1 python -B -m pytest -p no:cacheprovider -q tests)
done
python -IB docs/check_hf_snapshot.py --packages "$packages" --model "$CKPT"
python -IB docs/check_hf_layer.py --packages "$packages" --model "$CKPT" \
  --out "$work/mapping.json" --git
```

첫 번째 모델 검사는 네 패키지를 임시 캐시에서 불러와 고정 입력 `[1, 2, 3]`의 32개 생성 ID와 FP32 로짓 7,946,240개의 원시 지문을 비교합니다. 두 번째는 일반 Transformers에서 정규화 30개만 교체하고 원본·버전·리비전 경로를 대조합니다. 로컬 캐시에서 만든 참조는 실제 Hub 커밋과 다릅니다.

두 검사 모두 통과했습니다. [정규화만 바꾼 실행 기록](mapping.json)에서 버전과 리비전 경로 각각 960회 커널이 호출됐고 준비 후 기준 함수 호출은 0회였습니다. 생성 ID와 로짓 외에 BF16 게이트 값 4,177,920개와 캐시 텐서 132개의 지문도 원본과 일치했습니다. 합성 입력 한 건의 정확성 검사이며 성능 수치는 [별도 실험](gb10-rmsnorm.md)에서 얻었습니다. 다음 명령은 GPU 없이 저장된 기록과 소스 이력을 확인합니다.

```bash
python3 -BES docs/check_hf_layer.py --record docs/hf-krew/mapping.json --git
```

### 생성 시간과 메모리 재측정

[GB10 실행 가이드 4절](../../kernels/gb10-rmsnorm-gated/README.md#4-전체-모델에서-32토큰-생성-비교)의 다운로드 명령으로 가중치와 토크나이저를 기본 Hub 캐시에 준비합니다. 충분한 여유 공간을 확인한 뒤 GPU를 단독으로 쓰는 조건에서 실행합니다. 결과의 시간은 매번 달라집니다. [공개된 원자료](comparison.json)에서 비교할 항목과 [검산 명령](gb10-rmsnorm.md)을 확인할 수 있습니다.

```bash
python -IB docs/hf-krew/compare.py --packages "$packages" > "$work/comparison.json"
```

첫 예열에서 각 입력당 KREW 경로의 전용 커널 호출 960회와 초기화 후 기준 함수 호출 0회를 확인합니다. 측정 중에는 호출 감시를 제거합니다. 32토큰의 자유 생성 결과를 각 요청이 끝난 뒤 [기존 PyTorch 생성 ID](../../reports/qwen4-gb10/gb10-01/generation.json)와 비교합니다.

### 이번 검사에서 수정한 테스트

[최초 대상 6a559a7](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/6a559a756e2a80d5b0ff86a4ca7f2d4b6b7f2c14/kernels)의 저비트 테스트 6,240건 중 4건이 실패했습니다. 두 원인 모두 테스트가 이전 버전의 동작을 고정한 경우였습니다.

- [기록 검증 1건](../../kernels/gb10-qwen4-lowbit/tests/test_evidence.py)은 파일 경로별 해시 기록을 추가하기 전의 도우미를 기대했습니다. 현재 파일은 현재 지문으로 확인하고, 이전 측정의 원본 지문을 두 후속 지문 중 하나로 바꾸면 거부하는지 검사합니다.
- [PTX 검사 3건](../../kernels/gb10-qwen4-lowbit/tests/test_single_output_ptx.py)은 [단일 행의 이중 반올림을 막는 변경](https://github.com/Pseudo-Lab/hf-with-dgx-spark/commit/fbf0cd85f85ca188ddb89edfb1707fa43934f082) 전의 명령을 기대했습니다. 단일 행의 명시적 FP32 FMA와 여러 행의 벡터 FMA를 구분하고 각 명령 수와 반올림 방식을 검사합니다. 임시 복사본에서 명령을 바꾼 다섯 경우를 모두 거부했습니다.

두 수정은 테스트에 한정했습니다. 두 빌드의 192개 파일에서 소스 커밋으로 생성한 모듈 이름과 메타데이터 및 관련 해시를 제외한 내용은 같았습니다.

수정한 소스에서 재빌드한 뒤 패키지 테스트 **7,431건**이 모두 통과했습니다. RMSNorm 74건, 어텐션 1,031건, 바이너리 초안 86건, 저비트 6,240건입니다. 별도로 CPU에서 [스냅샷과 배포 목록](../test_hf_snapshot.py) 17건, [레이어 매핑 기록](../test_hf_layer.py) 5건이 통과했습니다. 하위 테스트는 합계에 더하지 않았습니다.

## 공개 전 확인할 사항

1. **격리된 빌드**. 이번 Docker 빌드 네 건에서 `sandbox = true`를 지정했지만 네임스페이스를 사용할 수 없어 Nix 2.36.0이 자동으로 격리를 해제했습니다. `sandbox-fallback = false`로 별도 시험하자 빌드가 중단됐습니다. [공식 빌드 수칙](https://huggingface.co/docs/kernels/builder/security)에 따라 샌드박스를 지원하는 깨끗한 Linux 빌더에서 `sandbox = true`와 `sandbox-fallback = false`를 함께 적용합니다. 기존 비격리 빌드의 캐시를 재사용하지 않고 실제 빌드 로그와 PTX 대조 결과를 보관합니다.
2. **조직 승인과 변경 범위**. 조직의 커널 생성 승인, 게시 담당자의 권한, 소스 검토와 공개 범위를 확인한 뒤 승인된 후보 하나부터 시작합니다. 기존 저장소가 있으면 현재 브랜치와 복구용 커밋을 먼저 기록합니다. 기존 [버전 브랜치와 카드의 관계](https://huggingface.co/docs/kernels/builder/build)를 확인하고 주 버전에 맞게 배포합니다.
3. **배포본 재검증**. `main`의 카드와 `v1`의 빌드·벤치마크·라이선스, 자동 관리 파일 및 불필요한 파일 유무를 확인합니다. 새 환경에서 검토한 **v1의 실제 Hub 커밋**을 고정합니다. 모든 패키지의 허용 목록을 한꺼번에 열지 않습니다.

```python
import os
from kernels import get_kernel

repo = "huggingface-KREW/gb10-rmsnorm-gated"
kernel = get_kernel(repo, revision=os.environ["REVIEWED_HUB_SHA"], trust_remote_code=[repo])
assert callable(kernel.rms_norm_gated_gb10)
```

위 코드는 게시 후 진입점만 확인합니다. [카드의 예시](../../kernels/gb10-rmsnorm-gated/CARD.md)와 기준 출력 비교까지 통과한 뒤 사용 안내를 공유합니다. Git 소스 SHA, 빌더 SHA, 모델 SHA와 각 Hub 브랜치의 SHA를 별도로 기록합니다.
