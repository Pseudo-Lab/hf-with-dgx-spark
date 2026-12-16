# Hugging Face Rust RMSNorm에서 Qwen 4의 게이트 실행하기

[450문항의 답변과 정오 변화](../reports/qwen4-gb10/gate-quality.md)

[준비 코드](../experiments/krew-oxide-gated/community.py) · [오프라인 실험](../experiments/krew-oxide-gated/community_probe.py) · [측정 파일](../reports/qwen4-gb10/gb10-01/community-rs) · [CPU 검사기](../experiments/krew-oxide-gated/community_audit.py) · [실제 문장에서 합산 순서의 영향](../reports/qwen4-gb10/reduction-order.md)

**기존 RMSNorm을 그대로 두고 Qwen 4 전용 추론 함수를 추가했다.** NVIDIA GB10에서 [커뮤니티 Rust RMSNorm](https://github.com/huggingface/kernels-community-rs/tree/0c12668032a049c4173191dda42161643c8e505c/rmsnorm)의 기존 테스트가 변경 전후에 각각 118개 통과했다. 로컬 확장판을 Transformers의 30개 게이트에 연결했을 때 40층 모델의 생성 토큰과 원시 로짓, 캐시가 원본과 같았다. 이 결과는 로컬 빌드에서 얻었다. 이 글의 추가 함수는 별도 보관한 소스에서만 실행했다.

## 일반 RMSNorm에 시그모이드를 곱하면 충분한가

[두 빌드의 원래 연산](../reports/qwen4-gb10/gb10-01/community-rs/old.json)은 같은 입력에서 같은 비트를 냈다. `casting_mode="llama"`와 `eps=1e-6`을 주고 BF16 결과에 FP32 시그모이드를 곱한 뒤 BF16으로 반올림했다. Qwen 4의 PyTorch 기준식과 비교하면 14가지 행 수, 총 5,025,920개 값 중 **10개**가 달랐다. 모두 27,104행 입력에서 관찰했다. 수치 허용오차 안의 결과도 원본과 비트가 다를 수 있다. 일반 RMSNorm은 이 모델의 비트 일치를 보장하는 API가 아니다.

[새 함수](../reports/qwen4-gb10/gb10-01/community-rs/new.json)는 같은 입력에서 차이가 0개였다. [별도 실험의 Rust 함수](../experiments/krew-oxide-gated/src/lib.rs)를 같은 `cuda_module`에 넣어 한 바이너리에서 기존 진입점과 함께 빌드했다. 제곱합 순서와 BF16 반올림 위치를 고정한다. 시작 시 65,536가지 BF16 게이트 코드의 FP32 시그모이드 표를 한 번 만들고 확인한다. 추론 중에는 기준식을 호출하지 않는다. 경계값 655,360개, 잘못된 호출 23건과 14가지 크기의 CUDA 그래프 재생도 검사했다.

## 40층 Qwen4-35B-A3B에 연결하기

[전체 모델 기록](../reports/qwen4-gb10/gb10-01/community-rs/model.json)은 PyTorch 2.14.1+cu130과 kernels 0.19.1을 사용했다. [원래 Transformers 실행](../reports/qwen4-gb10/gb10-01/hf-mapping.json)을 다시 확인하고, 임시 Hub 캐시에서 `LayerRepository`와 `kernelize(..., use_fallback=False)`로 `RMSNormGatedGB10`을 선택했다. 다른 레이어는 원래 Transformers 구현을 유지했다.

| 선택 방법 | 새 함수 실행 | BF16 게이트 출력 | FP32 원시 로짓 | 생성 ID |
| --- | ---: | ---: | ---: | ---: |
| 로컬 `v1` | 960 | 4,177,920 | 7,946,240 | 32 |
| 로컬 리비전 | 960 | 4,177,920 | 7,946,240 | 32 |

두 조건은 같은 합성 프롬프트를 사용한다. 각 조건에서 모든 항목과 생성 점수, 캐시의 SHA-256이 원본과 일치했다. 초기화 함수를 추론 중에 실행하면 실패하도록 설정하고 실제 Rust 함수의 호출도 셌다. 리비전 값은 로컬 `metadata.json`의 SHA-256 앞 40자다. 원격 커밋 번호로 사용할 수 없다. 이 검사는 호환성과 정확성을 다룬다. [별도 패키지에서 측정한 처리량](../reports/qwen4-gb10/oxide-gated.md)은 이 빌드의 측정값으로 인용할 수 없다.

## 재현

[빌드 환경](../experiments/krew-oxide-gated/README.md#필요한-빌드-환경)에서 빌더, `kernel-tool`, CUDA Oxide 백엔드를 준비한다. 같은 문서의 CUDA·Rust 환경 변수를 설정하고 실험 디렉터리에서 실행한다. `COMMUNITY`는 검토한 커뮤니티 소스의 로컬 Git 저장소다. `RUN`은 아직 존재하지 않는 절대 경로다. 준비 코드는 고정한 커밋에서 추적된 파일만 읽고 [빌더 설정](hf-rust-language.md)을 두 조건에 똑같이 옮긴다. 타깃은 SM 12.1 하나다.

```bash
set -euo pipefail
mkdir "$RUN"
export SRCG="$PWD"
export LD_LIBRARY_PATH="$CUDA_HOME/nvvm/lib64:$CUDA_HOME/lib64:$(rustc --print sysroot)/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -BES community.py "$COMMUNITY" "$RUN/old" --base
python -BES community.py "$COMMUNITY" "$RUN/new"
for build in "$RUN/old" "$RUN/new"; do (
    cd "$build"
    CARGO_NET_OFFLINE=false cargo fetch --locked
    "$KERNEL_BUILDER" create-pyproject .
    export RUSTC_WRAPPER="$SRCG/rustc-remap.sh"
    export CXXFLAGS="-ffile-prefix-map=$HOME=/build/home" LDFLAGS="-Wl,-s"
    export CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=2
    cmake -B _obj -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_ALL_SUPPORTED_ARCHS=ON \
      -DCMAKE_SKIP_RPATH=ON -DPython_EXECUTABLE="$(command -v python)" \
      -DGPU_LANG=CUDA -DCUDA_OXIDE_BACKEND="$CUDA_OXIDE_BACKEND"
    cmake --build _obj --parallel 2 --target local_install
    "$KERNEL_TOOL" hash .
    "$KERNEL_TOOL" check-builds .
); done
```

[측정 환경](../experiments/krew-oxide-gated/README.md#단독-연산과-전체-모델)에서 `PY`, `PACKAGES`, `CKPT`를 설정한다. 기존 테스트는 모델 환경에 `pytest`가 필요하다. 두 빌드가 같은 모듈 ID를 가지므로 **매번 새 Python 프로세스**를 쓴다. 먼저 파일과 라이브러리를 검토한다. 스크립트는 캐시를 분리하고 검토한 패키지 하나만 허용한다.

```bash
export HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
for kind in old new; do
    "$PY" -IB community_probe.py tests "$RUN/$kind" --packages "$PACKAGES"
    "$PY" -IB community_probe.py operator "$RUN/$kind" --packages "$PACKAGES" --out "$RUN/$kind.json"
done
"$PY" -IB community_probe.py model "$RUN/new" --packages "$PACKAGES" --model "$CKPT" --out "$RUN/model.json"
python -BES community_audit.py "$RUN" --git
```

저장소의 기록만 점검하려면 `python -BES community_audit.py`와 `python -BES test_community.py`를 실행한다. `--git`은 실측 당시의 소스와 대조하며 전체 이력이 필요하다. 해시는 실측 파일의 동일성 검사에 사용한다.

## 기여 범위

- [빌더와 바인딩 갱신 논의](https://github.com/huggingface/kernels-community-rs/pull/8)와 [빌더 언어 변경](https://github.com/huggingface/kernels/pull/1033)을 먼저 확인한다. 이 실험은 커뮤니티 프로젝트의 Cargo 잠금 파일을 유지한다.
- 추가 함수는 추론 전용이며 BF16, 너비 128, 시그모이드, 지정한 GB10 환경에 한정한다. 기존 일반 연산의 학습·역전파 경로에 개입하지 않는다. 다른 장치와 PyTorch 빌드에서는 비트 일치를 다시 검사해야 한다.
- 커뮤니티 원본의 BSD-2-Clause 메타데이터와 실험 코드의 Apache-2.0 표기를 별도로 보존한다. 이 스크립트로 만든 임시 사본은 재배포용이 아니다. 기여 전에 라이선스·저작권 표기, 배포 이름과 지원 범위를 합의해야 한다. 원본 소스나 바이너리를 이 저장소에 묶지 않았고 외부 저장소에 제출하거나 업로드하지 않았다.
