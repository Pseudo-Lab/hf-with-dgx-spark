# 동료 PR 세 건의 검토와 수정 후 검증

이 디렉터리의 검사는 [Hugging Face 기여 계획](../hf-contribution-strategy.md)을 검토할 때 쓸 수 있다. 리뷰 당시 커밋의 코드 또는 결과 파일을 별도 디렉터리에서 읽는다. 아래의 첫 검사는 모델 가중치나 GPU 없이 실행한다. 이후 [수정본에서 같은 검사](#수정-후-같은-검사로-확인한-결과)와 [GB10 추가 검증](#gb10에서-독립적으로-확인한-범위)을 진행했다. [FA4의 배포 파일 대조](#flashattention-4-배포본을-직접-대조하기)도 따로 재현할 수 있다.

**이미 수집한 팀 검증 결과만 확인하려면** 저장소 루트에서 `python3 -BES reports/qwen4-gb10/verify.py --focus team`을 실행한다. 외부 저장소를 내려받거나 GPU를 쓰지 않는다. 아래의 PR별 재현에는 지정한 커밋이 필요하다.

## 최초 리뷰의 CPU 검사

각 PR에서 실행할 코드를 검토한 뒤 **서로 다른 체크아웃**을 준비한다. 아래 명령은 이 문서가 있는 프로젝트의 저장소 루트에서 실행한다. 가져온 PR 이력에 리뷰 대상 커밋이 있는지 확인한다. `git archive`에 지정한 디렉터리만 임시 위치에 푼다. 현재 브랜치나 다른 사람의 브랜치를 바꾸지 않는다.

```bash
work=$(mktemp -d)
repo=https://github.com/Pseudo-Lab/hf-with-dgx-spark.git
extract_review() {
    git fetch --no-tags "$repo" "refs/pull/$1/head" &&
    git merge-base --is-ancestor "$2" FETCH_HEAD &&
    mkdir "$work/pr$1" &&
    git archive -o "$work/pr$1.tar" "$2" "${@:3}" &&
    tar -xf "$work/pr$1.tar" -C "$work/pr$1"
}
extract_review 2 b28c58ba30e6a7b81a3c35285bcffcef0f809566 kernels/flash-attn4-gb10
extract_review 4 113b4833cfb268a48c461ef745969d67264b7b9b kernels/gb10-qwen-image-vae/torch-ext/qwen_image_vae
extract_review 5 bbfe91bf3b2b8dfcdbe8455543154d164f87832d reports/qwen35-gdn-gb10 kernels/qwen35-gdn-gb10
```

검증 환경은 Linux AArch64, Python 3.12, PyTorch 2.14.1+cu130이다. VAE를 불러올 때 Diffusers 0.39.0, Transformers 5.27.1, Triton 3.8.0을 사용했다. PR #5는 Python 표준 라이브러리만 사용한다. 체크아웃의 소스가 실제로 실행되는 #2, #4는 검토한 버전에서 아래와 같이 **실패해야 문제가 재현된 것**이다. 임포트 실패나 다른 예외는 재현으로 보지 않는다.

### [#2 FlashAttention 4](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/2#pullrequestreview-6435988341)

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python3 -IB docs/team-review/replay_check.py "$work/pr2"
```

[측정 함수](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/b28c58ba30e6a7b81a3c35285bcffcef0f809566/kernels/flash-attn4-gb10/sweep.py#L173-L254)에 CPU 텐서와 가짜 CUDA 그래프를 제공한다. 기준과 캡처 전 출력은 전부 1이다. 수치 대조는 원래 함수를 호출하고, 시계와 장치 호출만 모의 처리한다.

| 재생 직후 값 | 기록된 상태 | 실제 상대 L2 |
|---|---|---:|
| 1 | `ok` | 0 |
| **0** | **`ok`, 기록 L2는 0** | **1** |
| NaN | `error` | 정의되지 않음 |

마지막에 `A wrong but finite replay escaped validation` 오류가 난다. 별도 사본에서 재생 직후 시간 측정 전에 출력 상대 L2를 다시 검사하자 0도 거부되고 회귀 검사가 통과했다. 공개된 GPU 커널이 0을 반환했다는 관측은 없다.

### [#4 Qwen-Image VAE](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/4#pullrequestreview-6436011494)

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python3 -IB docs/team-review/tiling_check.py "$work/pr4"
```

원본을 먼저 타일링 모드로 바꿔 두고 [일부 업샘플러만 교체](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/113b4833cfb268a48c461ef745969d67264b7b9b/kernels/gb10-qwen-image-vae/README.md#replacing-individual-modules)한 뒤 래퍼에서 타일링을 끈다. 같은 잠재값을 원본과 래퍼에 넣어 결과를 직접 비교한다.

- 시드 42의 작은 무작위 CPU FP32 모델에서 `tiled_decode`가 한 번 호출됐다. 3,840개 값이 모두 달랐다. 플래그를 맞춘 후에는 완전히 일치했다. 마지막에 `Partial replacement still uses the old tiling policy` 오류가 난다.
- 별도 사본에서 실행 직전 두 플래그를 동기화하자 타일 호출과 다른 값 모두 0개였다. 무작위 초기화에 따른 오차 크기를 성공 조건에 쓰지 않는다. 기본 단일 프레임 커널과 실제 이미지 품질은 이 검사의 범위 밖이다.

### [#5 Qwen3.5 GDN](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/5#pullrequestreview-6435946157)

```bash
python3 -BES docs/team-review/prefill_check.py "$work/pr5"
```

[시간 원자료](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/bbfe91bf3b2b8dfcdbe8455543154d164f87832d/reports/qwen35-gdn-gb10/timings.csv)의 실행 순서, 경로와 리비전, 길이별 5회 반복을 확인한다. 각각의 중앙값을 계산한 뒤 같은 경로의 두 중앙값을 평균한다. 512·2,048·8,192토큰에서 **12.0%, 14.5%, 16.5%** 단축으로 표와 일치했다. 별도 사본에서 첫 단축률을 12.1%로 바꾸면 거부한다.

저장된 6건에서 첫 후보와 상위 20개 집합은 같아도 로짓은 서로 달랐다. 이 CSV만으로 생성 전체의 비트 동등성, 캐시 정확성, 장치 동기화 여부를 판정할 수 없다.

캐시 수정 후에 [AutoTrust Decider Mini 9B를 별도 환경에서 다시 측정](gdn/README.md)했다. Atlas가 걸린 시간에서 FLA가 걸린 시간을 빼고 Atlas 시간으로 나눴다. 프리필은 512·2,048·8,192토큰 순서로 +16.58%·+17.25%·+17.20%, 고정한 후속 16단계는 +2.80%였다. 각 프로세스에서 준비 실행을 마친 뒤 별도 추적으로 Atlas `_gdn_run` 또는 FLA의 프리필·후속 토큰 함수가 24개 GDN 층에서 호출됐는지 확인했다. 두 구현의 마지막 위치 로짓 전체가 같은 경우는 0/28건, 첫 후보는 26/28건이었다. 실제 판정 헤드에서 두 경로의 선택이 다른 경우는 두 쌍에서 각 0건이었다. 기존 PR의 시간 집계나 독립 장비의 재현과 구분한다.

### #5에서 제안한 두 변경을 CPU로 확인하기

[검토용 패치](prefill.diff)는 `bbfe91b`의 `time_gdn_prefill.py`에만 적용된다. [실행 검사](check_prefill_patch.py)는 대상 소스와 측정 CSV가 리뷰 당시와 일치하는지 확인한 뒤 임시 복사본에만 적용한다. 동료 브랜치에는 변경을 남기지 않는다.

```bash
python3 -BES docs/team-review/check_prefill_patch.py "$work/pr5"
```

- CUDA를 흉내 낸 객체로 모델이 `cuda:1`에 있을 때를 시험했다. 기존에는 측정 전후 30번 모두 장치 인자 없이 동기화했다. 패치는 30번 모두 모델 장치를 지정했다. CPU 경로에는 동기화가 없었다. **두 GPU에서 실측한 결과는 아니다.**
- PR의 원시 시간 60개를 나노초 단위 정수로 반올림해 모의 시계에 넣었다. `--jsonl 새파일 --run-order 1`처럼 순서를 넘기면 60개를 손실 없이 다시 읽을 수 있었다. 512토큰에서 Atlas 두 실행의 중앙값 평균은 219.57ms다. 화면에 표시된 소수 첫째 자리로만 계산하면 219.60ms가 된다.
- 원래 표시와 예열 횟수는 유지한다. 출력 파일을 덮어쓰지 않는다. JSONL의 `without_atlas`는 실행 옵션이다. 실제로 사용한 커널과 리비전은 별도 추적이 필요하다.

## 수정 후 같은 검사로 확인한 결과

아래는 첫 리뷰 이후 올라온 커밋이다. 기존 코드와 같은 입력을 넣었을 때 두 검사 모두 정상 종료했다. 위의 `extract_review` 함수가 정의된 셸에서 별도 폴더로 꺼내 실행할 수 있다.

```bash
work=$(mktemp -d)
extract_review 2 1a1801b269798b5cee7ca25a6a3f34ef3f8941fc kernels/flash-attn4-gb10
extract_review 4 a6cd9382c65ce1d24e5c6f3b8efb57243a02a078 kernels/gb10-qwen-image-vae
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python3 -IB docs/team-review/replay_check.py "$work/pr2"
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python3 -IB docs/team-review/tiling_check.py "$work/pr4"
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python3 -IB -m unittest discover -s "$work/pr2/kernels/flash-attn4-gb10/tests" -v
```

| 수정 | 원래 증상 | 같은 입력을 넣은 결과 |
|---|---|---|
| [#2 · 그래프 출력 검증](https://github.com/Pseudo-Lab/hf-with-dgx-spark/commit/1a1801b269798b5cee7ca25a6a3f34ef3f8941fc) | 유한한 오답인 0을 통과시켰다. | 1만 통과했고 0과 NaN을 거부했다. 추가 단위 검사 6건도 통과했다. |
| [#4 · 부분 교체 플래그](https://github.com/Pseudo-Lab/hf-with-dgx-spark/commit/a6cd9382c65ce1d24e5c6f3b8efb57243a02a078) | 타일링을 꺼도 타일 경로를 호출했다. | 타일 호출 0회, 다른 값 0/3,840개였다. 빌드한 패키지의 `test_adapter.py`도 통과했다. |

#2의 `run.py`에서 `--dry-run`은 80개 명령을 출력했다. `--allow-unsafe-asymmetric`를 같이 주면 12개 입력 × 시드 5개 × 모드 4개의 격리 명령이 추가돼 총 320개였다. 이 240개는 계획만 확인했다. 이전에 CUDA 오류가 났던 입력은 실행하지 않았다.

## GB10에서 독립적으로 확인한 범위

원래 리뷰와 후속 리뷰 모두 같은 프로젝트 PR에 남겼다. 첫 리뷰의 네 기술 항목을 같은 사례로 검사했다. #2의 [Hub 링크 수정](https://github.com/Pseudo-Lab/hf-with-dgx-spark/commit/853ff269854d1269a5dc3bdc483013d27375287b)까지 확인해 두 PR에서 다섯 건을 해결 처리했다. 앞서 실행한 단일 입력 검사와 [16조건의 추가 비트 대조 및 시간 측정](flash/README.md)을 구분한다. 원 작성자의 전체 성능표를 재측정하지 않았다. 16조건에서 타일 높이를 바꿨을 때, 두 호출 방식의 출력과 LSE가 다섯 시드 모두 HF와 일치한 경우는 16건이었다. 이 중 두 실행 순서에서 모두 빨랐던 조건은 16건이었다. [후속 44조건](flash/README.md#원본-36조건의-결과와-컴파일-실패-8조건)에서 원본의 컴파일 실패는 8건이었다. 실행된 36건 중 비트 일치는 36건, 두 순서의 속도 기준까지 통과한 경우는 27건이었다.

### [#2의 입력 한 건과 8개 구현](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/2#pullrequestreview-6437203361)

[수정된 실행법](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/1a1801b269798b5cee7ca25a6a3f34ef3f8941fc/kernels/flash-attn4-gb10/README.md#dgx-spark-환경)에 맞춰 커널과 Dao의 CuTe 구현을 준비했다. 위의 `work`에 수정본을 꺼낸 후 FA4 의존성이 설치된 환경에서 아래 명령을 실행한다. Hub 캐시가 비어 있다면 최초 다운로드에 네트워크가 필요하다.

```bash
(
    cd "$work/pr2/kernels/flash-attn4-gb10" || exit 1
    python3 -B sweep.py --manifest inputs/sweep.json --mode eager --split discovery \
        --seed 6611 --case-id b8cb1872ce32a5bf --correctness-only --output runs/one.json
)
```

- Linux AArch64, Python 3.12, PyTorch 2.14.1+cu130, Kernels 0.19.1, CUTLASS DSL 4.8.1, quack-kernels 0.6.5, torch-c-dlpack-ext 0.1.5를 사용했다. 원 실험과 PyTorch·CUDA 버전이 다르고 [자동 선택에서 제외된 0.1.15.post0](https://pypi.org/project/apache-tvm-ffi/0.1.15.post0/) 대신 `apache-tvm-ffi==0.1.16`을 사용했다. [HF 빌드](https://huggingface.co/kernels/kernels-community/flash-attn4/tree/58c4304249110a304016ad2507259f9e63a3e752)와 [Dao 소스](https://github.com/Dao-AILab/flash-attention/tree/a135446e42dc6af8c8e9047d55ec7632dc09dfe9/flash_attn/cute)는 고정했다.
- [실행 결과](flash-gb10.json)에서 로컬 파일 경로 두 곳만 저장소 상대 경로로 바꿨다. BF16, 배치 1, Q 64, KV 4,096, 헤드 8, D = Dv = 64에서 고정 타일 6개와 HF·Dao 두 공개 구현이 모두 통과했다. 첫 그래프 재생의 마지막 출력과 FP64 표본 사이 상대 L2는 0.002289~0.002304였다. 8개 모두 `output_relative_l2`가 재생 오차와 일치했다. `us`는 모두 빈 목록이다.
- [작성자의 더 넓은 확인](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/1a1801b269798b5cee7ca25a6a3f34ef3f8941fc/reports/flash-attn4-gb10/methods.md#수정한-스크립트의-정확도-검사)은 입력 662개와 네 실행 모드를 다뤘다. 모드별 4,218건 통과, 한도 초과 800건, 컴파일 실패 113건이다. 이 숫자에 위의 독립 실행을 더하지 않는다. FP64 표본 검사는 전체 출력의 비트 일치를 보증하지 않는다.

### [#4의 패키지 회귀 검사](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/4#pullrequestreview-6437203970)

[패키지 빌드](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/a6cd9382c65ce1d24e5c6f3b8efb57243a02a078/kernels/gb10-qwen-image-vae/README.md#build-and-run)에는 kernel-builder 0.19.1, 실행에는 Kernels 0.19.1과 위 CPU 검증 환경을 사용했다. GPU가 할당된 환경에서 실행한다.

```bash
(
    cd "$work/pr4/kernels/gb10-qwen-image-vae" || exit 1
    bash build.sh && python3 -IB -m unittest discover -s tests -v
)
```

GB10(SM121)에서 `test_adapter.py`와 `test_images.py` 두 검사 모두 건너뛴 항목 없이 통과했다. 타일링과 슬라이싱을 바꾸는 부분 교체 경로를 확인했다. 기본 단일 프레임 경로는 BF16·FP16 각각에서 원본과 FP32 기준을 함께 사용해 인코더 사후분포와 고정 잠재값의 디코더 출력을 대조했다. 무작위 소형 VAE 한 개로 한정되므로 사전학습 모델의 화질이나 속도를 평가하는 자료로 쓸 수 없다.

[실제 체크포인트에서 패키지를 다시 검사한 결과](vae/README.md)도 추가했다. 같은 정밀도의 원본과 반복 실행을 구분하고 FP32 오차, 지원 범위를 벗어나면 원본으로 돌아가는지, 구간별 실행 시간을 기록했다. [사진 세 장의 복원 결과](vae/README.md#실제-사진을-인코딩하고-복원했을-때)에서 인코더와 디코더를 함께 교체한 여섯 조건의 PSNR 변화는 −0.006~+0.017dB였다.

## FlashAttention 4 배포본을 직접 대조하기

HF Hub에는 같은 이름으로 [커널](https://huggingface.co/kernels/kernels-community/flash-attn4)과 [이전 모델 저장소](https://huggingface.co/kernels-community/flash-attn4)가 공존한다. #2의 `58c4304`는 커널 저장소에 있다. [작성자가 이 경로를 반영한 한 줄 수정](https://github.com/Pseudo-Lab/hf-with-dgx-spark/commit/853ff269854d1269a5dc3bdc483013d27375287b)도 확인해 해당 리뷰를 해결 처리했다. 비교할 때 `main`이나 태그가 가리키는 대상을 추측하지 말고 실제 `build/torch-cuda/metadata.json`에서 `version`을 읽는다.

| 기준 | 배포 리비전 | metadata의 version | 원본 두 파일과 SHA-256 대조 |
|---|---|---:|---|
| #2의 측정본 | [58c4304](https://huggingface.co/kernels/kernels-community/flash-attn4/blob/58c4304249110a304016ad2507259f9e63a3e752/build/torch-cuda/metadata.json) | 2 | 기준 |
| 확인한 v2 | [5b43f33](https://huggingface.co/kernels/kernels-community/flash-attn4/blob/5b43f33de6ddb7eb8f9da0fdbb451ded39420379/build/torch-cuda/metadata.json) | 2 | 둘 다 일치 |
| 확인한 main | [28e1e06](https://huggingface.co/kernels/kernels-community/flash-attn4/blob/28e1e06bff5a62f62d569cfc3a1045b2cb68fcff/build/torch-cuda/metadata.json) | 1 | 둘 다 일치 |

```bash
python3 -BES docs/team-review/check_flash_hub.py
```

표의 각 배포본에서 메타데이터와 `interface.py`, `flash_fwd.py`를 읽는다. 공개 URL 9개를 사용한다. 파이썬 표준 라이브러리만 필요하고 내려받은 코드를 실행하지 않는다. 로컬로 저장한 경우 `--offline 디렉터리`를 붙이고 그 아래에 `<40자리 리비전>/<파일명>`으로 세 파일씩 둔다.

대조한 두 파일의 바이트는 #2가 근거로 삼은 [HF GitHub 소스](https://github.com/huggingface/kernels-community/tree/4003e9fbc75c7c769d32ba85c3d3c3c677159ea3/flash-attn4/torch-ext/flash_attn4)와도 같다. 두 v2의 메타데이터에 담긴 파일별 해시 62개 중 60개가 같고 `_ops.py`와 `symbols.json`만 달랐다. 이 비교로 타일 선택과 출력 메모리 처리 코드의 동기화 여부를 판단할 수 있다. 전체 패키지 동작과 성능까지 일치한다고 볼 수는 없다.
