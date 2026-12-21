# 동료 PR 세 건을 CPU에서 다시 확인하기

이 디렉터리의 검사는 [Hugging Face 기여 계획](../hf-contribution-strategy.md)을 검토할 때 쓸 수 있다. 리뷰 당시 커밋의 코드 또는 결과 파일을 별도 디렉터리에서 읽는다. 모델 가중치 다운로드와 GPU 시간 측정은 없다.

## 실행

각 PR에서 실행할 코드를 검토한 뒤 **서로 다른 체크아웃**을 준비한다. 아래 명령은 이 문서가 있는 프로젝트의 저장소 루트에서 실행한다. 가져온 PR 이력에 리뷰 대상 커밋이 있는지 확인한다. `git archive`에 지정한 디렉터리만 임시 위치에 푼다. 현재 브랜치나 다른 사람의 브랜치를 바꾸지 않는다.

```bash
work=$(mktemp -d)
repo=https://github.com/Pseudo-Lab/hf-with-dgx-spark.git
extract_review() {
    git fetch --no-tags "$repo" "refs/pull/$1/head" &&
    git merge-base --is-ancestor "$2" FETCH_HEAD &&
    mkdir "$work/pr$1" &&
    git archive -o "$work/pr$1.tar" "$2" "$3" &&
    tar -xf "$work/pr$1.tar" -C "$work/pr$1"
}
extract_review 2 b28c58ba30e6a7b81a3c35285bcffcef0f809566 kernels/flash-attn4-gb10
extract_review 4 113b4833cfb268a48c461ef745969d67264b7b9b kernels/gb10-qwen-image-vae/torch-ext/qwen_image_vae
extract_review 5 bbfe91bf3b2b8dfcdbe8455543154d164f87832d reports/qwen35-gdn-gb10
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
```

검증 환경은 Linux AArch64, Python 3.12, PyTorch 2.14.1+cu130이다. VAE를 불러올 때 Diffusers 0.39.0, Transformers 5.27.1, Triton 3.8.0을 사용했다. PR #5는 Python 표준 라이브러리만 사용한다. 체크아웃의 소스가 실제로 실행되는 #2, #4는 검토한 버전에서 아래와 같이 **실패해야 문제가 재현된 것**이다. 임포트 실패나 다른 예외는 재현으로 보지 않는다.

### [#2 FlashAttention 4](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/2#pullrequestreview-6435988341)

```bash
python3 -IB docs/team-review/replay_check.py "$work/pr2"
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
python3 -IB docs/team-review/tiling_check.py "$work/pr4"
```

원본을 먼저 타일링 모드로 바꿔 두고 [일부 업샘플러만 교체](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/113b4833cfb268a48c461ef745969d67264b7b9b/kernels/gb10-qwen-image-vae/README.md#replacing-individual-modules)한 뒤 래퍼에서 타일링을 끈다. 같은 잠재값을 원본과 래퍼에 넣어 결과를 직접 비교한다.

- 시드 42의 작은 무작위 CPU FP32 모델에서 `tiled_decode`가 한 번 호출됐다. 3,840개 값이 모두 달랐다. 플래그를 맞춘 후에는 완전히 일치했다. 마지막에 `Partial replacement still uses the old tiling policy` 오류가 난다.
- 별도 사본에서 실행 직전 두 플래그를 동기화하자 타일 호출과 다른 값 모두 0개였다. 무작위 초기화에 따른 오차 크기를 성공 조건에 쓰지 않는다. 기본 단일 프레임 커널과 실제 이미지 품질은 이 검사의 범위 밖이다.

### [#5 Qwen3.5 GDN](https://github.com/Pseudo-Lab/hf-with-dgx-spark/pull/5#pullrequestreview-6435946157)

```bash
python3 -BES docs/team-review/prefill_check.py "$work/pr5"
```

[시간 원자료](https://github.com/Pseudo-Lab/hf-with-dgx-spark/blob/bbfe91bf3b2b8dfcdbe8455543154d164f87832d/reports/qwen35-gdn-gb10/timings.csv)의 실행 순서, 경로와 리비전, 길이별 5회 반복을 확인한다. 각각의 중앙값을 계산한 뒤 같은 경로의 두 중앙값을 평균한다. 512·2,048·8,192토큰에서 **12.0%, 14.5%, 16.5%** 단축으로 표와 일치했다. 별도 사본에서 첫 단축률을 12.1%로 바꾸면 거부한다.

저장된 6건에서 첫 후보와 상위 20개 집합은 같아도 로짓은 서로 달랐다. 이 CSV만으로 생성 전체의 비트 동등성, 캐시 정확성, 장치 동기화 여부를 판정할 수 없다. 다음 단계는 수정된 환경과 두 번째 Spark에서의 교차 재측정이다.
