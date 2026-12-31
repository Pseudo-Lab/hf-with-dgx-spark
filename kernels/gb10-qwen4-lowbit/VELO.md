# veloGB10에서 같은 정수 입력을 재생하기

[실행기](velo_probe.py) · [측정 환경](compare_velo.sh) · [검사기](velo_score.py) · [고정 파일 목록](fixtures/velo.json) · [파일 용량 산정](velo_payload.py)

실험용 GB10 한 대에서 한 번에 한 엔진만 사용한다. 모델 파일, 답변, 로그와 컨테이너 임시 캐시는 작업 트리 밖에 둔다. GPU 사용이 가능한 ARM64 Docker, [기존 Python 환경](README.md)과 [공개 벤치마크 두 파일](STREAM.md)이 필요하다. 아래에서 `NV_WORK`에는 `gpuwerk-bench.txt`와 `bench_quick.py.txt`가 있다. `CKPT`는 지정한 원본 Qwen4-35B-A3B 스냅샷이다.

## 파일 준비

[공식 배포본 v0.8.6](https://github.com/sf-stav/veloGB10/releases/tag/v0.8.6)에서 GB10용 파일 하나를 받는다. 압축 파일과 실행 파일을 각각 SHA-256으로 확인한다. 자체 소스 빌드와는 수치를 합치지 않는다.

```bash
set -eu
umask 077
export VELOCITY_WORK="$NV_WORK/velo"
mkdir -p "$VELOCITY_WORK"
archive=velogb10-v0.8.6-gb10-sm121.tar.gz
(
    cd "$VELOCITY_WORK"
    curl -fL --retry 3 "https://github.com/sf-stav/veloGB10/releases/download/v0.8.6/$archive" -o "$archive"
    echo "7f5ee83e1235256a460ae280fe4e332d887bb431ef91f003a02da2346ef8077e  $archive" | sha256sum -c -
    tar -xzf "$archive" velogb10/gb10_inference
    echo 'a43412abc07707e94e9d6830fa52fa0a955db8b9bff289625c400401b8141f71  velogb10/gb10_inference' | sha256sum -c -
)
```

공개 가중치는 [Qwen BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8), [VeloQ1-3.35](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ1-3.35bpw/tree/c35810c81c36c8658f866e549a5edd89aeb95476), [VeloQ1-2.26](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw/tree/1141744448979d972d2bb8de22a61e45884641d9)와 [DWarp-v2 NVFP4](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4/tree/0bbd8044c0b10c7120feaacda4921dde04cdf2cb)다. [BF16 초안](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2/tree/b6ad31de02739d8923f8011900e7b1da6cf83258)은 별도 연구용이다. 전체 목록을 처음 받으면 약 174GB다. 캐시와 `mounts`는 같은 파일 시스템에 둔다. 로컬 Hugging Face 캐시 파일에 하드 링크를 만들기 때문에 링크를 수정하면 캐시도 바뀐다. 실행 시에는 읽기 전용으로 연결한다.

```bash
HF_HUB_OFFLINE=0 python velo_payload.py --mounts "$VELOCITY_WORK/mounts" --stage \
    original VeloQ1-3.35bpw VeloQ1-2.26bpw DotH-DWarp-v2-NVFP4 DotH-DWarp-v2
python velo_payload.py --mounts "$VELOCITY_WORK/mounts"
python engines.py prepare --root "$CKPT" --public-suite "$NV_WORK/gpuwerk-bench.txt" \
    --quick "$NV_WORK/bench_quick.py.txt" --out "$VELOCITY_WORK/input.json"
docker pull vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286
```

## 실행과 결과 검사

컨테이너는 Python과 CUDA 런타임을 제공한다. 서빙은 veloGB10 바이너리로만 한다. 네트워크가 분리된 컨테이너 안에서 루프백으로 요청하며 실제 계정이나 토큰을 전달하지 않는다. `--smoke`는 연결과 입력 형식 확인용이다. 검사기는 예비 결과를 성능 보고에 사용할 수 없게 한다.

```bash
export HF_HUB_OFFLINE=1
bash compare_velo.sh bf16 --smoke
for name in bf16 bf16-mtp bf16-warp v335-warp v226-warp
do
    bash compare_velo.sh "$name"
done
python velo_score.py --folder "$VELOCITY_WORK/graded" --write --regrade \
    "$CKPT" "$NV_WORK/gpuwerk-bench.txt" "$NV_WORK/bench_quick.py.txt" "$VELOCITY_WORK/out"
python velo_score.py --folder "$VELOCITY_WORK/graded"
```

- `velo_score.py`를 인수 없이 실행하면 공개된 레코드에서 입력 해시, 설정, 길이와 시간, 동일 프롬프트끼리 짝지은 정답 변화를 다시 계산한다. 채점 자체를 반복할 때만 비공개 응답과 `--regrade`가 필요하다. `velo_payload.py`도 인수가 없으면 이미 기록한 텐서 길이와 파일 목록으로 용량을 다시 계산한다.
- [실행기 소스](https://github.com/sf-stav/veloGB10/blob/03c7d030119dffcb814a1f9d6a3dd51b496e1905/src/server/completions.rs)는 스트리밍 응답에서 토큰 하나를 문자열 하나로 변환하고 특수 토큰을 숨긴다. UTF-8 문자를 나눠 담은 토큰들이 같은 대체문자로 보일 수 있다. 속도 측정 시 조각 수와 서버가 신고한 토큰 수가 같은지 확인한다. 출력 접두부 비교는 고정 길이 두 입력에서 원본도 같은 방식으로 한 토큰씩 디코딩한다. 일치해도 ID나 로짓 일치를 뜻하지 않는다.
- 고정 길이의 두 입력에는 스트리밍을 끄고 한 번씩 더 요청한다. 각 답변을 한 번에 디코딩한 원본 문자열과 비교해 해시, 같은 접두어의 문자 수, 대체 문자 U+FFFD 개수를 기록한다. 이 요청은 속도 계산에서 뺀다.
- 원본 파일을 쓰는 세 조건은 `--dense-dtype bf16 --kv-cache bf16 --ple-offload ssd`로 고정한다. `[pf8-on]` 로그는 [가중치 형식과 길이를 확인하기 전](https://github.com/sf-stav/veloGB10/blob/03c7d030119dffcb814a1f9d6a3dd51b496e1905/src/gpu/gemm_prefill.rs#L432-L440)에 찍히므로 로그만으로 FP8 실행으로 분류하지 않는다. 원본을 읽는 것과 모든 연산의 출력이 같은 것은 따로 검증한다.
- 한국어 문항과 JSON은 끝까지 받은 응답 문자열 하나를 채점한다. 첫 토큰 ID를 추정하거나 텍스트를 재토큰화하지 않는다. `stop`이 있어야 완결된 JSON으로 인정한다.
- 텍스트 가중치 수는 55,518,065,792개다. 40개 층의 전문가 파일, PLE 바이너리, 압축 테이블과 나머지 텍스트 텐서의 바이트를 센다. VeloQ1 파일 내부의 헤더와 정렬 여유가 포함된다. 토크나이저, MTP, 비전, 정수 버퍼, 별도 초안은 이 평균에서 뺀다. 전체 폴더 바이트는 별도다. 파일 크기로 실행 중 메모리 할당량을 추정하지 않는다.
- [다섯 설정의 전체 결과](../../reports/qwen4-gb10/community.md#velogb10의-초안과-출력-문자열)에서 `vs_velo_bf16`은 초안을 끈 veloGB10 BF16과 비교한다. `same`은 공개 요청의 문자열 조각 배열 또는 채점 요청의 완성 문자열이 일치한 개수다. `same_stop_length`는 여기에 종료 사유와 서버의 출력 길이까지 일치해야 센다.
