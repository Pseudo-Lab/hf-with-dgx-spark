# 한 대의 GB10에서 외부 Qwen 4 구현과 비교하기

[패키지 설명](README.md)에 따라 세 커널을 빌드하고 `CKPT`, `raw`, `private`와 원본 대조군을 준비하세요. 셸 명령은 이 폴더에서 실행합니다. 두 번째와 세 번째 장비의 기록은 각각 `gb10-02`, `gb10-03` 아래에 둡니다. 모델 파일, 초안 가중치, 토큰화한 평가 입력과 서버 로그는 개인 폴더에만 둡니다.

## 입력과 시간 구간

1. [짧은 질문과 코드](../gb10-rmsnorm-gated/benchmark_model.py)는 생각 모드를 끄고 정수 ID 49개와 847개를 직접 넣습니다. 요청을 한 번에 하나씩 보냅니다. 매번 새 문맥으로 128토큰을 생성합니다. 모델별로 한 라운드를 예열하고 두 입력의 측정 순서를 바꿔 가며 세 번씩 잽니다.
2. [KMMLU와 JSON](../gb10-rmsnorm-gated/quality.py)은 각각 32토큰과 48토큰을 한도로 두고 EOS에서 멈춥니다. 첫 한 글자, [첫 줄에 제시된 선택지](grading.py), 마지막까지 완결된 JSON의 정답 수를 구분합니다. 결과 파일에는 생성 ID가 남습니다.
3. [GPUwerk의 벤치마크](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/bench.py.txt)는 다른 조건입니다. 기본 생각 모드로 코드 4개, 산문 4개, JSON 2개와 추론 2개를 두 라운드 돌립니다. 원문에서 질문만 읽고 고정한 요청 식별자를 붙입니다. [입력 준비 코드](public_suite.py)가 다운로드의 SHA-256을 대조하고 `PROMPTS` 리터럴만 읽습니다. 각 변형의 입력 ID 해시도 대조합니다. 외부에서 보고한 속도에는 다른 실행 옵션이나 식별자가 들어갈 수 있습니다.
4. 디코딩은 첫 토큰 이후의 `(N−1) / 초`입니다. llama.cpp 고정 길이에서는 서버 내부 시간을, 공개 문항에서는 추론 내용까지 포함한 첫 텍스트 조각부터 마지막 조각까지를 사용합니다. 스트림 조각 하나에 토큰 여러 개가 올 수 있습니다. 전체 호출 시간에는 로컬 HTTP 왕복이 들어갑니다. KREW는 프로세스 내 스트리머로 첫 토큰과 끝 토큰을 기록합니다. 각 런타임의 시계와 호출 경계가 다르므로 디코딩과 호출 전체를 함께 보세요.

모델별로 GPU를 독점하게 하세요. 같은 계열 안에서도 초안, 엔진, 가중치 또는 반올림 순서가 바뀌면 출력이 달라질 수 있습니다. 속도 측정의 반복 간 ID 일치와, 동일한 타깃에 초안을 더했을 때의 일치를 별도로 기록합니다. 두 검사는 원본 BF16 로짓과의 비트 동등성을 나타내지 않습니다.

## llama.cpp와 GGUF

[소스](https://github.com/ggml-org/llama.cpp/tree/84bfd4ac407f18f337ba0ec67afac53b8b383d81), [본체와 MTP](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06), [DFlash2](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/tree/90c21e219ee542ceaf02bb5e55adaf34688e7c56)의 고정 버전을 사용합니다. 저장소 안에 다시 내려받을 필요가 없도록 `private`를 개인 작업 폴더로 지정합니다. 변환 전후 실제 파일의 길이와 해시는 [목록](fixtures/gguf.json)과 대조합니다.

```bash
set -e
umask 077
export out=$(realpath "$private")
export rows=$(realpath "$raw")
export dest="$(dirname "$rows")/community"
mkdir -p "$dest"
export ll="$out/llama.cpp" lb="$out/build-llama"
export gg="$out/gguf" df="$out/draft"
export suite="$out/gpuwerk-bench.txt"
git clone https://github.com/ggml-org/llama.cpp "$ll"
git -C "$ll" checkout --detach 84bfd4ac407f18f337ba0ec67afac53b8b383d81
cmake -S "$ll" -B "$lb" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=121 -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_SUBPROCESS=OFF
cmake --build "$lb" --parallel 8 --target llama-server llama-quantize
curl -fLsS https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/bench.py.txt -o "$suite"
HF_HUB_OFFLINE=0 hf download ggml-org/Qwen4-35B-A3B-GGUF \
  --revision 3491e7cd686ae33d406931faf76db98fc6cb9c06 --local-dir "$gg" \
  --include '*-Q2_K-*.gguf' '*-Q4_K_M-*.gguf' 'mtp-Qwen4-35B-A3B-Q8_0.gguf'
HF_HUB_OFFLINE=0 hf download foobarbif/Qwen4-35B-A3B-DFlash2-GGUF \
  --revision 90c21e219ee542ceaf02bb5e55adaf34688e7c56 --local-dir "$df" \
  dflash2-Qwen4-35B-A3B-Q8_0.gguf
mtp="$gg/mtp-Qwen4-35B-A3B-Q8_0.gguf"
light="$out/mtp-q8-head-q2.gguf"
"$lb/bin/llama-quantize" --allow-requantize --output-tensor-type q2_k "$mtp" "$light" Q8_0 6
PYTHONPATH="$ll/gguf-py" python footprint.py "$CKPT" "$gg" "$dest/footprint.json"
```

[비교 실행기](community.py)는 자동 할당한 루프백 포트와 실험 조건마다 새로 시작하는 서버를 사용합니다. 한 실행 안에서는 모델을 한 번만 로드합니다. 질문별 접두사 캐시는 비웁니다. 초기 응답 중 일부 UTF-8 바이트가 빠지지 않게 고정 길이와 채점용 출력의 ID는 비스트리밍 응답에서 받습니다.

```bash
function measure_gguf() {
  local tag="$1" dtype="$2"
  shift 2
  python community.py --server "$lb/bin/llama-server" --root "$CKPT" \
    --model "$gg/Qwen4-35B-A3B-$dtype-00001-of-00003.gguf" \
    --log "$out/$tag.server" --out "$dest/$tag.json" --tokens 128 --repeats 3 \
    --quality 250 --public-suite "$suite" --ubatch 2048 --lazy off "$@"
}
measure_gguf gguf-q4 Q4_K_M
measure_gguf gguf-q2 Q2_K
measure_gguf gguf-head Q4_K_M --draft "$light" --spec mtp --depth 3 --p-min .3
measure_gguf gguf-mtp Q4_K_M --draft "$mtp" --spec mtp --depth 3 --p-min .3
measure_gguf gguf-dflash Q4_K_M --draft "$df/dflash2-Qwen4-35B-A3B-Q8_0.gguf" \
  --spec dflash2 --depth 7
```

[말뭉치 측정](gguf_quality.py)은 서버와 같은 리비전으로 [C++ 어댑터](teacher.cpp)를 빌드해 사용합니다. 원본 `reference.py`를 실행할 때 저장한 `wiki` 폴더가 필요합니다. 각 블록에서 문맥을 초기화하고 모든 입력과 출력의 위치를 확인합니다. GGUF는 런타임의 FP32 로짓을 읽으므로 차이에는 가중치 오차와 추론 구현 차이가 함께 들어갑니다.

```bash
g++ -std=c++17 -O3 -shared -fPIC -I"$ll/include" -I"$ll/ggml/include" \
  teacher.cpp -L"$lb/bin" -Wl,-rpath,"$lb/bin" -lllama -o "$out/teacher.so"
for quant in Q4_K_M Q2_K
do
  name=q4
  if [ "$quant" = Q2_K ]; then name=q2; fi
  python gguf_quality.py --server "$lb/bin/llama-server" --library "$out/teacher.so" \
    --model "$gg/Qwen4-35B-A3B-$quant-00001-of-00003.gguf" \
    --root "$CKPT" --wiki "$out/wiki" --out "$dest/$name-ppl.json"
done
```

## KREW와 대조하고 결과 확인하기

`public_local.py`는 `study.py`에서 검증한 프로필만 받습니다. 가중치, 그래프 빌드와 두 고정 길이 추적이 대조군과 같아야 합니다. 개인 폴더에 변환본을 만들어 두었다면 `compact-fast`에만 `--cache`를 추가할 수 있습니다.

```bash
for name in compact-fast lossless-plus
do
  python public_local.py "$CKPT" "$name" "$rows" "$out" "$suite" \
    "$dest/public-$name.json"
done
python regrade.py "$CKPT" "$dest"/gguf-*.json
python community_summary.py --directory "$dest" --controls "$rows" --sources --write
python community_summary.py --directory "$dest" --controls "$rows" --sources
```

기존 장비의 결과만 확인하려면 `python community_summary.py --sources`를 실행하세요. 원래 프롬프트, 정답과 토크나이저가 있으면 `regrade.py`로 출력 ID를 다시 채점할 수 있습니다. [검사기](community_summary.py)는 원본 입력, 호출 조건, 요약, 체크섬, 종료와 채점의 일관성을 확인합니다.
