# GB10에서 Qwen 4의 RMSNormGated 실행하기

Qwen4-35B-A3B의 선형 어텐션 블록은 정규화한 값에 채널별 가중치와 sigmoid 게이트를 곱합니다. 이 디렉터리에는 세 연산을 한 번에 처리하는 Triton 구현, Hugging Face Kernels 빌드 설정, 원본과 비교하는 테스트가 있습니다.

[첫 측정 리포트](../../reports/qwen4-gb10/README.md) · [English kernel card](CARD.md) · [Transformers 구현](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L102-L120)

## 1. 환경 준비

Linux aarch64, NVIDIA GB10(SM 12.1), CUDA 13.0 호환 드라이버, GCC, Git, Docker, uv를 사용합니다. 루트에서 시작합니다. 패키지와 Nix 캐시를 위해 여유 디스크 공간을 확보하세요. 첫 빌드는 수 GB를 다운로드합니다.

```bash
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
uv venv --managed-python --python 3.12.14 .venv
source .venv/bin/activate
cd kernels/gb10-rmsnorm-gated
uv pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_properties(0))'
```

- uv가 없다면 저장소 루트에서 `python3 -m venv .local/tools`, `.local/tools/bin/pip install uv==0.13.15`, `export PATH="$PWD/.local/tools/bin:$PATH"`를 차례로 실행합니다.
- 관리형 Python에는 Triton JIT 컴파일에 필요한 `Python.h`가 포함됩니다. PyTorch 휠은 CPython 3.12와 Linux ARM64용입니다.
- 이 환경의 `uv pip check`는 PyTorch가 고정한 `nvidia-cusparselt-cu13==0.8.1`의 내부 플랫폼 태그 `manylinux2014_sbsa`를 경고합니다. 실제 공유 라이브러리는 AArch64였으며 아래 GPU 테스트를 통과했습니다.

## 2. 패키지 빌드와 테스트

```bash
./build.sh
python -m pytest -q tests
python check_qwen4.py
kernels benchmark . --iterations 100 --warmup 30
```

`build.sh`는 임시 Git 복제본에서 고정된 Nix 이미지와 Hugging Face `kernel-builder`를 사용합니다. Docker에는 호스트의 GPU나 Hub 인증 정보가 필요 없습니다. 빌드 결과는 `build/torch-cuda`에 생성됩니다. Python 테스트와 벤치마크는 호스트의 GB10에서 실행합니다. 커널 코드를 바꾼 뒤에는 다시 빌드하세요.

`check_qwen4.py`는 공개 체크포인트에서 0번 선형 어텐션 블록에 필요한 BF16 가중치만 HTTP Range로 가져와 `.local/`에 보관합니다. 첫 실행에는 네트워크가 필요합니다. 프록시가 Range를 무시하면 전체 샤드를 받지 않고 중단합니다. 원본과 교체 후의 블록 출력을 비교하며 각 입력에서 Triton 실행이 정확히 한 번인지 확인합니다. 나머지 연산은 양쪽 모두 Transformers 구현을 사용합니다. 별도 가속 패키지가 없으면 `causal_conv1d`와 `flash-linear-attention` 관련 경고가 나올 수 있습니다.

## 3. 비교할 결과 기록

같은 터미널에서 실행합니다. 두 번째와 세 번째 기여자는 각각 빈 `gb10-02`, `gb10-03` 경로를 사용합니다. 기존 결과를 보존하기 위해 새 측정은 새 폴더에 기록하세요.

```bash
out=../../reports/qwen4-gb10/gb10-02
mkdir "$out" && python check_qwen4.py > "$out/block.jsonl" && python measure.py > "$out/latency.json"
```

`measure.py`는 동일한 입력으로 Transformers 기본 실행, TorchInductor, 로컬 커널을 비교합니다. 세 경로의 출력 검증에 실패하면 측정을 중단합니다. 장비별 결과 파일과 특이사항을 PR에 첨부합니다. 인증 토큰, 가중치, 빌드 산출물은 커밋하지 않습니다.

## 4. 전체 모델에서 32토큰 생성 비교

앞 단계와 같은 가상환경과 커널 빌드를 사용합니다. 첫 장비에서는 128GB 통합 메모리의 GB10에서 실행했습니다. Hugging Face 캐시에 가중치 약 114GB가 필요하며, 실행 중 이 디렉터리의 `.local/`에 약 41GB짜리 임시 파일을 만듭니다. 다른 대형 모델은 동시에 실행하지 않는 편이 좋습니다.

```bash
hf download Qwen/Qwen4-35B-A3B \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  --include '*.safetensors' --include 'model.safetensors.index.json' \
  --include 'config.json' --include 'generation_config.json' \
  --include 'tokenizer-compat/*' --max-workers 5

# 3단계에서 정한 장비별 경로를 사용합니다.
HF_HUB_OFFLINE=1 python benchmark_model.py --tokens 32 --pairs 12 > "$out/generation.json"
```

[측정 스크립트](benchmark_model.py)는 모델을 한 번 로드하고 두 경로에서 같은 BF16 가중치를 사용합니다. PLE의 대형 n-gram 임베딩 테이블만 CPU에서 파일로 매핑해 읽고, 나머지 파라미터는 GPU에 둡니다. 입력은 짧은 한국어 질문과 `op.py`를 포함한 코드 설명 요청입니다. 모델 리비전, [공식 호환 토크나이저](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat), 프롬프트와 커널 소스를 고정해야 입력이 같습니다.

- 결과를 비교하기 전에 `probe_launches`가 입력별로 기본 0회, Triton 60회인지 확인합니다. 2토큰을 생성하면서 선형 어텐션 블록 30개에서 프리필과 디코딩을 각각 한 번씩 검사합니다.
- `pairs`는 실행 순서와 실측값을 담습니다. `output`은 같은 입력의 `output_token_ids` 배열을 가리키는 0부터 시작하는 인덱스입니다. `identical_pairs`가 반복 횟수보다 작으면 토큰 차이를 함께 보고해 주세요.
- `paired_total_reduction_pct`는 쌍별 전체 시간 단축률의 중앙값입니다. 양수면 빨라졌고 음수면 느려졌습니다. 같은 조건에서 반복해도 클럭과 시스템 부하에 따라 달라질 수 있습니다.

### 생성한 토큰이 다를 때

두 경로가 서로 다른 문장을 생성하면 이후 입력도 달라집니다. 추가 비교에서는 각 프롬프트의 첫 번째 기본 실행에서 나온 토큰을 두 경로에 동일한 순서로 공급합니다. 입력 파일을 덮어쓰지 않도록 별도 파일에 기록합니다.

```bash
HF_HUB_OFFLINE=1 python benchmark_model.py --tokens 32 --pairs 12 \
  --replay "$out/generation.json" > "$out/replay.json"
```

매 단계에서 전체 모델이 다음 토큰 점수를 계산한 후 `ReplayTokens`가 지정한 토큰만 선택할 수 있게 합니다. 두 경로 모두 같은 처리 비용이 추가됩니다. 이 보조 실험에서 생성한 토큰은 강제로 일치하므로 자연 생성의 정확성 판단에 사용하지 않습니다. 예열 중에만 강제 선택 직전 각 경로의 1순위 토큰을 `warmup_unforced_top1`에 기록합니다. `source_sha256`은 사용한 `generation.json`의 해시입니다.

## 구현 범위와 배포

- 빠른 경로는 연속 CUDA 텐서, 동일한 BF16 또는 FP16 자료형, 마지막 차원 128, sigmoid, 추론 조건에서 사용합니다. 입력과 게이트의 모양은 같아야 하고 가중치는 길이 128의 벡터입니다.
- 나머지 지원 입력과 SiLU, 기울기 추적은 PyTorch로 처리합니다. Hub 레이어는 추론 전용입니다. 다른 활성화 함수는 예외를 냅니다.
- [build.toml](build.toml)의 `huggingface-KREW/gb10-rmsnorm-gated`는 배포 후보입니다. 위 명령은 로컬 패키지만 읽으며 Hub에 쓰지 않습니다. [CARD.md](CARD.md)의 원격 로딩 예제는 배포 후 사용할 수 있습니다.
- 첫 장비에서 Docker가 중첩 네임스페이스 생성을 지원하지 않아 Nix 내부 샌드박스가 자동으로 해제됐습니다. 공개 배포용 빌드는 샌드박스가 활성화된 Nix 환경에서 깨끗한 Git 커밋으로 다시 만들고 [Hub 커널 요건](https://huggingface.co/docs/kernels/kernel-requirements)을 확인하세요.

이 커널 예제에는 [Apache-2.0](LICENSE)이 적용됩니다. 모델 가중치는 포함하지 않습니다. [공식 Qwen 체크포인트](https://huggingface.co/Qwen/Qwen4-35B-A3B)와 [Hugging Face의 Triton 예제](https://github.com/huggingface/kernels/tree/v0.19.1/examples/kernels/relu-triton)를 참고했습니다.
