# GB10에서 FlashAttention 4 타일 측정하기

[실험 보고서](../../reports/flash-attn4-gb10/README.md) · [측정 방법](../../reports/flash-attn4-gb10/methods.md) · [결과표](../../reports/flash-attn4-gb10/results.md)

[sweep.py](sweep.py)는 같은 입력에 대해 HF와 Dao의 공개 API, HF 커널에 타일을 직접 지정한 경로를 비교합니다. [shared_memory.py](shared_memory.py)는 같은 커널의 공유 메모리 예약량만 늘려 실행 시간 변화를 확인합니다.

## GPU 없이 결과표 확인하기

저장소 루트에서 Python 3.9 이상으로 실행합니다. 출력이 없으면 저장된 CSV에서 만든 표와 보고서가 일치합니다.

```sh
(cd reports/flash-attn4-gb10 && python3 summarize.py | diff -u results.md -)
```

## DGX Spark 환경

타일 비교는 Linux ARM64의 GB10(SM121), Python 3.13, PyTorch 2.15.0+cu132에서 진행했습니다. CUDA 지원 PyTorch가 설치된 실험 환경에서 아래 명령을 실행합니다. CUDA Toolkit과 C++ 컴파일러가 필요합니다.

```sh
cd kernels/flash-attn4-gb10
python3 -m pip install kernels==0.19.1 nvidia-cutlass-dsl==4.8.1 quack-kernels==0.6.5 \
    torch-c-dlpack-ext==0.1.5 apache-tvm-ffi==0.1.15.post0
export DAO_SRC="$PWD/runs/flash-attention"
mkdir -p runs/imports/flash_attn
git clone --filter=blob:none --no-checkout https://github.com/Dao-AILab/flash-attention.git "$DAO_SRC"
git -C "$DAO_SRC" checkout --detach a135446e42dc6af8c8e9047d55ec7632dc09dfe9
touch runs/imports/flash_attn/__init__.py
ln -s "$DAO_SRC/flash_attn/cute" runs/imports/flash_attn/cute
export PYTHONPATH="$PWD/runs/imports${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=4
export FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1
```

위 링크는 Dao의 CuTe 코드만 가져오도록 Python 경로를 구성합니다. [HF 로더](hf_bundle.py)는 Hub v2에서 사용한 snapshot을 지정하고 interface.py의 SHA-256을 대조합니다. 첫 실행에는 Hub 접근이 필요합니다. 패치가 없는 상태로 측정합니다.

## 입력 하나부터 확인하기

```sh
python3 sweep.py --manifest inputs/sweep.json --mode eager --split discovery \
    --seed 6611 --case-id b8cb1872ce32a5bf --output runs/check.json
```

이 입력은 BF16 dense, B = 1, Q = 64, KV = 4,096, Hq = Hkv = 8, D = Dv = 64입니다. 결과 JSON의 `cases[0].results`에서 구현별 `status`, 5개 구간의 호출당 시간 `us`, 메모리 증가량과 FP64 참조 오차를 확인합니다. `complete`는 전체 입력의 처리 여부입니다. 개별 실패는 `status`로 구분합니다.

## 전체 입력 측정하기

| 입력 파일 | 개수 | 비교 범위 |
|---|---:|---|
| [sweep.json](inputs/sweep.json) | 582 + 48 | 탐색과 별도 검증. M ∈ {64, 128}, N ∈ {32, 64, 128} |
| [followup.json](inputs/followup.json) | 26 | 짧은 Q 및 dense·causal 경계, 지정 타일 2~3종 |
| [dense.json](inputs/dense.json) | 18 | dense 후속 검증, 지정 타일 2종 |

`shape` 순서는 B, Q, KV, Hq, Hkv, D, Dv입니다. `kv_storage_length`는 KV를 잘라 쓰기 전에 할당할 행 수입니다. `aa`는 64×64를 한 번 더 측정하는 노이즈 대조군입니다.

```sh
python3 run.py --dry-run runs/tiles
python3 run.py runs/tiles
```

첫 명령은 GPU 없이 80개 실행 명령을 출력합니다. 두 번째 명령은 eager 전체를 마친 뒤 default, reduce-overhead, max-autotune 순서로 실행합니다. 각 모드와 입력 묶음에서 seed 5개를 별도 프로세스로 실행하고, seed마다 5구간을 측정합니다.

결과는 `runs/tiles/<입력 파일명>/<split>-<mode>-<seed>.json`에 기록합니다. 같은 명령은 체크포인트에서 이어집니다. 중단 당시 실행 중이던 입력은 interrupted로 기록하므로 처음부터 재측정할 때는 새 출력 디렉터리를 지정하세요.

**비대칭 입력 주의**. 원본에서 일부 Dv > D 입력이 CUDA 메모리 접근 오류를 일으켰습니다. 다른 작업과 분리된 환경에서 실행하세요. CUDA 컨텍스트를 계속 쓸 수 없는 오류는 해당 입력을 기록하고 프로세스를 재시작합니다.

## 공유 메모리 대조 실험

CUDA Toolkit의 `cuobjdump`가 PATH에 있어야 합니다. 별도 프로세스에서 실행합니다.

```sh
mkdir -p runs
python3 shared_memory.py --output runs/reservation.json
```

Q = 6,032, KV ∈ {512, 6,032, 27,144}에서 후보 타일과 16 KiB를 더 예약한 동일 타일의 GPU 명령어 해시, 레지스터 수, 출력을 대조합니다. SM당 최대 블록 수가 2에서 1로 바뀌는지도 검사합니다. 7회의 측정 단위는 ms입니다.

## 기존 기록과 재실행의 차이

- 측정 코드는 초기 실험에서 Dynamo 재컴파일 한도를 조정한 버전과 후속 실험의 입력별 후보 선택을 합쳤습니다. 원래 서버의 전용 경로와 보고서에 집계하지 않은 D = 192 전용 비교군을 제거했습니다. 후보 수가 달라져 같은 seed에서도 실행 순서가 달라질 수 있습니다.
- 저장된 CSV와 결과표는 당시 측정한 값입니다. 새 실행은 JSON으로 남고 기존 표를 덮어쓰지 않습니다. 초기 실험의 구간별 원본 전체와 별도 커널 본체 연구 환경은 포함하지 않습니다.
- [용량 검사](patches/hf-capacity.patch)와 [출력 저장 위치 수정](patches/scratch.patch)은 로컬 검증 자료입니다. [HF 소스 4003e9f](https://github.com/huggingface/kernels-community/tree/4003e9fbc75c7c769d32ba85c3d3c3c677159ea3) 기준으로 각각 적용할 수 있습니다. 이 저장소의 실행 스크립트는 패치를 자동으로 적용하지 않습니다.
