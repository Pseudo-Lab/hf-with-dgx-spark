# Qwen 4 전문가 저장 형식과 MTP 정밀도의 교차 실험

[다음 실험의 기준과 실행 방법](wide-plan.md) · [결과와 비트 검사](rust.md#무손실-전문가와-저비트-초안을-함께-쓴-전체-모델) · [전체 모델 실행](../../kernels/gb10-qwen4-lowbit/expert_run.py) · [결과 검사](../../kernels/gb10-qwen4-lowbit/expert_check.py) · [옵션 설명](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)

## 바꾸는 두 가지

NVIDIA GB10 한 대에 Qwen4-35B-A3B 40층을 한 번 올린다. 목표 모델은 [원본 BF16 체크포인트](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)로 고정한다. 각 실험은 같은 W1A8 어휘 검색, 최대 5개를 제안하는 MTP, 원본 1순위를 보존하는 출력층 선별과 문맥 2,048칸을 사용한다. 압축 전의 별도 프리필 사본은 두지 않는다.

| 기호 | 목표 전문가 80개 행렬 | MTP의 Q와 출력 | MTP의 라우팅 전문가 | 목표 전문가 바이트 | MTP와 검색 바이트 |
| --- | --- | --- | --- | ---: | ---: |
| A | 기존 무손실 | BF16 | BF16 | 49,580,194,048 | 1,788,765,696 |
| B | 지수 압축 | BF16 | BF16 | 46,324,847,552 | 1,788,765,696 |
| C | 지수 압축 | W8A8 | W4A8 | 46,324,847,552 | 581,592,576 |
| D | 기존 무손실 | W8A8 | W4A8 | 49,580,194,048 | 581,592,576 |

- **목표 전문가**는 게이트·업과 다운 행렬이다. 32,212,254,720개 가중치의 BF16 부호·지수·가수를 모두 복원한다. 기존 형식의 예외 표는 255,179,008바이트이며 새 형식은 19,731,392바이트다. 위 두 용량은 예외 표를 포함한다. 행렬마다 변환 시 복원을 대조한 뒤 원본 저장소를 해제한다. 변환을 반복해도 목표의 계산값과 같은 초안의 채택 횟수가 달라지면 실패한다.
- **초안**은 보정 문장 없이 가중치에서 그룹별 크기를 구하고 매번 입력 128개씩 INT8로 바꾼다. 4비트는 가중치 코드 폭이며 스케일을 별도로 저장한다. 라우터, 공유 전문가와 K·V 투영은 그대로 둔다. 초안이 틀리면 원본 계산의 첫 보정 토큰까지 확정한다. 추론 코드에 정답이나 기준 모델 병행 실행을 넣지 않는다.
- 개발 입력은 한국어와 코드 설명, 공개 속도 질문 중 `c1r1n0`, `c1r1n5`, `c1r1n8`, `c1r1n10`의 첫 192토큰이다. 따라서 24개 요청의 표는 개발과 일부 겹치는 재현 가능한 속도 비교다. 홀드아웃 450개에 대한 품질 검사와 구분한다.

## 순서와 판정 기준

1. 실행 순서는 **A B C D D C B A**로 고정한다. 각 조건에서 초안 준비와 그래프 캡처 및 최초 검사를 별도로 기록한다. 기존 한 프로세스 내 비교와 같은 [공개 입력](https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/bench.py.txt)을 이용한다. 각 회차마다 준비 요청 2회 후 12개 질문을 두 번씩 보낸다. 접두사 재사용 없이 동시 요청 1개, 최대 512토큰으로 설정한다.
2. 주 비교는 A → C다. A → B와 D → C에서는 전문가 형식, A → D와 B → C에서는 MTP 정밀도만 달라진다. 앞·뒤 회차별로 같은 질문을 짝짓고 두 회차를 합친 전체 디코딩 토큰 수를 디코딩 시간 합으로 나눈다. 첫 토큰까지 포함한 처리량, 첫 토큰 지연 중앙값, 입력별 승수와 블록별 채택 횟수를 함께 본다. 한 장치의 반복 측정으로 하드웨어 전반의 우위를 추정하지 않는다.
3. 초안 그래프 단독 시간은 이미 채워 둔 캐시에서 한 위치의 계산을 16회씩 12번 재생해 구한다. 초기화, 검증기와 통신 시간을 포함한 전체 속도와 분리한다. 공개 요청의 입력, 출력 ID의 해시 및 길이와 종료 조건은 원본과 같아야 한다.
4. 회차마다 두 입력에서 128토큰씩 전체 로짓과 처리한 점수, 토큰과 캐시를 원본에 대조한다. ID만 요청한 경로에서도 토큰과 캐시를 다시 대조한다. 전체 회차 종료 후 C에서 강제 재생, 길이 경계 28개, 객관식 250개와 JSON 과제 32개의 생성 ID를 대조한다. 끝으로 두 저장 형식 모두에서 모든 가중치를 체크포인트에 대조한다. 확인한 입력에서의 일치는 임의의 입력과 다른 소프트웨어 버전에 대한 증명이 아니다.

## 실행

[환경과 기준 자료 준비](../../kernels/gb10-qwen4-lowbit/README.md#전체-실험-재현) 후 네 패키지를 같은 커밋에서 빌드한다. [이전 가속 기록](gb10-01/accelerated/lossless-plus/plain.json)은 `$prior/lossless-plus/plain.json`에 필요하다. `PUBLIC`은 위 공개 입력 파일이다. 검사기는 GPU 없이 다시 실행할 수 있다.

```bash
cd kernels/gb10-qwen4-lowbit
python expert_run.py "$CKPT" "$raw" "$private" "$prior" "$PUBLIC" "$RUN/experts"
python -BES expert_check.py "$RUN/experts" --records "$raw" --prior "$prior" --git --write
python -BES expert_check.py "$RUN/experts" --records "$raw" --prior "$prior" --git
```

## 전문가 연산과 별도 평가

[전문가 실험](../../kernels/gb10-qwen4-lowbit/expert_tiles.py)은 0·1·6·10·17·22·30·37번 층의 실제 가중치와 합성 활성값을 쓴다. 디코딩에서는 한 위치마다 고유 ID 8개를 택하고 위치 사이에 0~8개를 공유하는 12개 조건을 쓴다. 프리필에서는 전문가당 행 수를 1·4·16·32·64·81·129로 고정한다. 라우팅과 배열 생성은 시간에서 제외한다. 두 경로를 번갈아 먼저 실행하면서 8개 층을 4회씩 12쌍 재생한다. 한 위치씩 실행한 PyTorch BMM 또는 그룹 행렬 곱의 BF16 비트가 달라지면 결과 수집을 중단한다.

```bash
python expert_tiles.py "$CKPT" "$RUN/expert-tiles" --records "$raw"
python -BES expert_tiles_check.py "$RUN/expert-tiles" --records "$raw" --git --write
```

[별도 평가 450개](holdout.md)에서는 C와 같은 두 옵션을 쓰고 첫 입력에 사용할 원본 선형층을 추가로 상주시킨다. 요청마다 전체 어휘 로짓을 수집한 후, 별도의 ID 전용 실행 시간을 측정한다. 동일한 입력·출력과 작업량을 검사해 초안의 변화로 측정 범위가 달라지지 않게 한다. `$holdout`에는 기존 450개 평가 기록, `$response`에는 독립 대조군의 시간 기록이 필요하다.

```bash
python rust_evaluation.py "$CKPT" "$raw" "$private" "$holdout" "$RUN/expert-evaluation" --experts
python -BES rust_check.py "$RUN/expert-evaluation" --records "$raw" --holdout "$holdout" \
    --response "$response" --experts --git --write
```

## HF 패키지에서 확인한 동작

[cc2e587](https://github.com/Pseudo-Lab/hf-with-dgx-spark/commit/cc2e587c0b485f8b0624ec98f933d2eeabd714f6)에서 네 패키지를 다시 빌드했다. CUDA Rust 공개 함수는 추론 57개, 초안 33개, 어텐션 18개다. [검사기](../../kernels/gb10-qwen4-lowbit/check_ptx.py)가 로컬에서 재생성한 PTX와 HF 빌드의 PTX, SHA-256과 함수 목록을 대조했다. `prepare_mtp_projection`도 실제 HF의 `symbols.json`에서 확인했다. 실험 당시에 저장한 PTX는 다른 CUDA나 Rust 버전과 바이트 단위로 다를 수 있다.

| GB10에서 실행한 검사 | 결과 |
| --- | --- |
| 추론 · 초안 · 어텐션 · RMSNorm의 `pytest` | 762 · 45 · 442 · 74개 통과 |
| [Compute Sanitizer 2025.3.1](../../kernels/gb10-qwen4-lowbit/device_check.sh)의 `memcheck`, `initcheck`, `synccheck` | 보고된 오류 0개 |
| 같은 도구의 `racecheck` | 충돌·경고 0개 |

`memcheck`는 선택적 드라이버 함수 조회의 API 반환 코드 보고를 끈다. 메모리 접근 오류는 계속 검사한다. `racecheck`와 `synccheck`는 같은 공유 메모리 경로의 짧은 입력을 쓴다. 이 검사는 개별 커널을 대상으로 한다.

새 [단일 위치 Q 투영](../../kernels/gb10-binary-draft/src/vector.rs)은 입력 2,048개와 출력 8,192개, W8A8로 확인했다. [HF 벤치마크](../../kernels/gb10-binary-draft/benchmarks/benchmark.py)는 5회 예열 뒤 25회 실행했고 CUDA Rust에서 평균 41.9µs, 최솟값 36.2µs, 최댓값 149.4µs였다. PyTorch에서 그룹별 정수 곱을 펼쳐 계산한 검산용 구현은 460.5µs였다. 이 검산은 동일한 양자화 수식을 확인하기 위한 것으로, 원래 BF16 초안 속도나 전체 모델 가속 배수를 추정하는 데 쓸 수 없다.

```bash
cd kernels/gb10-binary-draft
kernels describe-api ./build/torch-cuda --json
kernels benchmark ./build --iterations 25 --warmup 5
cd ../gb10-qwen4-lowbit
python -BES check_ptx.py --build --recompile
bash device_check.sh
```

같은 체크포인트로 [명령행](../../kernels/gb10-qwen4-lowbit/generate.py)도 확인했다. 생각 모드를 끄고 두 질문을 한 프로세스에서 순서대로 생성했다. `--profile lossless-plus --max-new-tokens 64 --jsonl`을 공통으로 쓰고 두 번째 프로세스에만 `--rust-experts --mtp-auto --rust-draft --mtp-bits 8 4 --screen-head`를 추가했다. 초안이 없는 무손실 경로와 비교해 두 질문 모두 출력 ID 64개, 디코딩한 문자열과 종료 조건이 같았다. 두 경우 모두 길이 제한에서 끝났다.

| 질문 | 원본 입력 토큰 | 검증한 후보 | 채택한 후보 |
| --- | ---: | ---: | ---: |
| 행렬의 전치 연산을 두 문장으로 설명해 줘. | 38 | 68 | 35 |
| Show a Python function that sums all even numbers from 1 to n. | 38 | 57 | 46 |

첫 불일치 이후에 버리는 후보도 검증에 들어간다. 검증한 후보의 수가 최종 생성 길이보다 클 수 있다. 이 두 문항은 기능 점검에만 사용한다.
