# 길이가 다른 요청에서 DeltaNet 출력을 모으는 비용

## 패딩을 남길 곳과 없앨 곳

[질문 여덟 개를 함께 처리한 실험](community.md#길이가-다른-8개-요청의-입력-처리)에서는 485토큰을 64행짜리 12조각에 담았다. 75·72·50·75·46·46·69·52토큰을 각각 따로 자르면 마지막 조각마다 빈자리가 생긴다. 30개 DeltaNet 층에서 첫 입력을 처리할 때 이 빈자리까지 BF16 출력을 쓴 뒤 다시 모으는 작업을 줄였다.

[CUDA Rust 스캔](../../kernels/gb10-qwen4-attention/src/scan.rs)의 `delta_scan_flat`은 요청마다 **입력 조각의 위치와 실제 출력이 시작할 위치를 구분**한다. 입력과 FP32 상태 계산에는 64행을 모두 사용한다. 마지막 조각의 남는 행도 이전과 같은 순서로 상태를 갱신한다. BF16 출력은 요청의 실제 길이까지만 기록한다. 예를 들어 75토큰 다음 요청의 입력은 128번째 오프셋에서 시작하고 출력은 75번째에서 시작한다.

| 한 층에서 출력에 접근하는 바이트 수 | 패딩 후 이어 붙이기 | 실제 위치로 바로 쓰기 |
|---|---:|---:|
| 스캔이 쓰는 32헤드 × 128열 BF16 | 6,291,456 | 3,973,120 |
| 유효 행을 읽어서 다시 쓰기 | 7,946,240 | 0 |
| 합계 | 14,237,696 | 3,973,120 |

두 방식의 차이는 층당 10,264,576바이트, 30층에서 합계 293.67MiB다. 위 값은 텐서 크기로 계산한 논리적 접근량이다. L2 캐시가 있는 GB10의 실제 DRAM 트래픽과 구분해야 한다. 출력 바깥의 연산도 그대로 남는다.

`dispatch_rows`의 `tokens` 인자는 초기 상태가 0인 새 요청의 내부 실행 계획에만 사용한다. [실행 계획](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/prefill_chunk.py)은 33~128토큰의 요청에 서로 겹치지 않는 출력 범위를 배정한다. 외부에서 만든 임의의 오프셋은 지원하지 않는다. 커널은 전체 조각 수와 출력 길이를 검사하고 범위가 잘못된 요청은 기록을 시작하기 전에 반환한다. 첫 조각에서는 유한한 Q와 키 계수에 한해 0인 초기 상태와의 곱을 생략한다. 이 조건은 출력 위치를 바꾸는 효과와 분리해서 확인할 수 있다.

[33~128토큰 전 길이](../../kernels/gb10-qwen4-lowbit/tests/test_prefill_rows.py)를 독립 실행과 비교했다. [경계 검사](../../kernels/gb10-qwen4-lowbit/tests/test_flat_scan.py)에서는 출력 양쪽 값을 감시하고, 잘못된 여섯 종류의 구간 값과 두 종류의 전체 크기를 넣었다. 같은 CUDA 그래프를 재사용하면서 요청 순서와 경계를 바꿔도 BF16 출력과 FP32 상태가 일치했다. 관련 테스트 72개와 어텐션 회귀 테스트 102개가 통과했다. 경계 검사와 대표 입력을 합해 세 건을 Compute Sanitizer 네 도구로 확인했고 메모리·초기화·동기화 오류와 경합 경고가 없었다.

```bash
cd kernels/gb10-qwen4-lowbit
python -Bm pytest -q tests/test_prefill_chunk.py tests/test_prefill_rows.py \
    tests/test_scan_start.py tests/test_flat_scan.py
cd ../gb10-qwen4-attention
python -Bm pytest -q tests/test_fused_prepare.py tests/test_rust_scan.py \
    tests/test_hf_short_delta.py
```

Nsight Compute로 DRAM 읽기·쓰기 카운터 측정을 시도했지만 이 장치에서 일반 사용자에게 [성능 카운터 접근 권한](https://developer.nvidia.com/nvidia-development-tools-solutions-ERR_NVGPUCTRPERM-permission-issue-performance-counters)이 없어 `ERR_NVGPUCTRPERM`이 발생했다. 권한 설정은 유지했다. 위 바이트 수에는 캐시 적중과 실제 메모리 트랜잭션 단위가 반영되지 않는다.

## 같은 입력에서 두 변경의 효과를 따로 측정하기

[커널 벤치마크](../../kernels/gb10-qwen4-attention/benchmarks/benchmark.py) · [기록](gb10-01/hf-flat-delta.json) · [독립 검사](../../docs/check_hf_flat_delta.py)

세 경로 모두 같은 BF16 입력으로 64행 조각을 스캔하고 실제 출력과 FP32 최종 상태를 한 텐서로 모은다. 이 마지막 변환과 결합도 시간에 포함한다. `padded`는 패딩된 출력에서 실제 행을 읽어 이어 붙인다. `skip`은 여기에 초기 상태가 0인 첫 조각의 곱만 생략한다. `flat`은 이 생략을 유지하면서 실제 위치에 바로 기록한다.

HF CLI에서 다섯 길이 구성과 세 방식을 기본 오차 → 비트 검사 → 비트 검사 → 기본 오차 순으로 비교했다. **60건 모두 통과했다.** 입력과 기준 출력 해시를 길이 구성마다 대조했다. 프로세스별로 5회 예열 후 CUDA 그래프에서 25회 측정한 시간의 평균을 구했다. 아래는 네 평균의 중앙값이다. 처리량 변화는 같은 일을 끝내는 데 걸린 시간의 역비율로 계산했다.

| 입력 | 토큰 | 조각 | padded µs | skip µs | flat µs | skip 대비 flat | padded 대비 flat |
|---|---:|---:|---:|---:|---:|---:|---:|
| `front4` | 272 | 7 | 643.13 | 620.81 | 594.66 | +4.40% | +8.15% |
| `mixed8` | 485 | 12 | 1175.25 | 1130.51 | 1095.68 | +3.18% | +7.26% |
| `one8` | 375 | 8 | 876.23 | 846.37 | 820.29 | +3.18% | +6.82% |
| `two8` | 775 | 16 | 1546.60 | 1510.36 | 1461.92 | +3.31% | +5.79% |
| `mixed16` | 1238 | 25 | 2577.41 | 2512.30 | 2439.76 | +2.97% | +5.64% |

다섯 구성 모두 4개 프로세스에서 `flat`이 `skip`보다 빨랐다. 실제 질문 여덟 개의 길이를 따른 `mixed8`에서는 초기 곱 생략 후 1,130.51µs에서 직접 기록 후 1,095.68µs로 줄었다. **직접 기록의 추가 처리량은 +3.18%**, 두 변경을 합치면 +7.26%다. 전체 모델에서 이 연산이 차지하는 비중과 질문 묶음에 따라 사용자가 체감하는 효과가 달라진다.

```bash
python3 -BES docs/check_hf_flat_delta.py --git
python3 -BES docs/test_hf_flat_delta.py
```
