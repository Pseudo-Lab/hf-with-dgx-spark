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
