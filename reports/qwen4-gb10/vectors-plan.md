# CUDA Rust의 벡터 읽기가 Qwen 4의 응답 시간을 줄이는가

[가중치 저장 순서](../../kernels/gb10-qwen4-lowbit/src/exponent.rs) · [어텐션 투영](../../kernels/gb10-qwen4-lowbit/src/qkv.rs) · [전문가 단독 비교](vector-experts-plan.md) · [이전 방식의 저장량](paired-experts-plan.md)

## 한 번에 읽는 단위

원본 BF16의 부호·가수와 지수 코드를 준비 단계에서 한 번 재배열한다. 스레드마다 32비트 부호·가수 단어 네 개를 128비트 명령으로, 세 지수 평면 중 앞의 두 단어를 64비트 명령으로 읽는다. 세 번째 평면과 예외 표시는 위치를 유지한다. 읽는 데이터 크기는 같다. 디코딩 중에 원본 가중치나 PyTorch 기준값을 따로 계산할 필요가 없다.

- 전문가 80개는 두 그룹이 예외 지수 한 단어를 공유한다. 벡터 설정에서는 디코딩 블록당 워프 수도 바뀐다.
- 어텐션 행렬 110개는 64개당 예외 단어 하나를 유지한다. 2~8개 위치의 투영에서 절반 타일 두 개를 루프로 처리한다. 입력 투영은 블록당 한 워프, 출력은 네 워프로 고정한다. 단일 위치의 출력 투영에서는 원래의 16비트 입력 공유 방식이 두 설정에 동일하게 적용된다.
- 벡터화는 가중치 배치와 실행 구성을 함께 변경한다. 어텐션과 전문가의 변경을 독립적으로 켜고 끈다. 각 경로에서 BF16 가중치를 복원하고 행렬 곱의 원래 누산 순서를 유지한다. 예외 단어 수와 전체 바이트가 바뀌면 실패로 처리한다.

## 탐색과 분리한 투영 비교

[벤치마크](../../kernels/gb10-qwen4-lowbit/attention_tiles.py)에서 입력은 고정 시드로 만든 BF16 값이며 가중치는 원래 스냅샷에서 읽는다. 선형 어텐션은 0부터 센 1·5·10·14·18·26·30·38층, 희소 어텐션은 3·35층을 사용한다. 벡터 후보를 탐색한 층을 제외했다. 이전 연구에서 일부 가중치를 사용한 적은 있다.

1. 선형 어텐션의 QKV와 Z를 함께 계산하는 경로, 선형 어텐션 출력, 희소 어텐션 쿼리와 출력에 대해 폭을 1~16으로 바꾼다. 각 층의 원본 BF16 행렬로 한 위치씩 수행한 `torch.nn.functional.linear`의 모든 출력 비트가 두 구현의 결과와 일치해야 한다.
2. 한 그래프에 같은 종류의 서로 다른 층을 넣는다. 각 그래프를 256번 번갈아 예열하고 32번 재생하는 시간을 CUDA 이벤트로 잰다. 두 경로의 순서를 바꿔 가며 12쌍을 측정한다. 마지막 재생의 해시를 다시 비교한다.
3. 각 조건에서 12개 짝의 시간비 중앙값을 구한다. 주 지표는 MTP 검증에 쓰는 폭 2~8의 28개 조건을 같은 비중으로 합친 기하평균이다. 전체 모델에 나타나는 빈도와 실제 입력에서의 이득은 다를 수 있다.

## 벡터 탐색에서 제외한 열 개 층의 결과

[검증한 소스](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/46e45f25599cd7a1dcce4e1610776311f6c87c48/kernels) · [64개 조건별 결과](gb10-01/attention-tiles/vectors/summary.csv) · [개별 시간과 해시](gb10-01/attention-tiles/vectors/tiles.json)

폭 2~8에서 **28개 조건 중 26개가 빨라졌고 기하평균은 1.1086배**였다. 전체 64개 조건에서 두 경로 각각 BF16 18,382,848개가 위치별 원본과 같은 비트였다. 입력은 난수다. 아래 표의 배율은 각 조건에서 구한 쌍별 배율의 중앙값을 조건 간에 기하평균한 값이다. 1을 넘으면 벡터 방식이 더 빠르다.

| 경로 | 한 위치 | 2~8개 위치 | 2~8개에서 앞선 쌍 | 9~16개 위치 |
| --- | ---: | ---: | ---: | ---: |
| 선형 QKV와 Z | 1.0069 | 1.0385 | 80/84 | 1.0735 |
| 선형 출력 | 0.9503 | 1.0334 | 63/84 | 1.1047 |
| 희소 쿼리 | 0.9642 | 1.0524 | 58/84 | 1.1047 |
| 희소 출력 | 1.2843 | 1.3372 | 83/84 | 1.2350 |
| 전체 | 1.0433 | 1.1086 | 284/336 | 1.1278 |

- 2~8개에서 느린 두 조건은 선형 출력 8개(0.9979배), 희소 쿼리 6개(0.9912배)다. 둘 다 빠른 쌍은 6/12였다. 위치가 하나인 경우 선형 출력은 1/12쌍, 희소 쿼리는 4/12쌍에서만 앞섰다.
- 가장 큰 차이가 난 희소 출력은 작은 두 층의 가중치를 반복해서 읽었다. 캐시 재사용 여건과 층 수가 전체 40층의 실행과 다르다. 실제로는 희소 어텐션이 열 층이고 선형 어텐션이 서른 층이다.
- 첫 실행은 CLI 옵션 그룹이 측정 함수와 같은 이름이라 측정 전에 중단됐다. 이름을 분리하고 인자 검사와 GPU 테스트를 다시 거친 후 측정했다.

### 실제 검증 폭에 맞춰 본 투영 시간의 추정치

[이전 어텐션 실험](gb10-01/attn-proj/experts.json)의 C 조건 48회에서 초안을 검증한 9,652회 중 4,696회(48.7%)가 두 위치였다. 남은 공간이 하나뿐이었던 단독 진행 18회는 제외했다. 폭별 출현 횟수와 해당 층 수를 위의 층당 중앙값에 곱해 더하면, 네 연산 합계는 84.93 → 80.93초(1.0494배)로 추정된다. 희소 출력을 빼면 80.76 → 77.96초(1.0360배)다. 네 경로가 차지하는 시간이 서로 달라서 28개 조건에 같은 비중을 준 수치보다 작다.

이 계산은 이전 실험의 검증 횟수에 독립 측정한 커널 시간을 대입한 것이다. 캐시 경쟁, 프리필, 다른 연산은 포함하지 않는다. 전체 모델에 대한 판단은 아래 교차 실험을 따른다. 다음 명령은 이 문서가 있는 폴더에서 두 추정치를 다시 구한다.

```bash
python -BES - <<'PY'
from collections import Counter
import csv, json
from pathlib import Path

root = Path("gb10-01")
runs = json.loads((root / "attn-proj/experts.json").read_text())["runs"]
rows = list(csv.DictReader((root / "attention-tiles/vectors/summary.csv").open()))
samples = [s for r in runs if r["method"] == "C" for s in r["public"]["samples"]]
counts = Counter()
for s in samples:
    for proposals, accepted, n in s["checked"]:
        counts[proposals + 1] += n
print(len(samples), counts, sum(counts.values()), sum(s["single_steps"] for s in samples))
layers = dict(qkv_z=30, out_proj=30, q_proj=10, o_proj=10)
for excluded in (None, "o_proj"):
    a, b = (
        sum(float(r[key]) * counts[int(r["positions"])] * layers[r["operation"]]
            for r in rows if r["operation"] != excluded) / 1e6
        for key in ("scalar_us", "vector_us")
    )
    print(excluded, round(a, 2), round(b, 2), round(a / b, 4))
PY
```

## 전체 모델 실험

[실행 코드](../../kernels/gb10-qwen4-lowbit/expert_run.py) · [검증 코드](../../kernels/gb10-qwen4-lowbit/expert_check.py)

| 조건 | 전문가 벡터 읽기 | 어텐션 벡터 읽기 |
| --- | --- | --- |
| A | 끔 | 끔 |
| B | 켬 | 끔 |
| C | 켬 | 켬 |
| D | 끔 | 켬 |

**A → D가 주 비교다.** 기존 지수 공유 전문가를 유지하고 어텐션만 변경하는 효과다. B → C는 전문가도 벡터로 읽을 때의 어텐션 효과다. A → B와 D → C는 전문가를 바꾸는 효과, A → C는 둘을 동시에 바꾼 효과로 기록한다.

- 40층 Qwen4-35B-A3B의 배치 1, 2,048칸 캐시, W4 선별과 BF16 최종 선택, 프리필용 사본, 게이트·라우터·K/V, 최대 7개를 제안하는 W1A8 검색과 W8A8·W4A8 MTP를 고정한다. 모든 조건에서 QKV와 Z를 함께 계산한다.
- A B C D D C B A 순서로 실행한다. 공개 12문항에 태그 두 개씩을 붙인 24개 요청에 매번 새 문맥에서 최대 512토큰을 생성한다. 각 조건에서 디코딩 토큰 수의 합을 디코딩 시간의 합으로 나눈다. 첫 토큰을 포함한 값과 요청별 첫 토큰 지연 중앙값도 기록한다. 모델 준비 및 재배열 시간은 제외한다.
- 각 조건에서 기존 짧은 입력과 코드의 전체 어휘 로짓, 생성 ID, 캐시를 원본과 대조한다. 공개 요청 192회는 원본 ID의 해시와 길이, 종료 사유를 비교한다. 같은 MTP 초안의 제안·검증·채택 통계도 대조한다. C를 다시 만들고 가중치와 자연 종료, 한국어 선택지 및 JSON 형식을 점검한다.
- 하드웨어 하나에서 반복한 결과다. 같은 문항을 다시 실행하거나 태그를 바꾼 관측값을 독립 표본으로 세지 않는다.

## 실행

[공통 환경 설정](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)을 따르고 비어 있는 결과 경로를 사용한다. `PRIOR`는 이전 기본 디코더 실험 폴더다. 기존 명령에 `--rust-vector-attn`과 `--rust-vector-experts`를 각각 추가할 수 있다. 실험용 플래그는 `lossless-plus`의 스트림 디코더 전용이다.

```bash
cd kernels/gb10-qwen4-lowbit
python attention_tiles.py --vectors "$CKPT" "$TILES" --records "$RECORDS"
python -BES attention_tiles_check.py --vectors "$TILES" --records "$RECORDS" --write --git
python expert_run.py --vectors "$CKPT" "$RECORDS" "$PRIVATE" "$PRIOR" "$SUITE" "$RUN"
python -BES expert_check.py --vectors "$RUN" --records "$RECORDS" --prior "$PRIOR" --write --git
```
