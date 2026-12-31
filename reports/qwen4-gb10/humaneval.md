# Qwen 4가 작성한 Python 코드의 정답률과 속도

[커뮤니티 비교](community.md) · [문제별 공개 답변 재채점 기록](gb10-01/humaneval/swift.json) · [채점 코드](../../kernels/gb10-qwen4-lowbit/humaneval_grade.py)

## 공개된 Swift 답변 164개 재채점

[Swift Qwen4의 GB10 실험](https://forums.developer.nvidia.com/t/swift-qwen4-35b-a3b-q8-134-67-tok-s-on-nvidia-spark-highest-quality/392785)에서 공개한 [원문](https://huggingface.co/Jlfn/Swift-Qwen4-35B-A3B-GGUF/blob/c299d86c8e1a1ab66c9732c990ac2265c01f3455/codebench/swift_humaneval_raw.jsonl)을 내려받아 EvalPlus로 함수를 추출하고 테스트했다. **기본 144/164개(87.80%), 추가 테스트까지 모두 통과 138/164개(84.15%)**다. 추출된 코드와 기본·추가 판정이 [제출본](https://huggingface.co/Jlfn/Swift-Qwen4-35B-A3B-GGUF/blob/c299d86c8e1a1ab66c9732c990ac2265c01f3455/codebench/swift_humaneval_samples.jsonl) 및 [공개 판정](https://huggingface.co/Jlfn/Swift-Qwen4-35B-A3B-GGUF/blob/c299d86c8e1a1ab66c9732c990ac2265c01f3455/codebench/swift_humaneval_eval_results.json)과 164문항 모두 같았다. 빈 함수 추출과 시간 초과는 없었다.

| 기본 판정 | 추가 통과 | 추가 실패 | 합계 |
|---|---:|---:|---:|
| 통과 | 138 | 6 | 144 |
| 실패 | 1 | 19 | 20 |

HumanEval+는 양쪽을 통과해야 맞힌 것으로 센다. 추가만 통과한 1개를 포함하면 정답률이 부풀려진다. [문제 v0.1.10](https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz)에 기본 입력 1,570개와 추가 입력 122,683개가 있다. 실패가 확정되면 해당 묶음에서 멈춘다. 채점 전에는 각 문항의 모범 답안이 두 묶음을 통과하고 빈 프로그램은 모두 실패하는지 검사했다. 이 대조군에서 PyPI EvalPlus 0.3.1이 `HumanEval/32`의 올바른 다항식 근도 오답으로 처리했다. [상류 수정](https://github.com/evalplus/evalplus/blob/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e/evalplus/eval/__init__.py#L186-L191)에 맞춰 성공 판정과 진행 횟수 기록 두 줄을 적용하고 모듈 SHA-256을 고정했다.

### 짧은 코드 134.67토큰/초의 조건

[공개 설정과 원자료](https://huggingface.co/Jlfn/Swift-Qwen4-35B-A3B-GGUF/blob/c299d86c8e1a1ab66c9732c990ac2265c01f3455/README.md#measured-on-the-dgx-spark-gb10) 기준으로 별도 학습한 [Swift](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) Q8_0, K/V q8_0, DFlash2 Q8, 제안 7개, `p_min=0.5`, 누적 하한 0.30, 엔진 `f3174e6b5`를 썼다. 속도는 저자 측정값이고 여기에서 직접 반복한 부분은 채점이다.

| 생성 과제 | 토큰/초 | 초안 채택률 |
|---|---:|---:|
| 짧은 코드 `merge_intervals` | 134.67 | 91.23% |
| 짧은 산문 | 60.86 | 56.12% |
| [코드 문맥 1,875](https://huggingface.co/Jlfn/Swift-Qwen4-35B-A3B-GGUF/blob/c299d86c8e1a1ab66c9732c990ac2265c01f3455/speed-bench/swift_ctx.csv) | 136.27 | 94.55% |
| 코드 문맥 7,067 | 107.17 | 79.69% |
| [산문 문맥 8,449](https://huggingface.co/Jlfn/Swift-Qwen4-35B-A3B-GGUF/blob/c299d86c8e1a1ab66c9732c990ac2265c01f3455/speed-bench/swift_promessi.csv) | 44.30 | 47.22% |

저자는 K/V 행을 합치는 경로를 켰을 때 짧은 코드에서 채택률이 91.23%에서 80.31%로 떨어지고 greedy 출력이 달라져 `LLAMA_KV_ROWS_DISABLE=1`을 사용했다. 이 사례는 같은 모델에서 속도와 생성 ID를 함께 확인할 이유를 보여 준다. 991,329토큰 지점은 생성 16개만 재서 긴 출력 비교에서 제외한다.

코드 문맥 실험은 128개 greedy 생성이며, 채점용 답변은 thinking 없이 최대 512개, temperature 0.7, top_p 0.8, top_k 20, min_p 0, presence penalty 1.5로 한 번씩 생성했다. **134.67은 164문항 처리 속도로 사용할 수 없다.** 가중치·샘플링이 다른 실험 사이에서 정답률 차이를 특정 커널이나 압축 방식의 효과로 해석할 수도 없다.

## 재채점 방법

저장소 루트에서 실행한다. 첫 명령 두 개는 저장한 판정과 테스트를 CPU에서 확인한다. 답변을 실행하는 아래 단계는 격리된 전용 장비에서만 실시한다. 신뢰하지 않는 코드에 대해 컨테이너가 완전한 보안 경계임을 가정하지 않는다.

```bash
cd kernels/gb10-qwen4-lowbit
python -BES humaneval_check.py --git
python -BES test_humaneval.py

data=$(mktemp -d)
curl -fLsS https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz -o "$data/HumanEvalPlus.jsonl.gz"
hf download Jlfn/Swift-Qwen4-35B-A3B-GGUF --revision c299d86c8e1a1ab66c9732c990ac2265c01f3455 \
  README.md speed-bench/swift_{ctx,promessi}.csv \
  codebench/swift_humaneval_{raw.jsonl,samples.jsonl,eval_results.json} --local-dir "$data"
cp "$data"/speed-bench/*.csv "$data"/codebench/*.json* "$data/"
docker build --iidfile "$data/image" evalplus
python -BES humaneval_grade.py "$data" "$data/image" "$data/peer.json"
python -BES humaneval_check.py "$data/peer.json" --git
```

이미지 ID와 입력 해시를 기록한다. [컨테이너](../../kernels/gb10-qwen4-lowbit/evalplus/Dockerfile)는 채점 시 네트워크·호스트 디렉터리 공유·GPU 없이 비특권 사용자, 읽기 전용 파일 시스템, 4GiB 메모리, CPU 2개 한도로 실행한다. 출력 원문은 재배포하지 않는다.
