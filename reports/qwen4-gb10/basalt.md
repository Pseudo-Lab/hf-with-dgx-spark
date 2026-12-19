# Qwen 4에서 로짓이 달라지면 어떤 차이가 생길까

[같은 계열의 공개 입력에서 생성 시간 비교](basalt-speed.md) · [전체 통계와 비교별 신뢰구간](gb10-01/basalt-quality/summary.json) · [가중치 대조](gb10-01/basalt-quality/revisions.json) · [채점 코드](../../kernels/gb10-qwen4-lowbit/basalt_score.py) · [자유 생성 450문항](lane-tables.md#단일-값-복원표로-450문항-전체-평가)

**원본과 같은 결과가 필요할 때는 무손실 경로를 쓴다.** GB10 한 대에 Qwen4-35B-A3B 텍스트 모델 전체를 올려 Transformers 원본과 KREW 무손실 경로를 비교했다. 대화 410개, 프롬프트를 포함한 264,336개 위치, 위치마다 어휘 248,320개다. **BF16 로짓 65,639,915,520개의 원시 바이트**를 대화별로 SHA-256에 넣었다. 410쌍 모두 일치했다. 네 가지 저비트 모델은 각각 410쌍 전부에서 해시가 달랐다. 이 비교는 해당 장치와 빌드에서 검증한 입력에 한정한다.

이 실험에서는 기존 대화의 다음 토큰을 계속 공급한다. 앞부분에서 다른 답을 골라도 뒷부분의 입력은 똑같다. 이렇게 해야 첫 토큰의 변화가 다음 입력을 바꾸는 효과와 각 위치에서 생기는 확률 차이를 구분할 수 있다. MTP 제안기와 어휘 축소는 쓰지 않았다. 실제 생성 경로의 첫 토큰부터 EOS까지의 차이는 [별도 비교](answer-changes.md)를 참조한다.

## 같은 공개 답변에서 다음 토큰을 얼마나 비슷하게 고를까

[공개 BF16 분포](https://huggingface.co/datasets/jesdga/basalt-quality-v2/tree/0213ca223ffee2d55c5059f597eb51868a8d8585/qwen4-35b-a3b)의 1위 토큰을 기준으로 답변 201,448개 위치를 비교했다. 1위가 같을수록, KL이 0에 가까울수록, 상대 퍼플렉서티(PPL)가 1에 가까울수록 기준을 더 잘 재현한다. 마지막 열만 **별개의 자유 생성 시험**이다. 점수나 표준오차를 서로 합치지 않는다.

| 동일 기기에서 실행한 모델 | 1위 일치 수 | 일치율 | 대화별 95% 구간 | 공개 방식 KL | 하한 없는 KL | 상대 PPL | 정답 / 450 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Transformers BF16](gb10-01/basalt-quality/reference.json) | 193,799 | 96.20% | 95.87–96.52% | 0.02828 | 0.02832 | 1.00041 | 306 |
| [KREW 무손실](gb10-01/basalt-quality/lossless-plus.json) | 193,799 | 96.20% | 95.87–96.52% | 0.02828 | 0.02832 | 1.00041 | 306 |
| [Channel4](gb10-01/basalt-quality/channel4.json) | 186,248 | 92.45% | 91.89–93.00% | 0.09516 | 0.09539 | 1.07384 | 313 |
| [복원표 3.5비트](gb10-01/basalt-quality/packed3.json) | 184,099 | 91.39% | 90.74–91.99% | 0.12518 | 0.12551 | 1.10908 | 317 |
| [순환 W3](gb10-01/basalt-quality/ring-mid.json) | 182,679 | 90.68% | 89.96–91.34% | 0.14540 | 0.14584 | 1.13295 | 310 |
| [복원표 2.5비트](gb10-01/basalt-quality/packed2.json) | 173,739 | 86.25% | 85.25–87.18% | 0.29653 | 0.29810 | 1.33890 | 292 |

- **높은 정답 수와 원본 재현은 다른 기준이다.** [3.5비트](lane-tables.md)는 별도 시험에서 317개를 맞혔다. BF16이 틀린 문제를 29개 맞히고, 맞힌 문제를 18개 놓쳤다. 450개 중 원본과 출력 전체가 같았던 문항은 139개다. 이 방식의 공개 분포 일치율은 91.39%였다. 저비트 중 공개 분포를 가장 가깝게 재현한 것은 [Channel4](quantization.md)였다.
- 3.5비트는 W3보다 1,420개 더 일치했다. 대화를 짝지어 다시 뽑았을 때 일치율 차이는 +0.70%p(95% 구간 +0.58~+0.84), KL 차이는 −0.02022(−0.02345~−0.01737)였다. Channel4가 W3보다 높았던 일치율 차이는 +1.77%p(+1.60~+1.95)였다.
- **캘리브레이션 없이** 원본 가중치로 복원표·스케일을 구했다. 공개 답변이나 그 활성값으로 이를 학습하지 않았다. 2.5·3.5비트는 전문가 기호와 8개당 표 번호의 비용이다. 전체 모델의 모든 텐서를 그 폭으로 저장한 것은 아니다. [분모를 통일한 용량 비교](file-budgets.md)를 함께 본다.

### 외부 GB10 결과

[Maniekang이 공개한 Basalt 0.7.2 측정](https://huggingface.co/datasets/Maniekang/dgx-spark-qwen4-35b-basalt-bench/blob/e3d5d2b2469e3adc6630a9978a3bb1553df9b1d2/README.md)은 같은 규모의 답변 위치에서 다음 수치를 보고했다. 원자료의 라이선스는 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)이며, 표에서 필요한 지표만 재배열했다. KREW가 Basalt를 재실행한 결과는 아니다.

| 공개 패키지 | 1위 일치율 | 평균 KL | 상대 PPL |
|---|---:|---:|---:|
| NVFP4 | 93.61% | 0.0718 | 1.0467 |
| MXFP8 | 95.42% | 0.0391 | 1.0118 |

최고의 로컬 저비트 결과인 Channel4도 위 NVFP4보다 1.16%p 낮았다. 이 비교에서는 정확도 우위를 주장할 수 없다. 공개 실험은 INT8 KV, RAM의 PLE와 Basalt 전용 패키지를 썼다. 가중치 구성, KV 자료형, 백엔드와 동점 처리 등이 달라 차이 전체를 한 커널이나 비트 수에 돌릴 수 없다.

## 원본끼리도 1위가 바뀌는 이유를 좁히기

[공개 답변과 상위 확률을 만든 환경](https://huggingface.co/datasets/jesdga/basalt-quality-v2/blob/0213ca223ffee2d55c5059f597eb51868a8d8585/README.md)은 RTX PRO 6000 Blackwell의 vLLM `d0635b71`, PyTorch 2.14.0 및 Triton MoE다. KREW의 기준은 GB10, Transformers, PyTorch 2.14.1+cu130이다. 공개 1위와 로컬 원본의 선택이 다른 7,649개 위치 중 **768개는 공개 선택도 로컬에서 공동 1위**다. 로컬에서는 가장 작은 ID를 골랐다. 동점까지 포함하면 194,567개가 일치한다. 남은 6,881개 차이를 특정 연산의 반올림 탓으로 단정할 정보는 없다.

[공개 체크포인트](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920)와 [로컬 체크포인트](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)의 인덱스와 33개 가중치 파일별 LFS 해시를 대조했다. 해시가 같은 30개는 한 번씩 읽고, 다른 3개는 두 버전을 모두 검증했다. 총 1,466개 텐서의 이름·자료형·모양·내용을 묶음별로 비교했다. [이전 3개 파일 대조](biltiq.md#모델과-입력)도 같은 결론이었다.

| 텐서 | 개수 | 원본 바이트 | 다른 텐서 |
|---|---:|---:|---:|
| 텍스트와 출력 헤드 | 1,102 | 111,036,131,864 | 0 |
| 비전 | 333 | 893,142,496 | 0 |
| 별도 MTP 가중치 | 31 | 1,717,249,536 | 31 |

따라서 텍스트 본체의 가중치 변경으로 위 차이를 설명할 수 없다. 두 모델의 **MTP를 쓰지 않는** 이 비교에 한해서다. 공개 원본과의 KL에서 로컬 원본의 KL을 빼도 순수 양자화 KL이 되지 않는다.

## 채점과 재현

1. 대화 417개 중 공개 실행의 문맥 상한 5,120을 적용해 7개를 제외했다. 남은 대화에서 가장 긴 입력은 1,570토큰이다. 각 대화에서 위치 `j`의 출력으로 `j+1`의 토큰이 assistant인 경우만 채점한다. 문맥을 대화 사이에 공유하지 않는다.
2. [Basalt 채점 구현](https://github.com/jesdga95/basalt/blob/c696074aa19b348df8efcdf2ce5da31f3a61293e/src/program/quality_suite.cpp#L630-L697)의 규칙을 독립 구현했다. 공개 기준의 상위 토큰(누적 확률 1 − 10⁻⁶까지, 최대 256개)과 나머지 한 묶음으로 KL을 계산한다. 로컬 상위 256개 밖의 기준 토큰은 로컬 256위의 로그 확률을 하한으로 둔다. 단, 실제 다음 토큰에는 실제 값을 쓴다. 나머지 묶음의 분모는 10⁻¹² 이상으로 제한한다. 하한 없는 열은 기준에 포함된 각 토큰의 로컬 값을 직접 쓴다. 둘 다 248,320개를 각각 더한 KL과 다르다.
3. 공개 기준에 실제 답변 토큰이 포함된 **201,447개**에만 음의 로그 가능도 차이를 평균해 지수화한다. 기준에서 사라진 한 위치는 상대 PPL에서만 제외했다. 대화 410개를 복원 추출하고 여섯 설정에 같은 표본을 적용했다. 2,048회씩 토큰 가중 통계를 다시 계산한 백분위 구간이다. 모델을 반복 학습해 얻은 변동폭은 아니다.
4. [실행기](../../kernels/gb10-qwen4-lowbit/basalt_quality_run.py)는 매번 한 모델만 올린다. KREW 무손실은 CPU를 거치는 n-gram 조회와 손실 없는 가중치 읽기를 사용한다. 2.5·3.5비트는 40층 × 상향·하향 80개 행렬의 압축 해시와 실행 경로를 검사한다. 원문, 출력 토큰, 원시 로짓과 모델은 저장소에 올리지 않는다.

저장소의 `kernels/gb10-qwen4-lowbit`에서 다음 명령으로 모델 없이 검산할 수 있다. 원시 로짓을 재계산하려면 그 아래 절차가 필요하다.

```bash
python -BES basalt_weights.py
python -BES test_basalt_weights.py
python -BES basalt_quality_check.py --git
python -BES test_basalt_quality.py
```

GPU 재실행은 [빌드와 모델 준비](../../kernels/gb10-qwen4-lowbit/README.md), `ring-mid.safetensors`와 `channel4.safetensors`가 있는 `PRIV`, [복원표의 기준 기록](lane-tables.md)이 필요하다. `INPUTS`의 기본 예시는 저장소의 `reports/qwen4-gb10/gb10-01`이다. `CKPT`는 로컬 리비전의 원본 모델 경로다. 실행 중에는 모델과 임시 파일용 공간을 남겨 둔다. `WORK`는 비공개 작업 폴더다.

```bash
INPUTS=../../reports/qwen4-gb10/gb10-01
PUBLIC="$WORK/basalt-reference"
RESULT="$WORK/basalt-quality"
hf download jesdga/basalt-quality-v2 --repo-type dataset \
  --revision 0213ca223ffee2d55c5059f597eb51868a8d8585 --local-dir "$PUBLIC" \
  qwen4-35b-a3b/corpus.jsonl qwen4-35b-a3b/ref_qwen4_35b_assistant.safetensors
python -BES basalt_reference.py "$PUBLIC"
for profile in reference lossless-plus ring-mid channel4 packed2 packed3; do
    python basalt_quality_run.py "$CKPT" "$PRIV" "$INPUTS" "$PUBLIC" "$RESULT" "$profile"
done
python -BES basalt_quality_check.py "$RESULT" --inputs "$INPUTS" --git --write
```

가중치 대조를 직접 반복하려면 이전 리비전에서 차이가 난 파일과 인덱스만 추가로 받는다. `--hub`는 두 리비전의 파일별 해시를 Hub에서 확인한다.

```bash
OLD="$WORK/prior"
hf download Qwen/Qwen4-35B-A3B --local-dir "$OLD" \
    --revision 849378c8db0d4537b7c6731738147378729d8920 \
    model.safetensors.index.json model-000{31,32,33}-of-00033.safetensors
python basalt_weights.py "$WORK/revisions.json" --hub --root "$CKPT" --prior "$OLD"
```
