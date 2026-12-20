# 새 한국어 과목에서도 정답 수 차이가 유지되는가

이전 450문항을 여러 방식으로 풀어 본 뒤, 정답 수 증가가 한국어 객관식에 몰린 설정을 골랐다. 같은 문항으로 선택과 검증을 계속하면 우연히 잘 맞는 설정이 유리해진다. 여기서는 **다른 과목에서 가져온 1,000문항의 목록과 두 비교를 추론 전에 고정**한다. 이 표본은 10개 과목을 같은 비중으로 비교하기 위한 것이다. 전 과목의 난도나 실제 사용자 요청을 대표하지는 않는다.

[입력 목록과 검증용 해시](gb10-01/new-subjects/selection.json) · [선정 코드](../../kernels/gb10-qwen4-lowbit/new_subjects.py) · [중복 및 변조 검사](../../kernels/gb10-qwen4-lowbit/test_new_subjects.py) · [기존 평가](holdout.md)

## 모델이 보기 전에 정한 조건

- 원본은 [Qwen4-35B-A3B의 고정본](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8)이다. 텍스트 디코더 40개 층, 배치 1, 생각 모드 끔, 최대 32개 생성, EOS에서 중단, 매번 새 문맥으로 실행한다. 네 설정에서 같은 입력 ID를 사용한다. 가중치를 만드는 단계에 질문·정답·활성값을 넣지 않는다.
- `reference`는 Transformers BF16, `lossless`는 원본 BF16 비트를 복원하는 CUDA Rust 경로다. 두 경로의 생성 토큰열, 전체 어휘의 FP32 로짓과 종료 시점의 캐시를 문항별로 원시 바이트 해시로 대조한다. 하나라도 다르면 이 표본에서 무손실 검증 실패로 보고한다. 속도 측정 중에 원본을 다시 실행해 값을 고치지 않는다.
- `parity`는 8개 가중치에 31비트를 쓰는 짝수 패리티 표와 3비트 n-gram, `packet`은 84개 기호 중 5개를 32비트에 담는 Walsh 표와 2비트 n-gram이다. 각각 **전체 텍스트 모델의 평균이 4비트, 3비트 이하**인 설정이다. 같은 고정 표와 가중치로 재생성한다. 이 둘은 손실 양자화다. BF16과 일치한 문항 수와 정오가 바뀐 두 방향을 함께 보고한다.
- **주 평가는 실제 생성 답안**이다. [기존 채점기](../../kernels/gb10-qwen4-lowbit/grading.py)로 첫 비어 있지 않은 줄의 시작에서 A~D 하나를 읽는다. 판독 불가는 오답이다. 첫 토큰 자체와 첫 단계 A~D 로짓만으로 채점한 결과는 원인을 살피는 보조 지표다.
- 주 비교는 `parity` 대 `reference`와 `packet` 대 `reference` 두 개다. 같은 문항에서 한쪽만 맞힌 개수로 양측 정확 McNemar 검정을 하고 두 검정에 Holm 보정을 적용한다. 유의수준은 5%다. 과목마다 100문항씩 짝을 유지해 복원 추출한 8,192회 결과로 각각 97.5% 구간도 제시한다. 난수 시드는 74119다. 과목별 차이는 설명용이다. 차이가 유의하지 않아도 품질 동등성을 선언하지 않는다.
- 속도는 별도의 ID 전용 생성에서 잰다. 예열 후 문항을 순서대로 한 번씩 생성하고 결과를 앞의 검증 실행과 대조한다. 모델 로드·변환·토큰화·그래프 준비와 사후 검사는 시간에서 뺀다. 입력 처리와 첫 토큰을 포함한 전체 완료 시간, 총 생성 토큰 수, 분당 정답 수를 같이 본다. 총 토큰 수가 다를 수 있고 프로세스 순서도 고정이므로 모델 간 작은 속도 차이는 탐색적 결과로 남긴다.

## 문제를 고른 방법

[HAERAE-HUB의 KMMLU 고정본](https://huggingface.co/datasets/HAERAE-HUB/KMMLU/tree/d61b3f19e552c576bf5960dd24289763edc36a88)에서 전자공학, 패션, 측량, 실내건축, 경영, 마케팅, 재료공학, 정치·사회, 심리, 사회복지를 골랐다. [KMMLU 논문](https://arxiv.org/abs/2402.11548)과 [데이터 카드](https://huggingface.co/datasets/HAERAE-HUB/KMMLU)에서 출처와 이용 조건을 확인할 수 있다. 문제 원문과 정답표는 포함하지 않는다.

1. 이전 다섯 과목의 시험 파일에 있는 질문 본문 전체를 중복 제외 목록에 넣는다. 보기의 순서가 바뀌어도 질문이 같으면 제외한다. 중복 판정에는 유니코드 NFKC, 영문 대소문자 통일, 공백 제거를 사용한다. 실제 입력에는 원문을 쓴다.
2. 과목별로 `krew/gb10/kmmlu/new-subjects/74119/과목명/행번호`의 SHA-256 오름차순으로 살핀다. 행 번호는 헤더 다음부터 0으로 센다. 질문이나 보기가 비었거나 보기가 서로 같으면 건너뛴다. 앞서 채택한 다른 과목의 질문까지 제외한다. 정답이나 모델 출력은 선택 기준에 들어가지 않는다.
3. 과목마다 100개를 고른 뒤 원본의 행 순서로 배열했다. 토크나이저를 통과한 길이는 **78~315토큰**이다. 1,000개 ID열의 지문은 모두 다르다. 이 검사는 사전학습 데이터와의 중복이나 표현이 다른 유사 문항을 판별하지 않는다.

## 추론 없이 확인하는 방법

세 사람이 독립적으로 검토할 때 한 명은 아래 명령으로 원본에서 입력을 다시 만들고, 다른 한 명은 커널의 비트 일치를 확인하고, 나머지 한 명은 채점 및 시간 집계를 확인할 수 있다. 저장소 루트에서 표준 라이브러리만으로 목록과 선정기 검사를 실행한다.

```bash
cd kernels/gb10-qwen4-lowbit
python -BES new_subjects.py
python -BES test_new_subjects.py
```

실제 입력과 정답표의 해시를 다시 계산할 때는 [로컬 모델 준비](../../kernels/gb10-qwen4-lowbit/README.md#첫-실행)를 마치고 `CKPT`에 같은 토크나이저가 있는 스냅샷을 지정한다. 아래 명령은 같은 폴더에서 실행한다. 원본 CSV 15개를 받은 후의 검사는 CPU에서 오프라인으로 동작한다.

```bash
hf download HAERAE-HUB/KMMLU --repo-type dataset \
    --revision d61b3f19e552c576bf5960dd24289763edc36a88 \
    data/{Computer-Science,Information-Technology,Education,korean-history,math}-test.csv \
    data/{Electronics-Engineering,Fashion,Geomatics,Interior-Architecture-and-Design,Management}-test.csv \
    data/{Marketing,Materials-Engineering,Political-Science-and-Sociology,Psychology,Social-Welfare}-test.csv
HF_HUB_OFFLINE=1 python -B new_subjects.py --checkpoint "$CKPT"
```

고정한 목록 전체의 지문은 `efd3e7cfaffc5d60fce367e70d7689539a740b62cb650cdae04e8531264aef7f`다.
