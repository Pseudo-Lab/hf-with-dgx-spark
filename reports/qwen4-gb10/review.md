# Qwen 4 실험을 세 사람이 나눠 검토하는 방법

> [같은 공개 질문에 대한 최신 CUDA Rust 결과와 문항별 변화](public-panel.md)

[프리필과 디코딩의 GPU 시간](kernel-time.md) · [450개 입력의 정답 변화](answer-changes.md) · [전체 모델](stream.md) · [저비트](quantization.md) · [같은 장비에서 비교한 구현](matchup.md) · [원자료](gb10-01) · [전문가와 MTP의 교차 검증](experts-plan.md) · [검사 코드](verify.py) · [검증 도중 틀린 토큰을 넣은 실험](rollback.md)

[같은 450문항에 답한 18개 설정 비교](bloomery.md)에서 전체 속도와 정답 수를 먼저 확인한다. 저장소를 내려받았다면 [compare.html](compare.html)을 브라우저로 열고 [4비트 혼합 모델](blend4.md)까지 20개 중 두 설정을 선택한다. 문항별 정답 변화와 요청 완료 시간의 중앙값, P95, 오답에 쓴 시간까지 대조할 수 있다. 예를 들어 KREW W3와 Bloomery DFlash2는 정답 수가 같아도 서로 다른 60문항에서 한쪽만 정답이다. 같은 대상 가중치에서 다른 토큰을 고르는 원인은 [마지막 입력의 2×2 실험](bloomery.md#마지막-입력-토큰의-계산-경로를-맞춘-실험)에서 따로 확인했다. 화면의 데이터는 [요약표 검사](../../kernels/gb10-qwen4-lowbit/compare_paths.py)에서 원자료와 대조한다.

## 모델을 받기 전에 결과표 확인하기

저장소 루트에서 Python 3.12로 실행한다. 이 명령은 표준 라이브러리만 쓰고 GPU와 네트워크를 사용하지 않는다. 원자료를 고치거나 요약 파일을 덮어쓰지 않는다.

```bash
python3 -BES reports/qwen4-gb10/verify.py
```

전체 Git 이력이 있으면 실행 시점의 소스도 확인할 수 있다. 아래 명령은 빌드 커밋과 소스 해시를 기록한 검사에서 당시에 사용한 파일을 읽는다. 얕게 복제했거나 소스 압축 파일만 있다면 위 명령을 사용한다.

```bash
python3 -BES reports/qwen4-gb10/verify.py --git
```

초기 기준 추적과 GGUF 측정에는 실행별 Git 커밋이 없어 파일 해시를 직접 대조한다. 이때 `benchmark_model.py`에 한해 원본 `115e8dc`와 임시 디렉터리 생성을 옮긴 `8e5726e` 사이의 두 SHA-256만 별도로 연결했다. 나머지 파일과 다른 변경에는 해당하지 않는다. 원자료의 해시는 그대로 두었고 `--git`은 기준 커밋의 원본도 다시 읽는다.

검사기는 실패한 항목을 모두 표시하고 하나라도 실패하면 종료 코드 1을 돌려준다. 예를 들어 `gb10-qwen4-lowbit/matchup.py`가 실패하면 [비교 CSV](gb10-01/matchup.csv)와 각 행의 `record`가 가리키는 측정 파일부터 대조한다. [자동 생성 파일 표시](https://docs.github.com/en/repositories/working-with-files/managing-files/customizing-how-changed-files-appear-on-github)를 적용한 큰 기록도 저장소에서 열어 볼 수 있다.

기존 측정에서 어텐션, 가중치·캐시, 생성 추적, 부위별 민감도, 저비트 검정, 연산자, 외부 모델의 파일 목록, 전체 생성과 공개 질문의 요약치가 서로 맞는지 검사한다. 원본 로그가 실제 장비에서 생성됐다는 증명이나 모든 서술의 검증은 별도의 일이다. 모델 출력과 성능을 직접 확인하려면 다음 재현 실험을 진행한다.

## 독립 재현을 위한 역할 예시

먼저 [원소 두 개를 쓰는 예제](../../docs/verify-buffer)로 출력이 덮어써지는 경우를 확인할 수 있다. CPU에서도 실행된다. 세 사람이 같은 CLI를 쓴다면 각자 `shared`와 `independent` 사례의 판정을 기록해 비교한다.

[Hugging Face 공통 도구의 기여 검토](../../docs/hf-patches.md)에서는 모델 수치, 설치 호환성, 빌더와 배포를 독립적으로 확인한다.

| 맡을 영역 | 먼저 확인할 코드 | 같은 조건에서 확인할 결과 |
| --- | --- | --- |
| 원본과 어텐션 | [기준 모델](../../kernels/gb10-qwen4-lowbit/reference.py), [어텐션](../../kernels/gb10-qwen4-attention/README.md), [경계 입력](../../kernels/gb10-qwen4-lowbit/boundary.py) | 가중치와 버퍼의 비트, 각 위치의 전체 로짓, 거부 후 캐시 상태와 새 요청에서의 초기화 |
| 디코더와 속도 | [검증 블록](../../kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/target.py), [실행 절차](../../kernels/gb10-qwen4-lowbit/STREAM.md) | 초안이 없는 경로와 초안 사용 경로의 생성 ID 및 종료 조건, 첫 토큰 지연, 디코딩 속도, 요청 전체 시간 |
| 양자화와 답변 | [비트 배분](../../kernels/gb10-qwen4-lowbit/plans.py), [채점](../../kernels/gb10-qwen4-lowbit/grading.py), [평가 계획](evaluation-plan.md) | 같은 복원 가중치와의 비트 일치, 원본 모델과의 정오 변화, 종료 전에 잘린 응답 수와 오답에 쓴 시간 |

[W3와 P4의 동시 요청](packed-queue.md)은 세 단계로 검토한다. 원본과 어텐션 담당자는 프롬프트 정순·역순에서 각 캐시가 같은지, 디코더 담당자는 요청 재배정과 최종 토큰까지의 시간을, 양자화 담당자는 같은 파일 안의 로짓 일치와 원본 대비 답변 변화를 확인한다.

- [두 번째 장비에서 실행하기](../../kernels/gb10-qwen4-lowbit/README.md)를 따라 장비마다 별도 디렉터리에 기록한다. `gb10-01`은 한 대에서 나온 결과다. 같은 장비의 세 번 반복은 독립된 세 장비에 해당하지 않는다.
- 원본과 가중치가 달라지는 설정은 두 단계로 검토한다. 먼저 해당 저비트 가중치를 BF16으로 독립 복원하고 압축 경로와 대조한다. 이어서 원본 대비 품질 변화를 계산한다. 첫 번째 검사에 통과해도 두 번째 결과는 달라질 수 있다.
- 디코딩 속도를 비교할 때는 같은 프롬프트 ID, 생성 한도, 생각 모드, 배치, 접두어 재사용 여부와 측정 구간을 대조한다. 다른 모델의 결과는 생성 길이와 종료 사유를 같이 읽는다. 공개 질문에서 빠른 설정을 고른 뒤 같은 질문의 수치만으로 새 입력에서도 더 빠르다고 결론 짓지 않는다.
- 새 장비의 PR에는 커밋과 패키지 버전, 원자료 경로, 검증 명령과 결과, 가장 먼저 달라진 위치를 기록한다. 가중치와 모델 캐시, 계정 정보, 비공개 답안 파일은 로컬에 둔다.

[긴 입력 여섯 건](ranked-suffix.md)에서는 입력 수와 캐시 용량을 먼저 맞춘다. [32K 내적의 반례](index-order.md)를 통과했는지, 표에서 확인한 가속이 설명문에서도 있는지, 첫 토큰까지 걸린 시간을 포함했는지 각각 확인한다.

## CUDA Rust 패키지 점검

[고정한 원본 41개 파일](../../kernels/gb10-qwen4-lowbit/README.md#비교-전-입력-파일-확인)을 로컬에서 다시 읽어 같은 가중치와 호환 토크나이저인지 확인할 수 있다. 실물 검사는 GPU 벤치마크와 시간을 분리한다. 기본 기록 검사는 모델 없이 작은 가상 파일로 누락과 변조를 검사한다.

1. **어텐션 담당**은 [긴 입력과 검증 위치](../../kernels/gb10-qwen4-attention/PREFILL.md)에서 타일 경계, 미래 K·V 접근과 마스크 밖의 비정상 값을 확인한다. [비트 비교 테스트](../../kernels/gb10-qwen4-attention/tests/test_suffix.py)는 같은 CUDA 그래프를 다른 길이로 재생한다.
2. **디코더 담당**은 [실행 가이드](../../kernels/gb10-qwen4-lowbit/CUDA-RUST.md)에 따라 빌드하고, 생성 ID만 확인한 기록과 전체 로짓·캐시가 있는 검증 기록을 구별한다. 토큰 검증과 프리필 중 각각 어느 경로를 바꿨는지 확인한다.
3. **양자화 담당**은 [초안 전용 투영](../../kernels/gb10-binary-draft/README.md)과 [모델 자체를 압축](trellis-plan.md)한 경우를 구별한다. 같은 정답 수라도 문항별로 달라진 방향과 개수를 별도로 확인한다.

세 사람이 함께 [전문가 행렬 교차 측정](experts-plan.md)과 [후보 길이와 정밀도를 바꾼 실험](wide-plan.md)의 대조군을 구분한다. 두 번째 실험은 프리필 사본이 있으며 지수 복원 코드도 다르다. 후보 정책의 효과는 같은 실험 안의 A와 B로 계산한다.

[커널의 실제 출력이 보존되는지](../../docs/hf-benchmark-output.md)부터 확인한다. 기준 함수가 같은 메모리에 정답을 쓰면 비트 검사만으로는 틀린 커널을 가려내지 못한다. [설치본의 CPU 재현 명령](../../docs/hf-benchmark-output.md#설치된-패키지로-cpu에서-바로-재현하기)은 `python -B docs/reproduce_hf_output.py`다. PyTorch 없이 결과만 보려면 `python3 -BES docs/check_hf_output_records.py`로 480건의 결함 주입 및 정상 대조 기록을 확인하고, 메모리를 함께 쓰는 경우와 분리한 경우를 비교한다.

[HF 벤치마크의 비트 검사](../../docs/hf-benchmark-bits.md)는 네 패키지로 실행한다. 초기 13개와 투영·어휘 선택을 더한 19개의 기록을 분리한다. CLI의 허용오차 검사에서 통과하는 한 단계 차이를 만든 뒤 패치가 이를 잡는지 확인한다. [패키지 기록 검사기](../../docs/check_hf_benchmark.py)는 기본 인수로 39건, `--projections`로 57건을 확인한다. 세 CLI 환경에서 벤치마크 스크립트의 해시와 측정 코드의 커밋을 확인한다. `--git`을 빼면 측정 시점의 소스 대조는 생략한다.

[기본 설정과 묶음 옵션 대조](../../kernels/gb10-qwen4-lowbit/README.md#네-패키지의-cuda-rust-조합으로-확인하기)로 각자의 장치에서 한국어·영어 두 답변을 먼저 검사할 수 있다. `--chat`은 채점 결과를 다시 추론하지 않고 출력 파일만 확인한다. 원본과의 비트 대조에는 같은 절의 별도 모델 카드 검사를 쓴다.

[Hub 형식의 기록을 읽는 검사](../../docs/hf-benchmark-reader.md)는 서로의 GB10 측정 파일을 전달하기 전에 로컬에서 할 수 있다. 파일 형식을 바꿨을 때 같은 기록을 비교한 결과는 `unchanged`여야 한다. 동일한 기록을 두 장치의 독립 결과로 세지 않는다.

같은 소스를 사용했는지는 로컬에서 다음 명령으로 확인할 수 있다. 두 번째 명령에는 빌드 디렉터리, 지정한 Rust 도구 체인과 CUDA `ptxas`가 필요하다. 같은 파일을 다시 만들었다는 사실만으로 GPU에서 같은 출력이나 속도가 보장되지는 않는다.

```bash
cd kernels/gb10-qwen4-lowbit
python3 -BES check_ptx.py
python3 -BES check_ptx.py --build --recompile
```

[허깅페이스 배포 전 검사](../../docs/hf-snapshot.md)는 같은 커밋으로 빌드한 네 패키지를 빈 오프라인 캐시에 넣어 `get_kernel`로 읽는다. 로그인과 업로드가 필요 없다. `--files-only`는 기존 빌드가 있을 때 GPU 없이 해시와 파일 구성을 확인한다.

문서 편집 검증에는 [입력문 재사용 실험](prompt-lookup.md)을 참고하세요. `python -BES lookup_check.py --git`에서 제안한 입력 위치, 거절 경계, 채택한 토큰과 원본 캐시를 대조하고 `python -BES ranked_chart.py --lookup`으로 그림을 확인합니다.
