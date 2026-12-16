# 오프라인에서 KREW 게이트가 없을 때 Qwen 4는 어떻게 동작하나

[상위 이슈 #1108](https://github.com/huggingface/kernels/issues/1108) · [커뮤니티의 수정 PR #1110](https://github.com/huggingface/kernels/pull/1110) · [독립 검사 코드](check_hf_fallback.py) · [기록 변조 검사](test_hf_fallback.py) · [기존 모델 연결 시험](hf-snapshot.md#transformers의-rmsnormgated-매핑)

**캐시에 있는 전용 게이트를 쓰다가 빠진 버전을 요청하면, 복귀를 허용한 경우에만 원래 Transformers 연산으로 돌아갔다.** 같은 모델에 다시 유효한 버전을 지정하면 30개 게이트 모두 KREW 커널을 사용했다. [허깅페이스에 올라온 수정안](https://github.com/huggingface/kernels/commit/bccc5c204acb2857c29608d1b6d9219afe182446)을 가져와 시험했다. 이 저장소에서 기여할 부분은 Qwen 4 회귀 시험과 결과다.

## 두 소스 버전의 차이

[수정 전 20개 조건](../reports/qwen4-gb10/gb10-01/hf-fallback/stock.json) · [수정 후 같은 조건](../reports/qwen4-gb10/gb10-01/hf-fallback/upstream.json)

[원본](https://github.com/huggingface/kernels/tree/668d09cb75f62ddd58ee01199b2d058562ac8bd1)에서는 오프라인 버전 조회 중 발생한 `ValueError`가 계층의 파일 누락 처리에 도달하지 않았다. 수정안은 오프라인에서 참조를 찾을 수 없는 경우만 별도 예외로 구분한다. 잘못된 캐시까지 무시하는 일은 없어야 한다.

CPU에서는 Qwen 4의 실제 게이트 클래스 30개에 합성 BF16 입력을 사용했다. 임시 캐시에서 다섯 상태와 네 정책을 교차했다. 표에는 정책과 캐시의 조합 수를 표시했다.

| 캐시 상태 | 정책 | 원본 | 수정 후 |
| --- | --- | --- | --- |
| 비어 있음, v1만 있을 때 v2 번호 요청, 같은 상태에서 v2 이름 요청 | `ALL` 또는 `CANNOT_LOAD` | 6개 오류 | 6개 원래 연산, 출력 비트 일치 |
| 같은 세 상태 | `DEFAULT` 또는 `NONE` | 6개 오류 | 6개 오류 |
| 잘못된 커밋 ID를 담은 v2 또는 main | 네 정책 모두 | 8개 오류 | 8개 오류 |

## GB10 전체 모델에서 같은 인스턴스 전환

[실행 기록](../reports/qwen4-gb10/gb10-01/hf-fallback/full.json) · [원본 Transformers가 만든 기준 해시](../reports/qwen4-gb10/gb10-01/hf-mapping.json) · [커널 네 개의 소스](https://github.com/Pseudo-Lab/hf-with-dgx-spark/tree/d2a06183ef6c322ce4953f1ba9c70b2e116847f4/kernels)

수정한 라이브러리에서 `Qwen/Qwen4-35B-A3B`의 텍스트 디코더 40개 층을 한 번 로드했다. `HF_HUB_OFFLINE=1`로 전용 임시 캐시를 사용했다. 로컬에 준비한 `huggingface-KREW/gb10-rmsnorm-gated` v1을 허용 목록에 넣고 v2는 비워 뒀다. 매핑 변경에는 `CANNOT_LOAD`를 사용했다. 모델을 다시 읽거나 다른 요청의 캐시를 재사용하지 않고 매번 같은 입력 ID 세 개에서 새로 시작했다.

| 순서 | 선택 | 전용 게이트로 바뀐 층 | 전용 커널 호출 | 원본과 출력 일치 |
| ---: | --- | ---: | ---: | --- |
| 1 | 기본 Transformers | 0 | 0 | 일치 |
| 2 | 로컬 v1 | 30 | 960 | 일치 |
| 3 | 없는 v2 | 0 | 0 | 일치 |
| 4 | 로컬 v1 재시도 | 30 | 960 | 일치 |

회당 생성 ID 32개, FP32 로짓 7,946,240개, 처리 후 점수, 게이트의 BF16 출력 4,177,920개, 최종 캐시 원소 17,155,360개의 해시를 비교했다. v2가 빠진 경우에는 모든 게이트에서 원본 메서드가 복원됐는지도 확인했다. KREW 연산 내부에서 기준값을 다시 구하면 검사에 실패하도록 구성했다. 이 결과는 짧은 입력 한 건의 전환 시험이며, 기본 정책을 바꾸거나 속도 개선을 측정한 실험은 아니다.

## 재현

저장소 기록은 Python 표준 라이브러리로 검사한다. `--git`은 전체 Git 이력을 읽어 빌드 당시 파일을 확인한다.

```bash
python3 -BES docs/check_hf_fallback.py --git
python3 -BES docs/test_hf_fallback.py
```

새로 실행할 때는 위 두 리비전의 `kernels/src`에 각각 해당 환경에서 쓸 Rust 바인딩을 준비한다. 이 실험의 두 리비전은 Python 예외 처리와 테스트만 달라서 같은 ABI 바인딩을 썼다. `BEFORE`와 `AFTER`는 이 두 소스 디렉터리다. `RUN`은 새 기록 폴더, `CKPT`는 [고정된 원본 모델](../kernels/gb10-qwen4-lowbit/README.md#비교-전-입력-파일-확인) 경로다. 전체 모델 시험에는 [네 커널의 검증된 빌드](hf-snapshot.md)가 필요하다.

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$BEFORE" python -B docs/check_hf_fallback.py --run stock --folder "$RUN"
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$AFTER" python -B docs/check_hf_fallback.py --run upstream --folder "$RUN"
PYTHONPATH="$AFTER" python -B docs/check_hf_fallback.py --run full --model "$CKPT" --folder "$RUN"
python3 -BES docs/check_hf_fallback.py --folder "$RUN" --git
```

추가로 수정 리비전의 `test_versions.py` 전체와 `test_layer.py`의 오프라인 누락, 잘못된 ID, 빌드 누락, 다음 호출의 재시도 시험을 실행해 27개가 통과했다. 이 상위 시험 중 일부는 공개 ReLU 예제를 먼저 내려받고 한 건은 CUDA 장치를 확인한다. 위 KREW 시험은 로컬 소스와 캐시만 사용하며, 실제 Hub에 커널을 게시하지 않았다.
