# 07 — 실습: 수치에서 시스템 검증으로

[목차](README.md) · [다음](08-frontier.md)

## Lab A. 학습 없는 계산 실험

```bash
python3 study/decision-models/labs/decision_math.py
```

stdlib만 사용한다. softmax, 온도, gradient, Bayes 위험, Brier, ECE, selective risk를 synthetic data로 계산한다. 데이터는 실제 성능 벤치마크가 아니다.

예상 결과: softmax([2,1,0])≈[0.6652,0.2447,0.0900], 정책 임계값 0.047619, p=0.1일 때 review. T 증가가 순위는 유지하면서 confidence를 완화하는지 확인한다.

## Lab B. tokenizer/readout 비교

1. 같은 상태/질문에 A/B/C를 단일 토큰으로 매핑한다.
2. vocab 전체 확률과 subset 확률을 기록한다. 모든 후보 logits가 필요하다.
3. 옵션 순서를 순열로 바꿔 의미가 같은 정답의 probability 변화를 측정한다.
4. 공백과 템플릿, multi-token label에 대해 다시 측정한다.
5. 첫 토큰 강제와 실제 자유 생성, 전용 head를 비교한다.

반증: subset probability가 높지만 vocab 후보 질량이 매우 낮거나 옵션 순서 변화에 취약하면 단순 confidence 해석을 거부한다.

## Lab C. 교정·정책 비용

정책 소유자가 정의한 비용 행렬을 쓰고 학습/교정/threshold tuning/test를 분리한다. synthetic 표본으로 시작하되 실제 모델 채택은 독립적으로 라벨링한 업무 자료로 검증한다.

| 실험 축 | 값 예시 |
|---|---|
| 비교군 | rule-only, fixed classifier, LLM first-token, generated JSON, D3, Clef |
| 입력 길이 | 128, 1024, 4096, 16384 tokens (지원 범위 안에서) |
| 질문 수 | 1, 2, 8, 16 (모델 지원 범위 안에서) |
| 언어 | 한국어, 영어, 일본어, 중국어 |
| 부하 | concurrency 1, 8, 32, 64 및 open-loop arrival |
| 정밀도 | BF16, 지원되는 양자화 |
| 캐시 | cold/warm, hit ratio 별도 기록 |

실험은 같은 test set, 동일 hardware, 동등한 질문과 의미, 동일 timeout/출력 정책을 기준으로 비교. 각 모델의 tokenizer로 실제 input tokens를 기록하며 동일 문자 수가 동일 토큰 수는 아니다. load generator는 open-loop와 closed-loop를 구분한다. 최소 warmup, 충분한 반복, saturation까지 측정한다.

## Lab D. 데이터 품질과 공격 견고성

정상/위반/모호/정보 부족 라벨을 구분한다. 정상 업무 문맥, 정책 인용, 부정문, 다국어 혼합, 장문 앞/중간/끝 위치, 의미 동등 패러프레이즈, 무관한 문장 삽입, 옵션 순서 permutation, 입력 속 지시문, 모달리티별 오류를 포함한다. 테스트 목적의 비민감 합성 문장부터 사용한다.

독립된 두 annotator와 adjudication을 두고 불일치율을 기록한다. 같은 템플릿 계열을 split 경계에 섞지 않는다. 개인정보/기밀을 원문 그대로 공개 저장소에 저장하지 않는다.

## Lab E. 결과 기록 템플릿

```yaml
run_id: synthetic-example
runtime_version: null
container_digest: null
checkpoint_revision: null
hardware: null
runner: null
precision: null
dataset_revision: null
calibration_revision: null
policy_revision: null
arrival_pattern: null
concurrency: null
input_tokens_p50: null
questions_per_request: null
metrics:
  accuracy: null
  fnr: null
  fpr: null
  brier: null
  ece: null
  coverage: null
  task_goodput_per_sec: null
  latency_p95_ms: null
  latency_p99_ms: null
  timeout_rate: null
```

승인 기준은 운영 정책이 정한다. 가령 FNR 상한의 신뢰구간, 언어별 최소 표본 수, p99 SLO, 비용, 실패 정책을 사전 정의한 후 holdout에서 충족해야 한다. timeout/invalid 결과도 분모에서 임의 제외하지 않는다.

실습 확장: 모델 endpoint 호출 → raw logits 및 latency 기록 → held-out calibration → risk–coverage curve → cascade 시뮬레이션 → shadow mode → 제한적 canary. 이 순서에서 모델의 API/실제 GPU 결과는 현장 검증 대상이며 본 교재는 실행 결과를 주장하지 않는다.
