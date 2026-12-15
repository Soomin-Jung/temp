# Decision Models — 판단의 근원에서 AI Serving까지

> 2026-12-16 KST | 확률을 추정하는 모델과 실제 행동을 결정하는 시스템을 구분한다.

LLM이 문장을 만들어야만 판단할 수 있는 것은 아니다. 그러나 생성하지 않는다고 추론이 사라지는 것도 아니다. 이 교재는 통계적 의사결정에서 출발해 신경망, LLM readout, schema-conditioned head, calibration, 정책 실행과 서빙까지 연결한다.

## 학습 지도

| 순서 | 챕터 | 도달 목표 |
|---|---|---|
| 0 | [발전 계보](00-lineage.md) | 무엇이 오래된 기술이고 무엇이 새로운 결합인지 설명 |
| 1 | [확률·Bayes 위험·효용](01-decision-theory.md) | 비용에 따른 최적 행동을 직접 유도 |
| 2 | [신경망 분류와 학습](02-neural-classification.md) | logits, loss, gradient, head의 의미 이해 |
| 3 | [LLM과 구조화 판단 아키텍처](03-architectures.md) | LM head, answer code, joint schema 비교 |
| 4 | [Calibration과 불확실성](04-calibration.md) | confidence와 오류율 분리, 기권 설계 |
| 5 | [2026 기술 동향과 원문](05-ecosystem.md) | Jev, Clef, D3, Liquid, API 지원 확인 |
| 6 | [Serving·시스템 아키텍처](06-serving.md) | FLOPs·메모리·배치·SLO·계층 정책 설계 |
| 7 | [실험과 실습](07-labs.md) | 확률·비용·coverage 실험 및 모델 비교 |
| 8 | [발전 방향과 연구 질문](08-frontier.md) | 실제 판단 시스템의 미래를 가설로 검증 |

기초가 부족하면 [Core Forge](../core-forge/README.md), [AI Mathematics](../core-forge/math/README.md), [Attention](../attention/README.md)으로 내려간다. GPU 최적화는 [Serving Optimization](../llm-serving-optimization/README.md), 멀티모달 입력은 [VLM](../../models/vlm/README.md)과 연결한다.

```mermaid
flowchart TD
  A["확률 · 통계 · 효용"] --> B["Bayes decision rule"]
  B --> C["Logistic regression · Neural classifier"]
  C --> D["Pretrained backbone · LLM"]
  D --> E["First-token / answer-code readout"]
  D --> F["Schema-conditioned joint head"]
  E --> G["Calibration · Abstention"]
  F --> G
  G --> H["Deterministic policy · tools · human review"]
  H --> I["Feedback · drift monitoring"]
  I --> G
```

**핵심 구분**: 모델은 상태에 대한 조건부 점수나 확률을 산출하고, 정책은 비용·권한·제약을 이용해 행동을 고른다. 실제 행동의 안전성과 책임은 모델의 confidence에 위임하지 않는다.

학습 완료 기준: ① 분류와 의사결정의 차이를 식으로 설명 ② 세 가지 readout을 텐서 shape까지 비교 ③ 신뢰도 검증과 정책 임계값을 분리 ④ 생성형 대비 자원 비용을 측정 ⑤ 모르는 사례를 기권시키는 시스템을 설계.

자료는 공개 출처 기반이며, 성능 예제는 별도 명시가 없는 한 가상의 산술 예시다. 최신 지원 상태는 버전과 checkpoint revision을 다시 확인한다.
