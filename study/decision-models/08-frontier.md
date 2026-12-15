# 08 — 향후 발전 방향과 반증 가능한 연구 질문

[목차](README.md)

이 장은 공개된 기술의 관찰에서 도출한 가설이다. 미래 제품 출시나 성능을 단정하지 않는다.

| 방향 | 동기 | 검증할 가설 |
|---|---|---|
| Schema-native inference | 출력 문자열 대신 typed score | 동일 정확도에서 latency/비용 감소 |
| Joint multi-question | 공통 상태 재사용 | 질문 수 증가 시 per-question 방식 대비 goodput 개선 |
| Adaptive compute | 모호한 요청에만 깊은 reasoning | 고정 비용에서 risk 감소 |
| Multimodal decision | 문서·화면·영상 증거 | 이미지 근거 변화에 민감하고 언어 편향은 감소 |
| Calibrated abstention | 과신과 강제 답변 감소 | target risk에서 coverage 증가 |
| Evidence-aware judging | 선택과 검증의 gap 완화 | 동일 질문에서 오답 거부율과 balanced accuracy 개선 |
| Learning to defer | 사람/상위 모델로 routing | 자동+검토의 총비용 감소 |
| Constrained execution | 확률과 행동 권한의 분리 | policy 위반 실행률 감소 |
| Streaming / incremental state | 길고 연속적인 이벤트 | 상태 재사용이 정확도와 tail latency 유지 |

## 핵심 연구 질문

1. decision head의 학습이 backbone 능력을 유지하면서 판단 정확도를 개선하는가, 아니면 쉬운 분류 성능에만 특화되는가?
2. joint schema에서 질문 순서, 후보 수, 모순 관계가 결과에 얼마나 영향을 주는가?
3. 양자화, prefix caching, batching에 따라 confidence 분포가 달라지는가?
4. 하나의 probability distribution이 새로운 업무/언어로 전이되는가? 재교정이 필요한가?
5. classification, verification, explanation, action selection을 각각 최적화하면 전체 agent 성공률이 개선되는가?

```mermaid
flowchart TD
  A["Representation: encoder / VLM"] --> B["Decision: quick judgment"]
  B --> C{"Policy and uncertainty"}
  C -->|Confident and authorized| D["Deterministic action"]
  C -->|Needs evidence| E["Retrieval / reasoning"]
  C -->|High consequence| F["Human review"]
  E --> B
  F --> D
  D --> G["Outcome / feedback"]
  G --> H["Evaluation and recalibration"]
```

System One/System Two는 설계 비유다. 인간 인지 연구와 특정 신경망의 실제 구현이 동일하다는 의미가 아니며, 빠른 판단도 깊은 내부 계산을 사용할 수 있다. 느린 reasoning도 정답을 보장하지 않는다.

추천 연구 순서: [01](01-decision-theory.md)과 [04](04-calibration.md)의 수식을 직접 구현 → [03](03-architectures.md)에서 모델별 readout 소스 추적 → [06](06-serving.md)의 비용 모델을 프로파일링으로 반증 → [07](07-labs.md)의 독립 평가를 통과한 뒤 production 적용.

마지막 질문: 가장 빠른 판단 모델이 아니라 **비용·불확실성·권한 제약 하에서 가장 유용하고 검증 가능한 행동을 고르는 시스템**을 만들려면 무엇을 관측해야 하는가?
