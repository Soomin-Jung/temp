# 00 — 기술 발전 계보

[목차](README.md) · [다음: 의사결정 이론](01-decision-theory.md)

## 하나의 계보가 아니라 세 연구 흐름의 결합

```mermaid
flowchart LR
  A["Bayes 1763 / Wald 1950"] --> B["Statistical decision theory"]
  C["Perceptron 1958 / backprop 1986"] --> D["Learned classifiers"]
  E["MDP / Bellman 1957"] --> F["RL / sequential control"]
  D --> G["Transformer 2017 / BERT 2018"]
  G --> H["Prompted classification / NLI"]
  G --> I["Autoregressive LLM / GPT-3 2020"]
  I --> J["Answer-token probability"]
  B --> K["Calibration / abstention"]
  D --> K
  H --> L["Schema-conditioned scoring"]
  J --> L
  K --> M["Typed judgment service 2026"]
  L --> M
  F --> N["Agent policy / action selection"]
  M --> N
```

화살표는 개념적 연결이지 각 저자가 후속 논문을 직접 인용했다는 의미는 아니다.

| 시대 | 핵심 | 남긴 기술 |
|---|---|---|
| 1763–1950 | Bayes, Wald | 증거로 불확실성을 갱신하고 기대손실 최소화 |
| 1957–1986 | Bellman, Rosenblatt, backprop | 순차 가치함수와 학습 가능한 분류 경계 |
| 1990–2000년대 | 확률 모델, SVM, learning to rank | margin, discriminative scoring, 순위 평가 |
| 2017–2018 | Transformer, BERT, neural calibration | 문맥 표현의 전이, 전용 head, 신뢰도 교정 |
| 2020–2022 | GPT-3, zero-shot NLI, RLHF | 질문 자체를 조건으로 판단, preference modeling |
| 2023–2024 | FrugalGPT, RouteLLM | 품질·비용에 따라 모델을 선택하는 cascade |
| 2026 | Jev/System One, Clef, Decisions API, D3 | 구조화된 판단 계약과 이를 위한 inference path |

## 새로움의 본질

고정 라벨 분류기는 학습할 때 정한 라벨 집합에 강하다. 일반 LLM은 자연어로 정의한 새로운 라벨에도 대응하지만 불필요한 출력 토큰을 생성할 수 있다. 최근 모델은 후자의 유연성과 전자의 빠른 readout을 결합한다. 모든 제품이 동일한 내부 구조를 사용하는 것은 아니다.

Decision Transformer(2021)는 이름이 유사하지만 별개다. 오프라인 RL의 trajectory, 목표 return, state를 조건으로 action을 예측한다. 최신 typed decision API는 주어진 상태와 질문/선택지를 평가하는 인터페이스이며 순차 최적화를 자동으로 풀지 않는다.

## 원문 읽기 순서

- Wald, *Statistical Decision Functions* (1950): loss, risk, decision rule.
- Bellman, *Dynamic Programming* (1957): 시간에 걸친 행동 선택.
- [Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762): attention이 만드는 문맥 표현.
- [BERT (2018)](https://arxiv.org/abs/1810.04805): pretrained encoder + downstream head.
- [GPT-3 (2020)](https://arxiv.org/abs/2005.14165): in-context task specification.
- [Decision Transformer (2021)](https://arxiv.org/abs/2106.01345): 순차 정책과 비교.
- [InstructGPT (2022)](https://arxiv.org/abs/2203.02155): preference model과 생성 policy를 분리해 읽기.
- [FrugalGPT (2023)](https://arxiv.org/abs/2305.05176), [RouteLLM (2024)](https://arxiv.org/abs/2406.18665): serving 선택을 학습하는 흐름.
- [Jev](https://www.typesafeai.org/jev), [Clef](https://blog.cloudflare.com/clef-decision-models/): 2026 typed judgment의 제품/아키텍처.

질문: BERT classifier와 Clef가 모두 hidden state에서 점수를 읽는다면, 새 질문·선택지가 들어오는 상황에서 무엇이 달라지는가? [03장](03-architectures.md)에서 답한다.
