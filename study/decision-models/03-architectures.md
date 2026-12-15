# 03 — LLM에서 구조화 판단 모델로

[목차](README.md) · [다음](04-calibration.md)

## 1. 공통 backbone과 다른 readout

입력 상태 s, 질문 q, 후보 옵션 집합 O를 직렬화하거나 별도 인코딩한다. backbone은 토큰별 문맥 표현 H∈R^(T×d)를 만든다. attention과 MLP 계산은 여전히 존재한다. readout이 달라지는 것이다.

```mermaid
flowchart TD
  S["state + question + options"] --> H["Contextual hidden states H (T × d)"]
  H --> A["LM head V × d"]
  A --> B["Autoregressive tokens"]
  A --> C["First-token restricted logits"]
  H --> D["Fixed / answer-code classifier"]
  H --> E["Question-option conditioned head"]
  E --> F["Per-question distributions"]
  C --> F
  D --> F
  F --> P["External policy"]
```

| 방식 | 옵션 유연성 | backbone 실행 | 출력 |
|---|---|---|---|
| Fixed classifier | 학습 라벨 고정 | 입력당 1회 | K logits |
| Cross-encoder | 후보 의미를 입력으로 | 후보별 또는 묶음 | relevance score |
| First-token readout | prompt로 후보 정의 | 질문마다 또는 구현별 | 제한된 vocab logits |
| Answer-code classifier | 코드로 후보 매핑 | 질문별 구현 가능 | code logits |
| Joint schema head | 여러 질문·후보를 표현 | 공유 backbone + head | 질문별 분포 |
| Generative JSON | 자유 텍스트/구조 | prefill + 여러 decode step | 문자열 |

## 2. 일반 LLM의 next-token logit

마지막 hidden h를 LM head W_vocab∈R^(V×d)에 투영한다. 일반 생성은 vocab 전체에서 토큰을 뽑고 이를 다시 backbone에 입력한다.

```math
P(t_{1:M}|x)=\prod_{m=1}^{M}P(t_m|x,t_{<m})
```

A/B/C 코드가 각각 정확히 한 토큰일 때 subset S의 점수를 normalize할 수 있다.

```math
P(t=i|x,t\in S)=\frac{e^{z_i}}{\sum_{j\in S}e^{z_j}}
```

이는 허용 토큰을 선택한다는 조건부 분포다. vocab 전체에서 허용 토큰의 질량이 0.01이어도 subset 확률은 0.99일 수 있다. 첫 토큰이 공백·개행·문자열 prefix를 나타낼 수도 있어 tokenizer/템플릿 확인 필수. 제한된 top-k logprobs에 후보가 없으면 누락 값을 0으로 간주하지 말라. 여러 토큰인 후보는 전체 sequence logprob, EOS/구분자, 길이 편향을 검토한다.

## 3. Fixed/answer-code readout

고정 K개 라벨은 W_cls∈R^(K×d)를 직접 학습한다. 동적 선택지를 텍스트로 prompt에 제공하고 A/B/C 등의 코드를 고정 readout에 매핑하면 새로운 라벨 이름을 다룰 수 있다. 하지만 코드 위치 편향이 생기고 최대 후보 수와 tokenizer 제약을 갖는다.

D3의 공개 vLLM 구현은 Qwen3.5 기반 answer-code classifier이며 질문별 forward 및 마지막 위치 scoring이다. 모든 질문을 한번에 읽는 Clef와 구분한다.

## 4. Schema-conditioned joint head

아래는 공개 Clef의 설계 아이디어를 이해하기 위한 단순화 모델이며 실제 소스와 동일한 수식이라는 주장은 아니다.

질문 표현 q_i∈R^d, 후보 표현 o_ij∈R^d, 상태 H∈R^(T×d)를 구성한다. 후보별로 증거를 읽는 query u_ij=f(q_i,o_ij)를 만들 수 있다.

```math
a_{ij}=\mathrm{softmax}\left(\frac{(W_Q u_{ij})(HW_K)^T}{\sqrt{d_h}}\right)
```

여기서는 W_Q u를 행 벡터로 표기한다. 엄밀히 u가 열 벡터이면 (W_Q u)^T를 사용하여 1×d_h query와 d_h×T key 행렬을 곱한다.

```math
e_{ij}=a_{ij}(HW_V),\quad z_{ij}=g(u_{ij},e_{ij})
```

각 질문의 후보에 대해 softmax를 적용한다. 질문 간 attention을 추가하면 상호 관련된 필드의 증거를 공유할 수 있다. 그래도 논리적으로 모순되지 않는 결과가 자동 보장되지는 않으며, joint head가 정규화된 전체 joint probability를 산출한다는 의미도 아니다.

질문이 M개이고 후보 수가 K_i라면 전체 후보 수 S=sum K_i. dense evidence attention의 단순 비용은 O(S T d_h), 후보 간 dense attention은 O(S²d_h)이다. 실제 구현은 mask, packing, sparse 구조에 따라 달라진다. 질문을 합치는 것은 공통 상태 재계산을 줄일 수 있지만 schema 길이와 head 비용은 증가한다.

## 5. 멀티모달

이미지 encoder의 patch/vision token → projector → 언어 backbone의 문맥 표현 → decision head로 연결된다. 이미지 근거 기반 판단이 가능해도 OCR 정확성, 해상도, 위치 관계, 이미지 내 지시문에 대한 견고성은 별개로 측정한다. 모든 모델이 영상/음성까지 처리하는 것은 아니다.

원문: [Clef model card](https://huggingface.co/Cloudflare/clef-flash), [vLLM v0.35.0 구현 지도](https://docs.vllm.ai/en/v0.35.0/models/structured_decisions_models/), [D3](https://docs.vllm.ai/en/v0.35.0/api/vllm/model_executor/models/d3/).
