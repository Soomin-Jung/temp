# 04. 학습에서 추론 능력까지

[목차](README.md) · [확률과 정보이론](../core-forge/math/04-probability-normalization.md)

## 1. Training pipeline을 구분하자

~~~mermaid
flowchart TD
    D["Corpus / tokenizer / dedup / sampling"] --> P["Pretraining: next-token CE"]
    P --> C["Continued pretraining / domain adaptation"]
    C --> S["Supervised fine-tuning"]
    S --> R["Preference / RL / distillation"]
    R --> M["Serving checkpoint"]
    M --> A["Test-time search / tools / verification"]
~~~

모든 모델이 이 순서를 그대로 사용하는 것은 아니다. pretraining은 language distribution 학습, SFT는 target behavior 예시를 통한 학습, preference/RL은 응답 비교 또는 reward 최적화. inference-time reasoning은 weight update가 아니라 이미 학습된 모델과 외부 제어의 실행이다.

## 2. Scaling laws와 compute budget

Kaplan et al.(2020)은 loss와 model size/data/compute의 경험적 관계를 연구했다. Chinchilla(2022)는 주어진 compute에서 parameter와 training tokens를 함께 배분하는 문제를 재검토했다. 단순 dense LM training에서 C≈6ND (N parameters, D tokens)라는 근사 모델이 많이 사용된다. forward의 weight GEMM 약 2N/token, backward 약 4N/token을 가정한다. attention, embedding, MoE, sequence length 및 optimizer overhead는 생략된다.

예 N=7B, D=1T이면 C≈4.2e22 FLOPs. peak throughput으로 나눈 값은 이상적인 lower bound에 가깝고 실제 utilization, cluster reliability, communication을 포함하지 않는다.

![Scaling trade-off illustration](assets/scaling.svg)

Chinchilla식 경험적 모형의 예로 L=A/N^alpha+B/D^beta+E를 가정하고 ND=C/6를 대입하면, 같은 budget에서 N이 지나치게 작거나 D가 지나치게 작을 때 손실이 커질 수 있다. 그림은 설명용 계수이며 실제 논문 fitting이나 최신 모델의 최적 token/parameter 비율이 아니다. Inference 수요를 포함하면 lifecycle 최적점도 달라진다.

## 3. SFT와 preference

SFT는 prompt x와 target response y가 주어졌을 때 response token의 negative log likelihood를 최소화한다. 채팅 형식, tool schema, role token의 처리 방식은 tokenizer/chat template에 의존한다.

InstructGPT는 human demonstration 기반 SFT, 선호 데이터의 reward model, PPO 기반 RLHF의 대표 사례다. [InstructGPT](https://arxiv.org/abs/2203.02155).

DPO는 선호 응답 y_w와 비선호 y_l, reference policy를 이용하는 objective를 제시한다.

~~~math
L_{DPO}=-\log\sigma\left(\beta\left[
\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)}
-\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}
\right]\right)
~~~

단순히 선호 응답의 likelihood만 올리는 SFT와 다르다. 두 응답의 상대적인 변화와 reference를 고려한다.

## 4. Reinforcement learning: 보상에서 gradient까지

정책 πθ(a|s)가 action을 선택하고 reward R을 받는다. 언어 모델에서 action을 token, state를 prompt+현재 prefix로 생각할 수 있다. 간단한 episodic objective:

~~~math
J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[R(\tau)]
~~~

score function trick으로

~~~math
\nabla J=\mathbb E\left[R(\tau)\sum_t\nabla\log\pi_\theta(a_t|s_t)\right]
~~~

baseline을 빼서 variance를 줄이는 방식, advantage 추정, KL penalty, clipping 등이 실제 알고리즘에 사용된다. PPO는 이전 policy 대비 likelihood ratio의 clipping을 포함한다. GRPO는 group 내 reward를 정규화해 relative advantage를 얻는 접근을 사용하며 별도 critic을 생략하는 구성으로 알려져 있다. [PPO](https://arxiv.org/abs/1707.06347), [DeepSeekMath/GRPO](https://arxiv.org/abs/2402.03300).

예 네 답변의 reward=[1,0,1,0], population mean=.5,std=.5이면 정규화 advantage=[1,-1,1,-1]. 이것은 group relative signal의 장난감 예제이며 실제 GRPO loss의 clipping, KL, token-level weighting은 생략했다.

## 5. Reasoning이란 무엇이 바뀌는가?

CoT prompting은 중간 단계를 생성하도록 유도한다. reasoning post-training은 검증 가능한 reward(예: 정답, 코드 테스트)를 통해 문제 해결 trajectory를 최적화할 수 있다. DeepSeek-R1은 V3 base 계열에 RL 중심 접근과 cold-start/SFT 등을 조합한 공개 사례다. R1-Zero와 최종 R1의 학습 절차는 동일하지 않다.

추론 token을 더 많이 생성하면 더 많은 계산 기회가 생기지만 정답률이 항상 증가하지 않는다. 잘못된 추론의 반복, reward hacking, 검증 실패, context pollution을 고려한다. 생성된 reasoning text가 모델 내부 계산의 완전하고 충실한 설명이라고 단정하지 않는다.

## 6. Test-time compute, MTP, agent

| 방법 | 무엇을 확장/변경하는가 |
|---|---|
| longer reasoning | 한 trajectory의 생성 길이 |
| self-consistency | 여러 trajectory를 샘플하고 집계 |
| verifier/search | 후보를 평가하고 탐색 |
| MTP | 학습 시 여러 미래 token 목표를 추가 |
| speculative decoding | draft와 target 검증을 통해 latency 절감 |
| ReAct/tool loop | 모델 외부 action과 observation을 다시 context에 넣음 |

MTP는 learning objective/architecture이고 speculative decoding은 inference algorithm이다. MTP module을 draft로 활용할 수 있지만 둘이 동의어는 아니다. Test-time compute는 cost와 SLO를 함께 검토한다.

Agent의 loop는 model generation → tool call → external execution → observation → next generation. tool 결과의 신뢰성, permissions, state consistency, timeout, cancellation이 필요하다. 모델의 tool call 생성 능력과 플랫폼의 실행 안전성은 별개다.

## 7. 평가의 원리

Perplexity, task accuracy, pass@k, calibration, robustness, tool success, agent completion, long-context recall, SLO goodput을 구별한다. 한 benchmark를 개선했다고 일반적인 지능이나 production reliability가 보장되지 않는다. evaluation harness, tool access, token budget, sampling, contamination, benchmark revision을 기록한다.
