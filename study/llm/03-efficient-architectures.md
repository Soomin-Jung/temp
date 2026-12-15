# 03. 효율적 아키텍처: 무엇을 계산하고 무엇을 기억할 것인가?

[목차](README.md) · [Attention 상세 학습서](../attention/README.md)

현대 LLM의 혁신은 단순히 parameter 수를 늘리는 것이 아니다. 시퀀스 길이, 메모리, 연산, 학습 가능한 capacity, computational depth의 관계를 재설계한다.

## 1. Attention의 네 가지 비용 축

일반 GQA에서 L layers, T context, Hkv KV heads, d head dimension, b bytes:

~~~math
M_{KV}=2LTH_{kv}db
~~~

MHA→MQA→GQA는 KV head 수를 바꾼다. MLA는 K/V를 저차원 latent와 위치 관련 표현 등으로 재구성하여 저장 공간을 줄인다. Window attention은 참조 범위를 제한하고, sparse attention은 선택된 token/block을 참조한다. 이 네 가지 방법은 같은 축의 대체재가 아니며 함께 사용될 수 있다.

| 기술 | 줄이는 축 | 주의 |
|---|---|---|
| MQA/GQA | KV head 수 | query head는 유지 |
| MLA | KV 표현 차원 | decode kernel, position 처리 |
| sliding window | 직접 참조하는 범위 | 먼 정보의 직접 접근 제한 |
| sparse/indexed attention | attention 대상 수 | indexer 자체의 계산 및 KV 보존 정책 |
| FlashAttention | HBM IO | dense attention 산술 복잡도를 없애지 않음 |
| KV quantization | 값당 bytes | scale, metadata, 품질 및 kernel 지원 |
| cross-layer KV sharing | KV의 layer별 독립 저장 | 학습된 공유 구조 필요 |

## 2. Linear attention과 recurrent state

일반 softmax attention은 exp(q·k)의 정규화 때문에 단순히 K,V를 하나의 고정 행렬로 요약하기 어렵다. kernelized attention에서는 score를 feature map의 내적으로 표현한다.

~~~math
S_t=S_{t-1}+\phi(k_t)v_t^T,\quad
z_t=z_{t-1}+\phi(k_t)
~~~

~~~math
o_t=\frac{\phi(q_t)^TS_t}{\phi(q_t)^Tz_t}
~~~

q,k의 feature dimension r, value dimension d_v라면 S는 [r,d_v]. context 길이 T와 무관한 state 크기다. 단, feature map에 따라 dense softmax의 근사 또는 다른 attention 정의이며 일반적으로 exact softmax와 동일하지 않다. 학습/서빙 때 병렬 scan이나 chunk algorithm이 사용될 수 있다.

Delta rule은 단순 누적 대신 현재 state의 예측 오류를 이용해 수정한다. row-vector convention의 개념 예제:

~~~math
S_t=S_{t-1}+\beta_t k_t(v_t^T-k_t^TS_{t-1})
~~~

기존 state로 k의 value를 읽고, 그 차이를 해당 방향에 기록한다. Gated DeltaNet은 decay/gating을 결합한다. KDA는 더 세분화된 gating을 사용하는 계열이다. 정확한 state orientation, normalization, decay와 update 순서는 각 논문 및 implementation을 확인한다.

Mamba 계열은 selective state-space recurrence를 이용하며 Mamba-2는 state-space duality 관점을 제시한다. SSM, linear attention, Delta rule을 동일한 알고리즘으로 취급하지 않는다.

## 3. Hybrid의 의미: 압축과 직접 조회

~~~mermaid
flowchart LR
    X["Token history"] --> R["Recurrent mixer: fixed-size state"]
    X --> K["Sparse/full attention: token-specific KV"]
    R --> H["Interleaved decoder layers"]
    K --> H
    H --> O["Next token"]
~~~

고정 state는 긴 history를 제한된 표현에 압축한다. 특정 오래된 토큰을 정확히 복원하기 어려울 수 있다. sparse/full attention layer는 token-specific representation을 조회할 수 있다. 3:1 hybrid는 예시이지 최적 비율의 정리가 아니다.

전체 cache는 attention layers의 KV 합 + recurrent layers의 state 합 + allocator/metadata. state per sequence는 일정할 수 있으나 prefix snapshot, convolution state, beam/speculative rollback, alignment 및 replication으로 추가 저장이 생긴다. sparse가 compute를 줄여도 cache footprint가 자동으로 줄지 않는다.

![개념적 context 비용 비교](assets/context-cost.svg)

그래프는 단순 스케일링 모형이다. 실제 latency 또는 품질 곡선이 아니다.

## 4. Mixture of Experts: 조건부 계산

X:[T,D], E experts, 각 expert FFN intermediate F. router score는 [T,E].

~~~math
y_t=\sum_{i\in\mathrm{TopK}(r_t)} g_{ti} f_i(x_t)
~~~

g는 선택된 expert의 가중치이며 normalization 및 shared expert 정책은 모델마다 다르다. SwiGLU expert 하나는 약 3DF parameters, k routed experts가 활성화되면 해당 부분의 주요 per-token FLOPs는 6kDF. E 전체는 저장해야 하고, router, shared experts, attention, embeddings, output head도 따로 센다.

예 D=4096,F=1024,E=64,k=4. 전체 expert weight 약 805M, 활성 expert weight 약 50.3M, FLOPs 약 100.7M/token/layer. 실제 routing imbalance, padding, grouped GEMM, all-to-all과 replica 때문에 단순 16배 speedup이 나오지 않는다.

Sparse MoE의 선행 연구는 1991년 mixture of local experts와 2017년 sparsely-gated MoE. Switch Transformer는 top-1 routing으로 단순화했고 DeepSeekMoE는 더 세분화된 experts와 shared experts의 구성을 제안했다. 최신 모델에서 experts의 선택, balancing loss, bias update, routing locality를 독립 축으로 비교한다.

## 5. Depth와 memory: parameter 수 이외의 축

Residual은 x+F(x)로 계층의 직접 경로를 제공한다. 2026년 일부 모델은 여러 residual streams, 학습 가능한 depth mixing, cross-layer routing을 실험한다. 기존 residual과 새 기술을 동일한 수식으로 단정하지 않는다.

Weight sharing/looping은 동일 block을 여러 차례 적용하여 parameter 수와 실행 depth를 분리한다. 예 h_(i+1)=F_theta(h_i), R 반복이면 저장 weight는 한 block이지만 FLOPs는 대체로 R회 적용에 비례한다. 반복이 많아지면 KV/state 관리와 training stability, stopping policy가 중요해진다. [Universal Transformer 2018](https://arxiv.org/abs/1807.03819)는 recurrent depth의 대표 선행 연구. GLM-5.4와 직접 동일한 구조라는 주장은 아니다.

N-gram embedding/conditional memory는 token 조합을 lookup하여 표현을 추가하는 방향이다. 일반 n-gram LM의 빈도표와 달리 학습 가능한 벡터가 neural backbone에 전달될 수 있다. 대형 embedding table은 낮은 lookup FLOPs에 비해 memory capacity, random access, sharding, collision 관리가 중요하다. 실제 Qwen4/Engram 계열의 hash, table placement, gate와 학습 정책은 모델 자료를 확인한다.

## 6. Autoregressive 외의 대안

Masked/diffusion LM은 corruption/noising된 시퀀스를 반복적으로 복원하는 접근을 취한다. [LLaDA](https://arxiv.org/abs/2502.09992)는 대표 공개 연구다. 여러 위치를 병렬 갱신할 가능성이 있지만 반복 step, 길이 정책, 수정 가능한 token, cache 재사용과 평가 방식이 autoregressive LM과 다르다. '병렬'이 곧 낮은 E2E latency를 뜻하지 않는다.

## 7. 독립 검증 방법

- config에서 mixer type을 layer별로 펼친다.
- module weight shape에서 총 parameter와 active parameter를 분리한다.
- state/cache tensor shape과 dtype을 코드에서 확인한다.
- indexer, compression, expert routing, depth iteration을 FLOPs와 bytes로 따로 계산한다.
- retrieval quality, long-context fidelity, TTFT/ITL, SLO goodput을 함께 측정한다.

다음: [학습과 추론 능력](04-training-and-reasoning.md).
