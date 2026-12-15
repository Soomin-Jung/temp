# 02. Kimi K3.1 Pro — tensor shape에서 신경망을 복원하기

[이전](01-blackwell.md) · [목차](README.md) · [다음](03-cost-memory.md)

## 1. 모델 계약

[공식 config](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json)와 [모델 카드](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)의 요약.

| 항목 | 값 |
|---|---:|
| 전체/활성 파라미터 | 2.8T / 104B (공개 반올림) |
| decoder layers | 93 (첫 FFN dense, 나머지 92 MoE) |
| KDA / Gated DSA | 69 / 24 |
| hidden width d | 7168 |
| routed latent width r | 3584 |
| expert intermediate f | 3072 |
| routed E / top-k / shared | 896 / 16 / 2 |
| MLA attention heads | 96 |
| MLA latent rank | 512 |
| DSA index heads / dim / selection | 32 / 128 / 2048 |
| context limit | 1,048,576 |
| checkpoint | routed MXFP4; other BF16 |

정확한 projection, state dimension, layer order, vocab, vision config는 내려받은 revision의 config와 tensor inventory를 최종 기준으로 삼는다.

```mermaid
flowchart TD
  T["Text token IDs"] --> E["Embedding"]
  I["Image pixels"] --> V["Vision encoder and projector"]
  E --> X["Sequence X: N × 7168"]
  V --> X
  X --> N1["Normalization"]
  N1 --> A{"Layer type"}
  A --> K["KDA: recurrent state"]
  A --> D["Gated DSA: index + sparse MLA"]
  K --> R["Residual addition"]
  D --> R
  R --> N2["Normalization"]
  N2 --> F{"FFN type"}
  F -->|First layer| FF["Dense MLP"]
  F -->|Others| M["Latent MoE"]
  FF --> R2["Residual addition"]
  M --> R2
  R2 -->|Repeat by config| N1
  R2 --> L["Final norm + LM head"]
  L --> S["Sampler / token"]
```

도식은 개념적인 pre-norm residual block이다. 실제 gate 및 norm 위치는 모델 구현을 대조한다. 69/24는 두 branch를 매 layer에서 동시에 수행한다는 뜻이 아니다.

## 2. Latent MoE

SwiGLU는 두 linear projection과 gating을 사용한다. row-vector convention으로

$$
E_i(z)=(\operatorname{SiLU}(zW_{g,i})\odot zW_{u,i})W_{d,i}
$$

$$
W_{g,i},W_{u,i}\in\mathbb R^{r\times f},\quad W_{d,i}\in\mathbb R^{f\times r}
$$

router는 full hidden에서 expert 점수를 만들고 k개를 고른다. latent projection을 거쳐 routed branch가 작은 폭에서 계산되고, full-width shared branch는 따로 계산된다. 아래 식은 shape 설명용으로 normalization, routing renormalization/bias 등은 생략한다.

$$
z=xP_{\downarrow},\quad
y=\left(\sum_{i\in \operatorname{TopK}(g(x))}p_iE_i(z)\right)P_{\uparrow}+E_{\rm shared}(x)
$$

```mermaid
flowchart LR
  X["x: 7168"] --> R["Router: 896 scores"]
  X --> P["Down projection: 3584"]
  X --> SH["Full-width shared branch"]
  R --> K["Top 16 IDs + weights"]
  P --> DIS["Dispatch latent vectors"]
  K --> DIS
  DIS --> E["16 selected experts: 3584→3072→3584"]
  E --> W["Weighted combine"]
  W --> U["Up projection: 7168"]
  U --> Y["Sum"]
  SH --> Y
```

왜 latent인가? expert parameter와 routed activation communication을 줄인다. 그러나 projection 비용과 router, shared expert 연산이 남는다. Top-k=16이라는 사실은 896개 weight 중 16개만 전체적으로 메모리에 적재하면 된다는 의미가 아니다. 배치의 다른 토큰은 다른 expert를 요구한다.

## 3. Softmax attention에서 KDA까지

기본 attention:

$$
q_t=x_tW_Q,\quad k_t=x_tW_K,\quad v_t=x_tW_V
$$

$$
o_t=\sum_{i\le t}\operatorname{softmax}_i(q_tk_i^\top/\sqrt{d_k})v_i
$$

각 decode step은 과거 모든 K/V를 읽으며, causal prefill의 pair 개수는 N(N+1)/2. FlashAttention은 materialization과 memory traffic을 줄이지 dense attention의 pair 개수를 없애지는 않는다.

Linear attention의 intuition은 outer product를 누적하는 것이다. column-vector convention에서

$$
S_t=S_{t-1}+v_tk_t^\top,\quad o_t=S_tq_t
$$

그러면 과거 전체 대신 matrix state를 유지할 수 있다. 하지만 단순 누적은 기존 기억을 덮어쓰는 제어가 부족하다. Delta Rule은 현재 key로 읽은 예측과 value의 오차를 반영한다.

$$
\hat v_t=S_{t-1}k_t,\quad S_t=S_{t-1}+\beta_t(v_t-\hat v_t)k_t^\top
$$

KDA의 gated delta rule을 이해하기 위한 개념적 표현:

$$
\tilde S_t=S_{t-1}\operatorname{diag}(\alpha_t),\quad
S_t=\tilde S_t+\beta_t(v_t-\tilde S_tk_t)k_t^\top
$$

$$
o_t=S_tq_t
$$

여기서 gate는 key 차원별 decay를 나타낸다. 실제 gate parameterization, normalization, convolution, output gating 및 chunk algorithm은 구현과 대조한다.

```mermaid
flowchart LR
  S["State at t-1"] --> G["Apply decay"]
  G --> P["Read predicted value"]
  K["Current key"] --> P
  V["Current value"] --> ER["Prediction error"]
  P --> ER
  ER --> U["Rank-1 correction"]
  K --> U
  G --> M["Updated state"]
  U --> M
  M --> O["Read using query"]
  M --> NEXT["State at t"]
```

State shape가 h×d_v×d_k라면 저장량은 h d_v d_k b bytes/request/layer. recurrent update의 주요 FLOPs는 O(h d_v d_k)/token, history 길이와 독립적인 부분이지만 prefill chunk 알고리즘은 별도 intermediate 비용이 있다. Prefix reuse/rollback에서는 과거 state snapshot과 정확한 복원 계약이 중요하다.

## 4. MLA: latent KV가 가능한 이유

KV projection을 low-rank로 표현한다.

$$
c_t=W_{DKV}x_t,\quad k_t^h=W_{UK}^hc_t,\quad v_t^h=W_{UV}^hc_t
$$

attention score는

$$
(q^h)^\top W_{UK}^hc_i=((W_{UK}^h)^\top q^h)^\top c_i
$$

따라서 확장된 head별 key를 저장하는 대신 작은 c_i를 저장하고 query를 latent 공간으로 옮길 수 있다. Value도 linearity로 가중합 후 projection할 수 있다. 위 식은 positional term 등을 생략한 absorption 원리이다. K3.1의 full-attention DSA는 NoPE로 보고되며 실제 packed latent bytes는 rank 512에 단순 dtype를 곱한 값과 다를 수 있다.

## 5. DSA: sparse attention의 실제 비용

32개의 lightweight query head와 token별 index key를 사용해 후보 score를 계산하고, top 2048에만 MLA를 수행한다. 일반적인 DSA indexer 개념식:

$$
s_{t,i}=\sum_{h=1}^{32}w_{t,h}\operatorname{ReLU}(q_{t,h}^{I}\cdot k_i^{I})
$$

$$
\mathcal I_t=\operatorname{TopK}_{i\le t}(s_{t,i},2048)
$$

```mermaid
flowchart LR
  Q["Query"] --> I["Indexer"]
  K["All past index keys"] --> I
  I --> TOP["Top 2048 token IDs"]
  TOP --> G["Gather selected MLA latents"]
  L["Full latent cache"] --> G
  Q --> A["Sparse MLA"]
  G --> A
  A --> O["Gated attention output"]
```

Indexer의 dot-product term은 2×32×128×L FLOPs/query/layer (naive 수학적 연산 수). 실제 kernel fusion과 quantization은 execution 효율을 바꾼다. **전체 history index를 scan하므로 decode가 O(1)이 되지 않는다.** Attention main path는 O(min(L,2048))이지만 indexer는 O(L), causal prefill index pair 수는 O(N²)이다. top-k selection 및 gather overhead도 별도다.

## 6. Vision / LM head / speculative decoding

Vision encoder는 이미지를 patch/feature sequence로 만들고 projector를 통해 language hidden space에 맞춘다. 텍스트 decoder는 해당 visual embedding을 입력 sequence로 처리한다. 해상도, tiling, image count에 따라 vision compute와 encoder cache, decoder input 길이가 달라진다. text-only 최적화 결과를 VLM 처리량으로 대입하지 않는다.

LM head: hidden [N,d] × [d,V] → logits [N,V]. decode에서 vocab projection 및 sampling은 latency에 영향을 주며 prefill에서는 필요한 위치만 logits를 계산할 수 있다.

DSpark는 별도의 draft 경로가 후보를 만들고 target이 검증하는 speculative decoding 계열이다. KDA state는 거절된 후보 이후의 상태를 버리거나 accepted prefix를 replay해야 한다. acceptance는 모델/입력/샘플링에 따라 달라지고 synthetic acceptance는 정확성이나 실제 사용자 처리량의 근거가 아니다.

<details>
<summary>연습 및 해설</summary>

- KDA state가 1M token일 때 1K보다 1000배 커지는가? 기본 현재 state 자체는 그렇지 않다. snapshot 정책과 별도 DSA cache는 증가할 수 있다.
- DSA가 token을 2048개만 저장하는가? 아니다. 다음 query가 다른 과거 token을 선택할 수 있으므로 전체 history의 index와 latent를 보존한다.
- Latent MoE에서 routed expert W_down shape? [3072,3584] (row-vector 기준).
</details>

자료: [공식 config](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json), [K3.1 engine deep dive](https://vllm-project.github.io/2026/11/04/kimi-k31-pro.html), [KDA 연구 프로젝트](https://github.com/MoonshotAI/Kimi-Linear).
