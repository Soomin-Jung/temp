# 01 · 수학과 Transformer의 기초

> **Qwen4 Inference Engineering · 제3판**  
> [학습 지도](../README.md) · [근거 및 검증 범위](06-reference.md)

## 1. 기초: 토큰에서 신경망까지

### 1.1 벡터와 행렬

스칼라 x, 벡터 x∈R^d, 행렬 W∈R^(m×d), 배치 X∈R^(B×T×d)를 구분한다. 선형 계층은 y=Wx+b. PyTorch Linear의 weight는 [out_features,in_features]; X를 행벡터 배치로 보면 Y=XW^T+b이다. dot product는 두 벡터의 정렬 정도를 나타내며 cosine similarity는 norm으로 나눈 값이다. outer product kv^T는 행렬을 만든다. GDN의 상태 갱신에서 사용한다.

MAC = multiply-accumulate, 본 문서는 FMA 1개를 2 FLOPs로 센다. bias 없는 [M,K]×[K,N] GEMM의 FLOPs 근사는 2MKN, 단일 벡터 GEMV는 2KN. 메모리 접근, 비교, 정렬, exp, div, quant/dequant, kernel launch는 이 식에 포함되지 않는다. FLOP는 작업량, FLOP/s는 속도. GB=10^9 bytes, GiB=2^30 bytes.

가중치 W를 FP16/BF16으로 저장하면 2 bytes/element, FP8이면 이상적으로 1 byte, FP4는 0.5 byte지만 scale/padding이 추가된다. BF16은 FP16보다 exponent 범위가 넓고 mantissa 정밀도가 낮다. FP32 accumulation과 FP32 state는 같은 의미가 아니다.

### 1.2 Tokenizer, embedding, autoregression

Tokenizer는 문자열을 vocabulary ID 배열로 변환한다. BPE 계열의 병합 규칙, byte fallback 및 특수 토큰 때문에 토큰 수와 글자 수가 일치하지 않는다. 한글, 한자, 영어의 token 분포도 다르다. 모델의 embedding은 E∈R^(V×d); ID i에 대해 E[i]를 읽는다. 이는 V×d 전체 GEMM이 아니다.

언어모델은 P(x_1…x_T)=∏P(x_t|x_<t)를 모델링한다. logits z=Wh에서 softmax(z)_i=exp(z_i)/Σexp(z_j). 안정적 계산은 max(z)를 먼저 뺀다. temperature τ는 z/τ; top-k/top-p는 후보 제한, greedy는 argmax. reasoning token, tool call 및 일반 텍스트는 모두 같은 autoregressive token 경로를 거치며 파서와 template이 별도로 해석한다.

### 1.3 학습과 추론의 구분

Teacher forcing은 정답 앞부분을 입력으로 두고 각 위치의 다음 토큰을 병렬 예측한다. Cross entropy -log p_target의 미분은 p-onehot(target); backpropagation이 모든 계층에 gradient를 전달한다. Optimizer(AdamW, Muon 계열 등)는 gradient로 parameter를 갱신한다. Qwen4의 정확한 비공개 학습 recipe를 추정해서 단정하지 않는다. Pretraining, continued pretraining, SFT, preference/reinforcement learning은 데이터·목표·시점이 다른 단계다. Inference는 forward만 수행하며 보통 gradient와 optimizer state가 없다. MTP는 여러 미래 위치 예측을 학습시키지만 실제 생성에서 검증이 필요하다.

---

## 1.4 실제로 한 토큰이 다음 토큰을 만드는 과정

먼저 모델이 하는 일을 분리한다. tokenizer는 문자열을 정수 ID로 바꾼다. embedding은 그 ID로 학습된 벡터를 찾는다. decoder layer는 문맥을 반영해 벡터를 계속 변환한다. LM head는 최종 벡터를 vocabulary의 점수로 변환한다. **토큰 ID와 embedding 값, hidden state와 logit은 서로 다른 데이터다.**

~~~mermaid
flowchart LR
 A["문자열"] --> B["Tokenizer: ID"]
 B --> C["Embedding: [T,d]"]
 C --> D["40 decoder layers"]
 D --> E["Final hidden: [T,d]"]
 E --> F["LM head: [T,V] 또는 [1,V]"]
 F --> G["Sampling: 다음 ID"]
 G -.-> C
~~~

예를 들어 작은 모델의 vocabulary가 {나는, 사과, 먹는다}이고 hidden $h=(2,1)^\top$이라고 하자. LM head의 세 행이 각각 $(1,0),(0,1),(1,1)$이면 logits는 $(2,1,3)$이다. greedy라면 세 번째 토큰이 선택된다. 실제 모델은 이 세 행 대신 248,320개 행을 가지고 있다.

**왜 prefill은 여러 위치를 병렬로 처리할 수 있을까?** 입력 문장이 이미 모두 주어져 있기 때문이다. causal mask를 사용하면 i번째 위치가 i보다 뒤의 입력을 참조하지 않으면서도 여러 위치의 행렬곱을 한꺼번에 실행할 수 있다. 반대로 생성 단계에서는 아직 다음 ID를 모르므로 원칙적으로 현재 결과가 다음 step의 입력이다.

## 2. 원형 Transformer: 왜 attention과 KV cache인가

### 2.1 Attention

입력 X[T,d]에서 Q=XW_Q^T, K=XW_K^T, V=XW_V^T. 각 head의 출력은 softmax(QK^T/√d_k + causal mask)V. 미래 위치 j>i를 -∞로 마스킹한다. Q는 검색 질문, K는 검색 색인, V는 검색 결과라는 비유는 유용하지만 실제 모두 학습된 projection이다.

MHA는 H_q=H_kv, MQA는 H_kv=1, GQA는 그 중간. GQA는 여러 Q head가 한 KV head를 공유하므로 KV 저장량은 H_kv에 비례하고 attention 연산량은 여전히 H_q에 비례한다. MLA는 KV를 저차원 latent로 압축하는 다른 계열; Qwen4 QSA를 MLA라고 부르지 않는다.

Attention score와 value aggregation만 세면 한 query가 t개 위치를 참조할 때 4 H_q d_h t FLOPs (K,V head dim 동일 가정). Dense causal prefill은 Σt= T(T+1)/2이므로 약 2H_q d_h T². FlashAttention은 tiled online softmax로 T² score를 HBM에 저장하지 않지만 dense attention 자체의 수학적 FLOPs를 선형으로 만드는 기술은 아니다.

### 2.1a 숫자로 attention 한 번 실행해 보기

현재 query $q=(1,0)^\top$, 과거 두 key $k_1=(1,0)^\top$, $k_2=(0,1)^\top$, value $v_1=(4,0)^\top$, $v_2=(0,2)^\top$라고 하자.

1. 내적: $q^\top k_1=1$, $q^\top k_2=0$.
2. head dimension 2의 scale: scores $(1/\sqrt2,0)$.
3. softmax: $(0.66976,0.33024)$.
4. value weighted sum: $0.66976v_1+0.33024v_2=(2.67904,0.66048)^\top$.

Key는 얼마나 참고할지 결정하는 데 쓰이고, value는 그 가중치로 실제 합산할 내용이다. query와 key가 같다고 value가 같을 필요는 없다. Q/K/V는 같은 hidden에서 출발해 서로 다른 학습 행렬을 거친다.

왜 $1/\sqrt{D}$인가? 평균 0, 분산 1이고 독립인 q/k 성분을 단순 가정하면 $D$개의 곱을 더한 내적의 분산은 $D$다. $\sqrt D$로 나누면 분산이 약 1이 되어 큰 head dimension에서도 softmax가 지나치게 포화되는 현상을 완화한다. 실제 학습된 Q/K는 독립·동분산을 보장하지 않는다.

### 2.1b GQA에서 실제 head 매핑

Qwen4 QSA는 Q head 16개, KV head 2개다. Q0~Q7은 K0/V0를, Q8~Q15는 K1/V1을 공유한다. 각각의 Q는 다른 vector이므로 서로 다른 attention score를 만든다.

| 모델 | Q heads | KV heads | BF16 K/V bytes/token/layer (D=256) |
|---|---:|---:|---:|
| MHA | 16 | 16 | 16,384 |
| GQA | 16 | 2 | 2,048 |
| MQA | 16 | 1 | 1,024 |

계산은 $2\ (\text{K,V})\times H_{kv}\times D\times 2\ (\text{BF16 bytes})$. QK/AV의 head 수는 셋 모두 16이다. **GQA가 KV capacity를 8배 줄여도 attention FLOPs를 8배 줄이지는 않는다.**

### 2.2 위치 정보와 정규화

RoPE는 Q,K의 각 2D 성분에 위치 p에 따른 회전을 적용한다. 내적에 상대 위치가 반영된다. Qwen4는 head_dim=256, partial_rotary_factor=.25, 따라서 64개 성분을 rotary로 처리한다. theta=10,000,000; interleaved M-RoPE는 텍스트와 시각 위치를 함께 다룬다. 길이 지원과 길이별 품질은 별개다.

RMSNorm(x)=γ⊙x/√(mean(x²)+ε). LayerNorm과 달리 평균을 빼지 않는다. zero-centered γ를 쓰는 구현에서는 실효 scale이 1+weight인 경우가 있으므로 소스 확인. Residual connection은 x+f(x), gradient 전달과 정보 보존에 유리하다. SwiGLU FFN은 down(SiLU(gate(x))⊙up(x)); SiLU(x)=x sigmoid(x). 활성 함수와 곱이 비선형성을 만든다.

### 2.3 Prefill과 decode

Prefill은 prompt 토큰들을 처리하고 마지막 위치의 logits로 첫 출력 토큰을 뽑을 수 있다. Decode는 새 토큰을 처리하여 다음 토큰을 만든다. 과거 위치의 K,V는 causal 구조에서 변경되지 않으므로 cache에 저장한다. Q는 현재 query에서만 필요해 일반적으로 보존하지 않는다. cache가 없으면 과거를 포함하여 forward를 재계산해야 한다. prefix caching은 다른 요청의 동일한 prefix를 재사용하는 기능이고, KV cache는 한 요청의 기본 재사용이다.

Continuous batching은 각 iteration마다 완료된 sequence를 교체한다. PagedAttention은 논리 토큰을 물리 블록으로 매핑해 메모리 단편화를 줄인다. Chunked prefill은 긴 prompt를 나누어 decode와 섞어 처리할 수 있게 한다. 셋은 서로 다른 최적화다.

---

## 2.4 SwiGLU FFN의 원리

Attention이 서로 다른 토큰에서 정보를 모은다면, FFN은 모인 정보를 각 위치에서 비선형으로 변환한다. 여기서 'feed-forward'는 이전 토큰 상태를 직접 갱신하지 않는 위치별 연산이라는 뜻이다.

Qwen4 expert의 작은 hidden $d=2$, intermediate $m=1$ 예제: $h=(2,1)^\top$, $W_g=(1,0)$, $W_u=(0,3)$, $W_d=(1,-1)^\top$.

- Gate: $W_gh=2$; $\mathrm{SiLU}(2)\approx1.7616$.
- Up: $W_uh=3$.
- Elementwise product: $1.7616\times3=5.2848$.
- Down: $(5.2848,-5.2848)^\top$.

Gate가 up의 각 성분을 입력에 따라 얼마나 통과시킬지 결정한다. 세 행렬의 parameter 수는 $md+md+dm=3dm$, GEMM FLOPs는 토큰당 $6dm$. 실제 expert $d=2048,m=512$에 그대로 대입하면 된다.

## 핵심 유도: Attention은 왜 제곱 비용인가?

입력 길이 $T$, hidden size $d$, query head $H_q$, KV head $H_{kv}$, head dimension $D$로 표기한다. **$d$와 $H_qD$가 항상 같지는 않다.** Qwen4에서는 2048과 4096으로 다르다.

| 단계 | 출력 shape (batch 생략) | GEMM FLOPs |
|---|---|---:|
| Q projection | $[T,H_q,D]$ | $2TdH_qD$ |
| K projection | $[T,H_{kv},D]$ | $2TdH_{kv}D$ |
| V projection | $[T,H_{kv},D]$ | $2TdH_{kv}D$ |
| QK transpose | $[H_q,T,T]$ | causal 유효 위치 $H_qDT(T+1)$ |
| AV | $[H_q,T,D]$ | causal 유효 위치 $H_qDT(T+1)$ |
| O projection | $[T,d]$ | $2TH_qDd$ |

QK와 AV 각각에서 길이 $i$인 내적이 필요하다. 따라서 causal attention의 유효 MAC 기반 FLOPs는

$$F_{attn}(T)=4H_qD\sum_{i=1}^{T}i=2H_qDT(T+1)$$

Decode에서 새 query가 길이 $t$를 참조한다면 $4H_qDt$이다. **마스크가 있다고 모든 구현이 삼각형만 계산하는 것은 아니다.** 커널의 padding과 tile 경계가 실제 실행량을 바꾼다.

### 작은 예제: dot product와 outer product

$$q=[1,2],\quad k=[3,4],\quad v=[5,6]$$

$$qk^\top=11,\qquad k^\top v=\begin{bmatrix}15&18\\20&24\end{bmatrix}$$

내적은 하나의 scalar 점수, 외적은 하나의 matrix 상태를 만든다. 이 차이가 QSA와 GDN의 구조적 출발점이다.

### RoPE의 기하학

2차원 rotation $R(\theta)$에 대해 $R(a)^\top R(b)=R(b-a)$. 따라서

$$(R(p\theta)q)^\top(R(s\theta)k)=q^\top R((s-p)\theta)k$$

즉 query와 key를 회전시키면 상대 위치가 내적에 반영된다. 전체 hidden을 회전시키는 것이 아니라 지정된 head 성분에 적용한다.

### KV cache 불변성

```mermaid
flowchart LR
 P[Prompt x1 x2 x3] --> K[Prefill K1 V1 K2 V2 K3 V3]
 K --> D[Decode x4: append K4 V4]
 D --> E[Decode x5: append K5 V5]
 D --> Q[Q4 reads past keys and values]
 E --> R[Q5 reads past keys and values]
```

Causal mask 아래에서 새 토큰은 기존 토큰의 표현을 바꾸지 않는다. 따라서 기존 K/V를 다시 만들 필요가 없다. 단, 모델 weight, position encoding, adapter, multimodal input이 달라지면 동일 ID만으로 cache 재사용이 보장되지 않는다.

> [!IMPORTANT]
> Cache는 계산을 없애는 것이 아니라 **이미 수행한 계산 결과를 저장해 재사용**한다. QK/AV 자체는 여전히 실행된다. FlashAttention은 중간 score의 HBM IO를 줄이고 GQA는 K/V 저장량을 줄인다. 서로 대체 관계가 아니다.

<details><summary>연습 · Qwen4의 Q/K/V projection을 직접 계산하라</summary>

Q head 16, KV head 2, head dim 256일 때 일반 gated Q를 제외한 Q/K/V 합계 output width는 4096+512+512=5120. 1 token projection은 $2\times2048\times5120=20,971,520$ FLOPs. 실제 Qwen4 Q output gate가 포함되면 Q projection width가 추가로 4096 증가한다.

</details>
