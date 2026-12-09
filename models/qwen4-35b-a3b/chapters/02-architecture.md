# 02 · Qwen4의 핵심 아키텍처

> **Qwen4 Inference Engineering · 제3판**  
> [학습 지도](../README.md) · [근거 및 검증 범위](06-reference.md)

## 3. Qwen4 실제 모델 구성

출처 [1][2][3]. config의 full_attention 이름은 이 모델에서 QSA 배치를 나타낸다.

| 항목 | 설정 |
|---|---:|
| hidden size d | 2048 |
| vocab V | 248320 |
| text decoder layers | 40 |
| GDN / QSA | 30 / 10 (3:1 반복) |
| QSA Q / KV heads | 16 / 2 |
| QSA head dim | 256 |
| indexer Q / K heads, dim | 4 / 1, 128 |
| indexer compression / budget | 4 / 2048 tokens |
| GDN QK / V heads, dim | 16 / 32, 128 |
| GDN causal conv kernel | 4 |
| recurrent state dtype config | FP32 |
| experts / selected / shared | 256 / 8 / 1 |
| expert intermediate sizes | 512 / 512 |
| residual streams / gate rank | 4 / 256 |
| PLE layer / n-gram | 2 (1-based, 소스 확인) / bigram + trigram |
| PLE heads per n-gram / dim | 8 / 128 (2048 total) |
| max positions | 1,048,576 |
| MTP layers | 1 |
| tied token embeddings | false |

```mermaid
flowchart TD
 A[Token IDs / vision tokens] --> B[Embedding 2048]
 B --> C[Four residual streams]
 C --> D[GDN and MoE x 3]
 D --> E[QSA and MoE x 1]
 E --> F{10 groups completed?}
 F -- No --> D
 F -- Yes --> G[Final stream aggregation and normalization]
 G --> H[LM head 248320 logits]
 H --> I[Sampling / next token]
 J[Hashed bigram trigram PLE] --> D
 H -. MTP proposal / verification .-> I
```

PLE는 모든 반복마다 들어가는 것이 아니라 두 번째 decoder layer (1-based)의 특수 주입이다. 각 GDN/QSA와 MoE sublayer 전후에는 gated residual이 붙는다. 위 그림은 개념도이며 MTP의 실제 입력은 hidden state 및 token embedding을 포함한다.

파라미터 회계: 모델 카드의 35B main + 약 20B PLE + 약 2B MTP와 HF의 약 3.8B active 설명을 구분한다. 약 56~57B checkpoint는 저장되는 전체 tensor의 규모, A3B는 명목 활성 규모다. embedding/LM head/vision/MTP를 포함하는 정의에 따라 달라지므로 실제 FLOPs는 각 projection으로 계산한다. 공식 vLLM 공개 수치는 BF16 model 72.7 GB + table 41 GB, FP8 model 39.7 GB + table 20.5 GB이다. GPU resident footprint는 CPU table offload와 quantization 및 MTP 사용 여부에 좌우된다.

---

## 4. Gated DeltaNet (GDN): recurrent memory의 원천 기술

### 4.0 왜 과거를 행렬 하나에 저장하려는가?

[01단원](01-foundations.md)에서 attention은 현재 query마다 과거의 모든 key와 내적한 다음 value를 합산했다. Softmax를 잠시 제거하고, column vector를 사용해 다음처럼 써 보자.

$o_t=\sum_{i=1}^{t}v_i(k_i^\top q_t)$

괄호 안은 scalar이므로 $v_i(k_i^\top q_t)=(v_i k_i^\top)q_t$로 바꿀 수 있다. 합을 먼저 구하면

$S_t=\sum_{i=1}^{t} k_i v_i^\top,\qquad o_t=S_t^\top q_t.$

$S_t=S_{t-1}+k_t v_t^\top.$

과거 key/value를 매번 저장하고 읽을 필요 없이 고정 크기 행렬에 외적을 더할 수 있다. 이 예시는 **softmax 없는 비정규화 linear attention**이고, 일반 softmax attention과 동치가 아니다. Kernel feature map 기반 normalized linear attention은 별도의 분모 상태도 필요할 수 있다.

예: $k_1=(1,0)^\top,v_1=(3,5)^\top$, $k_2=(0,1)^\top,v_2=(7,8)^\top$라면

$S=\begin{bmatrix}3&5\\7&8\end{bmatrix}.$

$q=(1,0)^\top$이면 첫째 행에 대응하는 $(3,5)^\top$를 읽고, $q=(0,1)^\top$이면 둘째 행의 $(7,8)^\top$를 읽는다. 그런데 똑같은 key로 새로운 값을 더하면 이전 값이 그대로 섞인다. 이것이 Delta Rule이 해결하려는 문제다.

### 4.1 선형 attention으로 가는 길

일반 softmax attention에서는 softmax(QK^T)가 비선형이라 K^TV를 선계산하는 식의 단순 결합법칙을 쓸 수 없다. softmax를 제거하거나 feature map φ로 대체한 linear attention에서는 φ(q)^T[Σ φ(k_i)v_i^T]처럼 연산을 재배치할 수 있다. 상태 S=Σkv^T는 고정 크기. 그러나 단순 누적은 오래된 정보가 섞이고 비슷한 key가 서로 간섭한다. RNN/SSM도 과거를 state로 압축하지만 각 방식의 state update가 다르다. Mamba의 선택적 state update와 Delta Rule을 결합한 GDN [5]이 이 모델에 사용된다.

### 4.2 Delta rule 유도

S를 key→value 연상 기억으로 해석한다. 현재 k로 회상한 값은 S^T k. 원하는 v와 차이 e=v-S^T k. 손실 1/2||v-S^T k||²의 S에 대한 gradient는 -ke^T. gradient descent 한 번은 S←S+βke^T가 된다. 여기에 forget gate α∈(0,1)을 추가한 모델의 순서:

```text
Sbar = alpha * S_prev                  # decay
v_hat = Sbar.T @ k                     # existing association
delta = beta * (v - v_hat)              # error correction
S_new = Sbar + outer(k, delta)           # overwrite-like update
o = S_new.T @ q                         # read
```

이는 학습 시 optimizer가 모델 weight를 업데이트하는 과정이 아니라 **inference 중 요청별 state를 갱신하는 recurrence**이다. β와 α는 입력에 의해 바뀐다. 실제 코드에서 β=sigmoid(b), log-decay g=-exp(A_log)*softplus(a+dt_bias), α=exp(g). Q/K L2 normalization, Q의 1/√128 scaling 및 output gate도 사용한다. [4]의 Qwen4MoeTextGatedDeltaNet 및 torch_recurrent_gated_delta_rule 참조.

예제: d_k=d_v=2, S=0, α=1, β=1, k=[1,0], v=[3,5]. outer(k,v)=[[3,5],[0,0]]. 동일한 k로 v=[7,8]을 주면 delta=[4,3], 상태의 첫 행은 [7,8]이 된다. 단순 누적은 [10,13]이 되어 기존 연상을 덮어쓰지 못한다. key가 직교하지 않으면 상호 간섭할 수 있다. GDN은 모든 토큰의 완전한 복사본을 보존하지 않는다.

### 4.2a Delta Rule을 미분으로 한 줄씩 유도

$k$는 저장 주소 역할을 하는 column vector, $v$는 저장할 값, $S$는 요청의 기억 행렬이다. 현재 기억에서 읽은 값 $\hat v=S^\top k$. 성분으로 쓰면 $\hat v_j=\sum_i S_{ij}k_i$.

$L(S)=\frac12\sum_j(v_j-\hat v_j)^2.$

$S_{ab}$ 하나를 바꿀 때 $\hat v_j$에 미치는 영향은 $j=b$인 경우만 $k_a$이고 나머지는 0이다. 연쇄법칙을 적용하면

$\frac{\partial L}{\partial S_{ab}}=(\hat v_b-v_b)k_a.$

모든 성분을 행렬로 모으면 $\nabla_S L=k(\hat v-v)^\top=-k(v-S^\top k)^\top$. Gradient descent의 뺄셈을 대입한다.

$S_{\rm new}=S-\beta\nabla_S L=S+\beta k(v-S^\top k)^\top.$

여기까지는 forget gate 없는 Delta Rule이다. **GDN은 이 계산을 먼저 $\bar S=\alpha S_{\rm prev}$로 감쇠시킨 기억에 적용한다.** 따라서

$\begin{aligned}
 S_t&=\bar S+\beta k(v-\bar S^\top k)^\top\\
 &=\bar S+\beta kv^\top-\beta kk^\top\bar S\\
 &=(I-\beta kk^\top)\alpha S_{\rm prev}+\beta kv^\top.
\end{aligned}$

$kk^\top$는 key 방향으로의 projection과 관련된다. key가 단위 벡터라면 $\beta=1$일 때 그 방향의 기억을 정확히 덮어쓰고, 직교하는 방향의 기억은 decay 이외에는 변경하지 않는다. 실제 GDN은 Q/K를 L2 normalize하고 Q를 $1/\sqrt{128}$로 scale한다. $\alpha=\exp(-\exp(A_{\log})\mathrm{softplus}(a+dt_{\rm bias}))$, $\beta=\sigma(b)$로 입력마다 달라진다.

**예제 — 기억 지우기와 쓰기를 분리한다.** $S_{\rm prev}=\begin{bmatrix}4&2\\6&8\end{bmatrix}$, $\alpha=0.5$, $k=(1,0)^\top$, $v=(8,6)^\top$, $\beta=0.5$.

| 단계 | 값 |
|---|---|
| 감쇠 $\bar S$ | [[2,1],[3,4]] |
| 기존 회상 $\bar S^\top k$ | [2,1] |
| 오차 $v-\hat v$ | [6,5] |
| 오차의 절반 | [3,2.5] |
| 새 상태 $S_t$ | [[5,3.5],[3,4]] |
| $q=(1,0)^\top$로 읽기 (scale 생략) | [5,3.5] |

다른 방향의 기억은 감쇠만 받았다. 이 원리를 이해해야 60 MiB라는 고정 상태가 단순한 KV 축소판이 아니라는 것을 이해할 수 있다.

### 4.3 실제 shape 및 cache

입력 h[2048]에서 Q,K 각각 [16,128], V,Z 각각 [32,128], a,b 각각 [32]. QKV projection은 8192, z는 4096, a/b는 각각 32. QKV에 depthwise causal conv(kernel=4)를 적용하고 Q/K를 V head 수에 맞추어 공유/확장한다. state [32,128,128] = 524,288 elements/layer. GDN 출력 [32,128]→[2048]. norm 및 sigmoid output gate 후 out projection.

GDN cache는 per-token K,V 목록이 아니라 per-request recurrent matrix와 최근 convolution history이다. FP32 상태 하나는 2 MiB/layer, 30층은 60 MiB/request. 최소 history 3×8192 BF16×30 = 1.40625 MiB; 엔진이 4칸 또는 rollback state를 할당하면 증가한다. 실제 vLLM allocation은 cache spec를 확인한다.

### 4.4 Prefill의 병렬화

순차 recurrence 그대로 수행하면 길이 T가 길어질수록 GPU 병렬성이 부족하다. recurrence를 affine update 형태 S_t=A_t S_prev+B_t로 재표현하여 associative composition (A2 A1, A2 B1+B2)을 이용하거나, chunkwise delta rule로 intra-chunk 행렬 연산과 inter-chunk state propagation을 결합한다. GDN 논문은 이 병렬화와 효율을 다룬다. 정확한 prefill FLOPs는 chunk size와 triangular solve 구현에 따라 달라지므로 decode recurrence FLOPs×T를 실제 kernel FLOPs라고 단정하지 않는다.

Decode는 fixed state여도 무료가 아니다. 매 iteration state read/write가 발생하며 60 MiB 상태를 전부 HBM에서 읽고 쓰는 단순 traffic 모델이면 120 MiB/request/step. 실제 fused kernel과 locality에 따라 다르다. 짧은 prompt에서는 이 고정 비용이 dense GQA 대비 불리할 수 있다.

---

## 5. Qwen Sparse Attention (QSA): 길이 선택형 검색

GDN은 압축 기억이고 QSA는 과거 특정 위치의 K,V를 직접 다시 읽는 구조이다. QSA는 전체 길이에서 중요한 토큰을 선택하는 학습된 indexer를 사용한다. window attention처럼 최근 N개만 보는 구조가 아니다.

### 5.1 알고리즘

1. token별 index key를 4-token micro-block 단위로 평균/압축한다. Query는 4개 head, key는 shared 1개, head dim=128.
2. 현재 query로 과거 완료된 block의 관련도 점수를 계산한다. 개념적으로 q_idx·k_idx와 head별 score aggregation; 공개 reference는 head별 dot product의 ReLU 합을 √128로 나누어 점수화한다. compressed key는 mean → RMSNorm → group-start RoPE 순서로 생성한다. backend별 kernel은 별도 확인한다.
3. 상위 512개 block을 선택한다. 즉 최대 2048개 완료-block 토큰과 현재 미완료 block(최대 3개).
4. 선택된 토큰에 실제 QSA GQA(16 Q/2 KV, dim256)를 적용한다. causal mask 유지.
5. sigmoid attention output gate 및 projection.

Index의 block 크기 4와 vLLM paged cache의 물리 block-size는 서로 다른 개념이다. 선택 토큰은 query마다 달라지므로 2048개만 저장하면 과거의 다른 token을 이후에 선택할 수 없다. **QSA는 읽기 및 계산을 줄이지 KV resident capacity를 2048 토큰으로 고정하는 것은 아니다.**

### 5.1a QSA를 12개 토큰으로 직접 실행한다

실제 group size 4는 유지하고, 교육용 budget만 4로 줄인다. 토큰 1~4를 group A, 5~8을 B, 9~12를 C라고 부른다. index key를 2차원으로 단순화하고 압축·정규화·RoPE까지 끝난 key가 $A=(1,0), B=(0,1), C=(-1,0)$라고 가정한다.

Index query도 설명을 위해 1 head로 줄여 $q=(0,1)$이라 하자. 점수는 ReLU 내적(공통 scale 생략)이므로 $(0,1,0)$, B가 선택된다. 실제 attention은 원본 토큰 5~8의 QSA K/V를 읽는다. 다음 query가 $(1,0)$이면 A를 선택할 수 있다.

**Indexer의 key는 실제 attention의 key와 별개다.** 원본 QSA K/V는 256 dim, index key는 128 dim이다. 두 projection의 목적과 shape도 다르다.

13번째 토큰까지 진행하면 완료된 3개 block 이외에 미완료 group의 13번째 토큰도 선택될 수 있다. 실제 reference는 이 tail을 budget 밖에 포함한다. 따라서 2048은 완료 group의 최대 선택 토큰 수다. Padding 및 packed sequence에서 physical index를 복원하는 작업도 별도로 있다.

### 5.2 길이별 복잡도

완료 block 수 m=floor(t/4), 실제 선택 토큰 k(t)=min(m,512)*4+t%4. index dot-product의 근사 FLOPs는 2×4×128×m×10=10240m. 실제 sparse attention matmul은 4×16×256×k(t)×10=163840k(t). 짧은 문맥에서 selection을 생략하는 최적화 가능; indexer projection, top-k, softmax, nonlinear activation, memory gather 제외. 여기서 sparse kernel의 논리적 유효 연산만 센다. Transformers eager fallback은 top-k 결과를 dense mask로 구성하여 실제 dense score matmul을 할 수 있으므로 동일한 FLOP 절감이 자동 보장되지는 않는다. 따라서 decode의 attention 본체는 O(min(t,2048)), indexer는 O(t/4). naive prefill index score 전체 합은 O(T²/4), sparse 본체는 O(T×2048). QSA 전체를 무조건 O(T)이라고 말하면 틀린다.

1,048,576 토큰에서 index dot ≈2.684 GFLOPs/새 토큰, sparse QK/AV ≈0.336 GFLOPs. 인덱싱 최적화로 실제 실행 비용이 달라질 수 있다. MTP iteration의 index reuse도 별도 효과다. 비교: 10개 full GQA 레이어에서 같은 길이를 모두 읽는다면 약 171.8 GFLOPs/토큰 (QK/AV만).

### 5.3 NVFP4 KV

NVFP4는 FP4 값과 scale을 사용하는 block-scaled 표현이다. 이상적 예로 16개 값당 FP8 scale 1 byte이면 0.5625 B/element (2/0.5625=3.56배 절감). 실제 layout, global scale, padding, kernel 지원, allocator는 별도다. Qwen4는 해당 cache를 고려해 학습되었고 vLLM은 Hopper/Blackwell 등 특정 backend에서 제공한다 [2]. FP8 weight와 NVFP4 cache는 독립 설정이다. Indexer key dtype도 독립이다. FP4 KV를 사용한다고 MoE 가중치까지 FP4가 되는 것이 아니다.

---

## 6. MoE: 용량과 활성 연산을 분리하기

### 6.0 Dense FFN에서 Sparse MoE로

한 token의 FFN 결과가 $f(h)$라고 하자. 모델의 저장 용량을 늘리기 위해 256개 FFN을 만들어 모든 결과를 합산한다면 연산도 256배 가까이 증가한다. Sparse MoE는 각 입력에 맞는 일부 FFN을 고르는 별도 신경망(Router)을 둔다.

교육용 expert 4개와 top-2 예제: router logits $(2,1,0,-1)$에 softmax를 적용하면 $(0.644,0.237,0.087,0.032)$이다. 첫 두 expert만 선택하고 재정규화하면 $(0.731,0.269)$이다. expert 출력이 각각 $(4,0)$, $(0,8)$이면 routed 출력은 $(2.924,2.152)$이다. Shared expert 출력이 $(1,1)$이고 shared gate가 0.5라면 최종 출력은 $(3.424,2.652)$이다.

선택된 expert의 parameter는 변하지 않는다. 달라지는 것은 **실행할 행렬과 출력 혼합 비율**이다. Router의 softmax/top-k 자체도 연산이고 분산 실행 시 token 이동도 비용이다.


Router logits r=W_r h∈R^256. softmax 후 top8을 선택하고 구현의 설정에 따라 selected probability를 정규화한다. Expert f_i(h)=W_down,i[SiLU(W_gate,i h)⊙W_up,i h]. 결과는 Σp_i f_i(h) + gated shared expert(h). 모든 토큰은 shared expert를 통과한다. training load balancing은 특정 expert 과부하를 막는 목표; 운영 시 분포 균등을 보장하지 않는다.

Expert 한 개: 3×2048×512=3,145,728 weights. layer당 전체 257 experts ≈808.45M weights, 40층 ≈32.34B. 활성 9 experts×40 = 1.132B weights 상당의 GEMM, 약 2.265 GFLOPs/token. Router projection 2×2048×256×40≈0.04194 GFLOPs/token. MoE output gating 및 weighted sum은 별도. 35B 전체 weights를 매 token 읽는다는 뜻이 아니며, batch가 커지면 활성 expert의 합집합이 늘어난다.

균일 독립 routing이라는 근사에서 B tokens가 최소 한 번 선택한 routed expert의 기대 개수는 256×[1-(1-8/256)^B]. B=1→8, 32→약163, 128→약252. 실제 분포와 correlation은 측정해야 한다. Decode batching은 weight reuse를 늘릴 수 있지만 expert별 작은 GEMM과 token dispatch 비용이 문제다.

TP는 한 expert/projection 행렬을 GPU들에 분할, EP는 expert들을 GPU들에 분배하며 all-to-all 등으로 token을 전달, DP는 model replica를 늘려 request를 분배한다. PP는 층을 분할한다. EP와 TP는 같은 것이 아니고, EP의 균형은 routing skew에 영향받는다.

---

## 7. Gated residual 및 N-gram PLE: 숨겨진 비용

### 7.0 Residual이 왜 필요한가?

일반 residual은 $x_{l+1}=x_l+f_l(x_l)$이다. 미분하면 $dx_{l+1}/dx_l=I+J_{f_l}$, 즉 학습 중 gradient가 sublayer의 Jacobian만 통과하지 않고 identity 경로로도 전달된다. 이는 깊은 네트워크 최적화에 유용하지만 모든 gradient 문제를 해결한다는 뜻은 아니다.

Qwen4의 GR은 residual을 4개의 stream으로 확대하고, 현재 입력으로부터 계산한 gate로 stream을 읽고 결과를 다시 주입한다. 초기에는 하나의 embedding을 4개 stream으로 반복하고, 서로 다른 주입 gate 때문에 이후 각 stream이 달라질 수 있다. 아래의 read/write 수식에서 이 구조를 확인한다.



### 7.1 Gated residual

기존 단일 residual [d] 대신 R[4,d]를 유지한다. read gate는 입력에 의존해 각 stream의 특징을 혼합하여 sublayer 입력 [d]를 만들고, write gate는 sublayer 출력 [d]를 stream별 scale로 기존 stream에 누적한다. 즉 네 개의 독립 모델을 실행하는 것이 아니다. lowrank 256의 gate를 사용하여 read/write projection 비용을 줄인다. 4×2048=8192 residual elements/token이고 두 sublayer×40번의 gating이 있다. 공개 reference에서 read gate의 down [256,8192], up [8192,256], write gate의 [4,8192] projection을 확인했다. Attention/MoE 각각 40회, final mixer는 write 없이 1회. 9장에 GEMM 회계를 포함하고, 실제 checkpoint shape는 audit한다. gated residual 논의 및 ablation은 [3]. 단일 residual 대비 activation traffic 증가, gradient 흐름 및 정보 분리의 이점 사이 tradeoff가 있다.

### 7.2 N-gram embedding

일반 embedding이 현재 token ID 하나를 주소로 쓰는 것과 달리 PLE는 최근 2개/3개 token ID 조합을 hash해서 여러 table row를 읽는다. 각 n-gram 8개 head×128 dim, 16개 row를 concatenate하여 2048-dimensional local-pattern feature를 생성한다. hash collision 가능성이 있으나 다수 head가 서로 다른 정보를 학습한다. 실제 구현은 token ID×position별 multiplier를 XOR로 혼합하고, head별 약 1천만 규모의 서로 다른 소수(prime)로 나눈 나머지에 head offset을 더한다. 이전 두 token ID는 cache에 저장하며 EOS/packed sequence 경계는 넘지 않는다. 두 번째 층에서 gated projection, short causal convolution으로 residual에 주입한다. Reference에서 embedding e[2048]→K[4,2048] 및 공유 V[2048], stream별 normalized Q/K dot score의 signed square root와 sigmoid로 V를 조절한다. 8192-channel depthwise conv는 kernel 4, dilation 3으로 9 positions의 history(8192×9×2=144 KiB, BF16 가정) 필요. 실제 cache allocation은 별도.

테이블은 약 20.5B parameters이지만 token당 lookup은 2048 values(이상적 BF16 4096 bytes / FP8 2048 bytes). 전체 table에 GEMM하지 않는다. CPU pinned memory로 table을 offload하고 GPU layer 연산 중 side stream으로 gather를 겹치는 구현 [2]이 중요하다. CPU DRAM capacity, NUMA affinity, PCIe bandwidth/latency, pinned memory, pod memory limit을 별도로 고려한다. FP8 table 약 20.5 GB는 host RAM에 상주할 수 있으므로 GPU weight size와 분리한다. replica마다 중복되거나 TP ranks 간 공유되는지는 엔진 구현 확인. P/D handoff에는 hash 자체에 필요한 최근 token ID와 PLE convolution state 또는 이를 재구성할 충분한 정보도 필요하다.

---

## 아키텍처를 관통하는 다섯 가지 설계 축

| 기술 | 바꾼 대상 | 얻는 효과 | 대가 |
|---|---|---|---|
| GDN | 과거 K/V 전체 → 연상 기억 행렬 | 고정 크기 상태 | 정확한 과거 토큰 복원 불가, recurrent traffic |
| QSA | 모든 K/V 읽기 → 선택된 K/V 읽기 | 장문 QK/AV 비용 절감 | index scan, 전체 KV 보존, gather |
| MoE | 모든 FFN weight 활성 → 일부 expert 활성 | capacity 대비 작은 연산량 | expert weight residency, 불균형, 통신 |
| GR | 단일 residual → 4 streams와 gated mixing | 입력별 정보 혼합·주입 | 추가 projection, activation traffic |
| PLE | 국소 패턴 → hashed lookup | 대규모 저연산 기억 | CPU DRAM/PCIe, hash collision |

## 실제 소스와 수식의 대응

2026-12-09에 읽은 [Qwen4 Transformers 구현](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) (blob SHA `24925750f88ca2b5887164335cdaf8fa989c921e`)에 다음 내용을 직접 대조했다. GitHub main은 이후 변경될 수 있다.

| 구현 | 함수 및 위치 | 확인 내용 |
|---|---|---|
| GDN recurrence | [385–449](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L385-L449) | grouped value head, FP32, decay → delta → read |
| GDN projection | [461–561](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L461-L561) | QKV/Z/A/B, depthwise conv |
| MoE | [707–745](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L707-L745) | softmax/top-k, shared expert sigmoid gate |
| N-gram | [796–908](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L796-L908) | hash, prime mod, EOS boundary, 2-token history |
| PLE | [912–991](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L912-L991) | key/value projection, gated signed-root, dilated conv |
| QSA | [1184–1247](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1184-L1247), [1295–1362](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1295-L1362), [1402–1470](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1402-L1470) | compression/partial tail, QK index, gated Q |
| GR + layer | [1494–1575](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1494-L1575) | low-rank gates 및 두 번째 layer PLE |
| Full forward | [1663–1683](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1663-L1683) | embedding repeat, 40층, final mixer |

### Gated residual 수식

$R\in\mathbb R^{4\times2048}$를 stream별 RMSNorm한 결과를 $\widetilde R$라 한다. flatten된 입력 $r$에 대해

$g=\sigma(W_{up}\,\mathrm{SiLU}(W_{down}r/4)),$
$x=\frac14\sum_{j=1}^{4}g_j\odot\widetilde R_j,$
$u=2\sigma(W_{inject}r/4),\qquad R'_j=R_j+u_j f(x).$

$g$는 8192개의 feature-wise gate, $u$는 4개의 scalar injection gate다. 마지막 mixer는 injection이 없다. 따라서 4 streams는 독립 transformer 4개가 아니다.

### N-gram table 크기의 유도

2-gram 및 3-gram 각각 8개 head, head당 약 10M rows × 128 dimensions.

$16\times10^7\times128=20.48\times10^9\ \mathrm{parameters}$

실제 prime size 및 divisor padding 때문에 정확한 수치는 소폭 다르다. Token마다 읽는 값은 16 rows×128=2048 elements뿐이다. 20B 전체가 매 token에 활성되는 GEMM은 없다.

## GDN: recurrence를 affine transformation으로 유도

4장의 $\bar S=\alpha S$를 delta rule에 대입하면

$$S_t=\alpha_t(I-\beta_t k_tk_t^\top)S_{t-1}+\beta_t k_tv_t^\top.$$

$$A_t=\alpha_t(I-\beta_t k_tk_t^\top),\quad B_t=\beta_tk_tv_t^\top$$

두 토큰을 합성하면 $S_2=A_2A_1 S_0+A_2 B_1+B_2$. 합성 연산은 associative이므로 parallel scan과 chunkwise 계산의 출발점이 된다. 실제 GDN kernel은 거대한 $A_t$를 매 토큰 직접 구성할 필요가 없다. rank-one 구조와 chunkwise algebra를 이용한다.

```mermaid
flowchart LR
 X["h [2048]"] --> P["Q K V projection"]
 X --> Z["z a b projection"]
 P --> C["Causal conv + Q/K normalization"]
 C --> M["S_prev [32,128,128]"]
 Z --> M
 M --> S["S_new [32,128,128]"]
 S --> R["Read with q"]
 R --> G["Norm + output gate"]
 G --> O["O projection [2048]"]
```

> [!NOTE]
> recurrent matrix는 요청별 데이터다. Weight와 별개이며, training의 gradient update와도 별개다. TP로 state를 나눌 때에는 실제 head layout을 확인해야 한다.

## QSA: index와 KV의 다른 생명주기

```mermaid
flowchart TD
 H["All previous tokens: K/V retained"] --> B["4-token compressed index blocks"]
 Q["Current query"] --> I["Indexer: score all eligible blocks"]
 B --> I
 I --> T["Select up to 512 blocks"]
 T --> G["Gather up to 2048 tokens + partial block"]
 H --> G
 G --> A["GQA QK + softmax + AV"]
 A --> O["Gated output projection"]
```

**반례:** 길이 1M에서 이전 query가 고른 2048개만 cache에 남기면 다음 query가 다른 오래된 위치를 선택할 때 복원이 불가능하다. 선택 budget은 capacity limit이 아니다.

Indexer dot-product 비용과 selected attention 비용이 같아지는 점:

$$10240\lfloor t/4\rfloor=163840\times2048$$

$t\approx131072$. 128Ki 이후에는 단순 full-scan 모델에서 indexer dot-product가 sparse QK/AV보다 커진다. 이것이 장문에서도 무조건 일정한 decode cost가 아닌 이유다.

## MoE: 하나의 expert를 직접 펼치기

| Tensor | Shape | weights |
|---|---|---:|
| Gate | [512, 2048] | 1,048,576 |
| Up | [512, 2048] | 1,048,576 |
| Down | [2048, 512] | 1,048,576 |
| 합계 | — | 3,145,728 |

하나의 token은 layer당 8 routed + 1 shared를 실행한다. 하나의 BF16 expert는 정확히 6 MiB. 40층 전체 expert weights는 257×40×6 MiB=60.234375 GiB. 활성 weight 집합(한 token)은 9×40×6 MiB=2.109375 GiB다. 전자는 residency, 후자는 batch1의 논리적 weight read 집합이다. 실제 HBM traffic은 cache reuse 및 quantization에 좌우된다.

### Expert occupancy: batch 크기와 연산 효율

| batch tokens | 기대 distinct routed experts/layer | 평균 tokens/routed expert (전체 256) |
|---:|---:|---:|
| 1 | 8.0 | 0.03125 |
| 8 | 57.4 | 0.25 |
| 32 | 163.3 | 1 |
| 64 | 222.4 | 2 |
| 128 | 251.6 | 4 |

균일 독립 routing 가정. Batch128에서도 평균 expert batch는 4다. Dense FFN과 같은 batch GEMM 효율을 기대하기 어렵다. Prefill에서는 많은 token을 한꺼번에 dispatch하므로 상황이 달라진다.

<details><summary>연습 · 왜 35B와 A3B의 비율이 속도 비율이 아닌가?</summary>

Expert 계산량은 줄지만 비-expert projection, LM head, recurrent state, index scan, routing, kernel launch, weight residency는 줄지 않거나 별도 비율로 감소한다. 따라서 35/3배 속도 향상을 보장하지 않는다.

</details>
