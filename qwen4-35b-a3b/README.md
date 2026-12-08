# Qwen4-35B-A3B 아키텍처 및 LLM Inference Engineering 학습서

> 기준: 2026-12-09, 공식 BF16 config (a356675), 공식 모델 카드, Qwen3.8-Next 설계 논문, Transformers 및 vLLM 구현. 
> 목표: 모델이 왜 이렇게 설계되었는지 수학적으로 이해하고, 직접 FLOPs·메모리·통신량을 산출하여 서빙 아키텍처를 선택한다.
> 범위: 텍스트 추론 중심. 멀티모달, 학습, MTP, 양자화는 별도 절로 연결한다. 아래 계산은 명시된 가정의 논리적 연산량이며 GPU 측정값이 아니다. 본 문서는 공개 정보만 사용한다.

## 0. 학습 지도

| 단계 | 학습 항목 | 스스로 답해야 할 질문 |
|---|---|---|
| 1 | 선형대수, 확률, 토큰화, 학습 | 가중치 한 개가 FLOP 두 개라는 말은 언제 성립하는가? |
| 2 | Transformer, causal mask, RoPE, GQA | 왜 KV cache를 저장할 수 있고 Q는 저장하지 않는가? |
| 3 | GDN, recurrence, chunkwise | 고정 크기 상태는 무엇을 기억하고 무엇을 잃는가? |
| 4 | QSA, indexer, block selection | 2K 토큰만 읽는데 왜 1M 토큰의 KV를 저장하는가? |
| 5 | MoE, gated residual, N-gram PLE | 35B / A3B / 56B는 각각 어떤 수치인가? |
| 6 | LM head, ridge regression, LoRA | 가중치 병합이 언어 조건부 logit 보정이 되는 이유는? |
| 7 | FLOPs, cache, HBM, GPU Roofline | 토큰 길이와 batch가 병목을 어떻게 바꾸는가? |
| 8 | vLLM, MTP, TP/EP/DP, PDD | 분리 배치가 GPU당 goodput을 향상시키는 조건은? |
| 9 | 실습, 소스 추적, 검증 | 계산과 실제 엔진을 어떻게 대조하는가? |

**핵심:** Qwen4는 기존 dense Transformer의 작은 변형이 아니다. GDN으로 장기 문맥을 압축하고 QSA로 과거의 특정 토큰에 접근하며, sparse MoE로 FFN 연산을 줄이고, PLE로 국소 패턴을 대규모 테이블에 담는다. 각 장치가 서로 다른 비용을 최적화한다.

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

## 2. 원형 Transformer: 왜 attention과 KV cache인가

### 2.1 Attention

입력 X[T,d]에서 Q=XW_Q^T, K=XW_K^T, V=XW_V^T. 각 head의 출력은 softmax(QK^T/√d_k + causal mask)V. 미래 위치 j>i를 -∞로 마스킹한다. Q는 검색 질문, K는 검색 색인, V는 검색 결과라는 비유는 유용하지만 실제 모두 학습된 projection이다.

MHA는 H_q=H_kv, MQA는 H_kv=1, GQA는 그 중간. GQA는 여러 Q head가 한 KV head를 공유하므로 KV 저장량은 H_kv에 비례하고 attention 연산량은 여전히 H_q에 비례한다. MLA는 KV를 저차원 latent로 압축하는 다른 계열; Qwen4 QSA를 MLA라고 부르지 않는다.

Attention score와 value aggregation만 세면 한 query가 t개 위치를 참조할 때 4 H_q d_h t FLOPs (K,V head dim 동일 가정). Dense causal prefill은 Σt= T(T+1)/2이므로 약 2H_q d_h T². FlashAttention은 tiled online softmax로 T² score를 HBM에 저장하지 않지만 dense attention 자체의 수학적 FLOPs를 선형으로 만드는 기술은 아니다.

### 2.2 위치 정보와 정규화

RoPE는 Q,K의 각 2D 성분에 위치 p에 따른 회전을 적용한다. 내적에 상대 위치가 반영된다. Qwen4는 head_dim=256, partial_rotary_factor=.25, 따라서 64개 성분을 rotary로 처리한다. theta=10,000,000; interleaved M-RoPE는 텍스트와 시각 위치를 함께 다룬다. 길이 지원과 길이별 품질은 별개다.

RMSNorm(x)=γ⊙x/√(mean(x²)+ε). LayerNorm과 달리 평균을 빼지 않는다. zero-centered γ를 쓰는 구현에서는 실효 scale이 1+weight인 경우가 있으므로 소스 확인. Residual connection은 x+f(x), gradient 전달과 정보 보존에 유리하다. SwiGLU FFN은 down(SiLU(gate(x))⊙up(x)); SiLU(x)=x sigmoid(x). 활성 함수와 곱이 비선형성을 만든다.

### 2.3 Prefill과 decode

Prefill은 prompt 토큰들을 처리하고 마지막 위치의 logits로 첫 출력 토큰을 뽑을 수 있다. Decode는 새 토큰을 처리하여 다음 토큰을 만든다. 과거 위치의 K,V는 causal 구조에서 변경되지 않으므로 cache에 저장한다. Q는 현재 query에서만 필요해 일반적으로 보존하지 않는다. cache가 없으면 과거를 포함하여 forward를 재계산해야 한다. prefix caching은 다른 요청의 동일한 prefix를 재사용하는 기능이고, KV cache는 한 요청의 기본 재사용이다.

Continuous batching은 각 iteration마다 완료된 sequence를 교체한다. PagedAttention은 논리 토큰을 물리 블록으로 매핑해 메모리 단편화를 줄인다. Chunked prefill은 긴 prompt를 나누어 decode와 섞어 처리할 수 있게 한다. 셋은 서로 다른 최적화다.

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
| PLE layer / n-gram | 2 (1-based) / bigram + trigram |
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

PLE는 모든 반복마다 들어가는 것이 아니라 두 번째 decoder layer의 특수 주입이다. 각 GDN/QSA와 MoE sublayer 전후에는 gated residual이 붙는다. 위 그림은 개념도이며 MTP의 실제 입력은 hidden state 및 token embedding을 포함한다.

파라미터 회계: 모델 카드의 35B main + 약 20B PLE + 약 2B MTP와 HF의 약 3.8B active 설명을 구분한다. 약 56~57B checkpoint는 저장되는 전체 tensor의 규모, A3B는 명목 활성 규모다. embedding/LM head/vision/MTP를 포함하는 정의에 따라 달라지므로 실제 FLOPs는 각 projection으로 계산한다. 공식 vLLM 공개 수치는 BF16 model 72.7 GB + table 41 GB, FP8 model 39.7 GB + table 20.5 GB이다. GPU resident footprint는 CPU table offload와 quantization 및 MTP 사용 여부에 좌우된다.

## 4. Gated DeltaNet (GDN): recurrent memory의 원천 기술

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

이는 학습 시 optimizer가 모델 weight를 업데이트하는 과정이 아니라 **inference 중 요청별 state를 갱신하는 recurrence**이다. β와 α는 입력에 의해 바뀐다. 실제 코드에서 β=sigmoid(b), log-decay g=-exp(A_log)*softplus(a+dt_bias), α=exp(g). Q/K normalization 및 output gate도 사용한다. [4]의 Qwen4MoeTextGatedDeltaNet 및 torch_recurrent_gated_delta_rule 참조.

예제: d_k=d_v=2, S=0, α=1, β=1, k=[1,0], v=[3,5]. outer(k,v)=[[3,5],[0,0]]. 동일한 k로 v=[7,8]을 주면 delta=[4,3], 상태의 첫 행은 [7,8]이 된다. 단순 누적은 [10,13]이 되어 기존 연상을 덮어쓰지 못한다. key가 직교하지 않으면 상호 간섭할 수 있다. GDN은 모든 토큰의 완전한 복사본을 보존하지 않는다.

### 4.3 실제 shape 및 cache

입력 h[2048]에서 Q,K 각각 [16,128], V,Z 각각 [32,128], a,b 각각 [32]. QKV projection은 8192, z는 4096, a/b는 각각 32. QKV에 depthwise causal conv(kernel=4)를 적용하고 Q/K를 V head 수에 맞추어 공유/확장한다. state [32,128,128] = 524,288 elements/layer. GDN 출력 [32,128]→[2048]. norm 및 sigmoid output gate 후 out projection.

GDN cache는 per-token K,V 목록이 아니라 per-request recurrent matrix와 최근 convolution history이다. FP32 상태 하나는 2 MiB/layer, 30층은 60 MiB/request. 최소 history 3×8192 BF16×30 = 1.40625 MiB; 엔진이 4칸 또는 rollback state를 할당하면 증가한다. 실제 vLLM allocation은 cache spec를 확인한다.

### 4.4 Prefill의 병렬화

순차 recurrence 그대로 수행하면 길이 T가 길어질수록 GPU 병렬성이 부족하다. recurrence를 affine update 형태 S_t=A_t S_prev+B_t로 재표현하여 associative composition (A2 A1, A2 B1+B2)을 이용하거나, chunkwise delta rule로 intra-chunk 행렬 연산과 inter-chunk state propagation을 결합한다. GDN 논문은 이 병렬화와 효율을 다룬다. 정확한 prefill FLOPs는 chunk size와 triangular solve 구현에 따라 달라지므로 decode recurrence FLOPs×T를 실제 kernel FLOPs라고 단정하지 않는다.

Decode는 fixed state여도 무료가 아니다. 매 iteration state read/write가 발생하며 60 MiB 상태를 전부 HBM에서 읽고 쓰는 단순 traffic 모델이면 120 MiB/request/step. 실제 fused kernel과 locality에 따라 다르다. 짧은 prompt에서는 이 고정 비용이 dense GQA 대비 불리할 수 있다.

## 5. Qwen Sparse Attention (QSA): 길이 선택형 검색

GDN은 압축 기억이고 QSA는 과거 특정 위치의 K,V를 직접 다시 읽는 구조이다. QSA는 전체 길이에서 중요한 토큰을 선택하는 학습된 indexer를 사용한다. window attention처럼 최근 N개만 보는 구조가 아니다.

### 5.1 알고리즘

1. token별 index key를 4-token micro-block 단위로 평균/압축한다. Query는 4개 head, key는 shared 1개, head dim=128.
2. 현재 query로 과거 완료된 block의 관련도 점수를 계산한다. 개념적으로 q_idx·k_idx와 head별 score aggregation; 공개 reference는 head별 dot product의 ReLU 합을 √128로 나누어 점수화한다. compressed key는 mean → RMSNorm → group-start RoPE 순서로 생성한다. backend별 kernel은 별도 확인한다.
3. 상위 512개 block을 선택한다. 즉 최대 2048개 완료-block 토큰과 현재 미완료 block(최대 3개).
4. 선택된 토큰에 실제 QSA GQA(16 Q/2 KV, dim256)를 적용한다. causal mask 유지.
5. sigmoid attention output gate 및 projection.

Index의 block 크기 4와 vLLM paged cache의 물리 block-size는 서로 다른 개념이다. 선택 토큰은 query마다 달라지므로 2048개만 저장하면 과거의 다른 token을 이후에 선택할 수 없다. **QSA는 읽기 및 계산을 줄이지 KV resident capacity를 2048 토큰으로 고정하는 것은 아니다.**

### 5.2 길이별 복잡도

완료 block 수 m=floor(t/4), 실제 선택 토큰 k(t)=min(m,512)*4+t%4. index dot-product의 근사 FLOPs는 2×4×128×m×10=10240m. 실제 sparse attention matmul은 4×16×256×k(t)×10=163840k(t). 짧은 문맥에서 selection을 생략하는 최적화 가능; indexer projection, top-k, softmax, nonlinear activation, memory gather 제외. 따라서 decode의 attention 본체는 O(min(t,2048)), indexer는 O(t/4). naive prefill index score 전체 합은 O(T²/4), sparse 본체는 O(T×2048). QSA 전체를 무조건 O(T)이라고 말하면 틀린다.

1,048,576 토큰에서 index dot ≈2.684 GFLOPs/새 토큰, sparse QK/AV ≈0.336 GFLOPs. 인덱싱 최적화로 실제 실행 비용이 달라질 수 있다. MTP iteration의 index reuse도 별도 효과다. 비교: 10개 full GQA 레이어에서 같은 길이를 모두 읽는다면 약 171.8 GFLOPs/토큰 (QK/AV만).

### 5.3 NVFP4 KV

NVFP4는 FP4 값과 scale을 사용하는 block-scaled 표현이다. 이상적 예로 16개 값당 FP8 scale 1 byte이면 0.5625 B/element (2/0.5625=3.56배 절감). 실제 layout, global scale, padding, kernel 지원, allocator는 별도다. Qwen4는 해당 cache를 고려해 학습되었고 vLLM은 Hopper/Blackwell 등 특정 backend에서 제공한다 [2]. FP8 weight와 NVFP4 cache는 독립 설정이다. Indexer key dtype도 독립이다. FP4 KV를 사용한다고 MoE 가중치까지 FP4가 되는 것이 아니다.

## 6. MoE: 용량과 활성 연산을 분리하기

Router logits r=W_r h∈R^256. softmax 후 top8을 선택하고 구현의 설정에 따라 selected probability를 정규화한다. Expert f_i(h)=W_down,i[SiLU(W_gate,i h)⊙W_up,i h]. 결과는 Σp_i f_i(h) + gated shared expert(h). 모든 토큰은 shared expert를 통과한다. training load balancing은 특정 expert 과부하를 막는 목표; 운영 시 분포 균등을 보장하지 않는다.

Expert 한 개: 3×2048×512=3,145,728 weights. layer당 전체 257 experts ≈808.45M weights, 40층 ≈32.34B. 활성 9 experts×40 = 1.132B weights 상당의 GEMM, 약 2.265 GFLOPs/token. Router projection 2×2048×256×40≈0.04194 GFLOPs/token. MoE output gating 및 weighted sum은 별도. 35B 전체 weights를 매 token 읽는다는 뜻이 아니며, batch가 커지면 활성 expert의 합집합이 늘어난다.

균일 독립 routing이라는 근사에서 B tokens가 최소 한 번 선택한 routed expert의 기대 개수는 256×[1-(1-8/256)^B]. B=1→8, 32→약163, 128→약252. 실제 분포와 correlation은 측정해야 한다. Decode batching은 weight reuse를 늘릴 수 있지만 expert별 작은 GEMM과 token dispatch 비용이 문제다.

TP는 한 expert/projection 행렬을 GPU들에 분할, EP는 expert들을 GPU들에 분배하며 all-to-all 등으로 token을 전달, DP는 model replica를 늘려 request를 분배한다. PP는 층을 분할한다. EP와 TP는 같은 것이 아니고, EP의 균형은 routing skew에 영향받는다.

## 7. Gated residual 및 N-gram PLE: 숨겨진 비용

### 7.1 Gated residual

기존 단일 residual [d] 대신 R[4,d]를 유지한다. read gate는 입력에 의존해 각 stream의 특징을 혼합하여 sublayer 입력 [d]를 만들고, write gate는 sublayer 출력 [d]를 stream별 scale로 기존 stream에 누적한다. 즉 네 개의 독립 모델을 실행하는 것이 아니다. lowrank 256의 gate를 사용하여 read/write projection 비용을 줄인다. 4×2048=8192 residual elements/token이고 두 sublayer×40번의 gating이 있다. 공개 reference에서 read gate의 down [256,8192], up [8192,256], write gate의 [4,8192] projection을 확인했다. Attention/MoE 각각 40회, final mixer는 write 없이 1회. 9장에 GEMM 회계를 포함하고, 실제 checkpoint shape는 audit한다. gated residual 논의 및 ablation은 [3]. 단일 residual 대비 activation traffic 증가, gradient 흐름 및 정보 분리의 이점 사이 tradeoff가 있다.

### 7.2 N-gram embedding

일반 embedding이 현재 token ID 하나를 주소로 쓰는 것과 달리 PLE는 최근 2개/3개 token ID 조합을 hash해서 여러 table row를 읽는다. 각 n-gram 8개 head×128 dim, 16개 row를 concatenate하여 2048-dimensional local-pattern feature를 생성한다. hash collision 가능성이 있으나 다수 head가 서로 다른 정보를 학습한다. 두 번째 층에서 gated projection, short causal convolution으로 residual에 주입한다. Reference에서 embedding e[2048]→K[4,2048] 및 공유 V[2048], stream별 normalized Q/K dot score의 signed square root와 sigmoid로 V를 조절한다. 8192-channel depthwise conv는 kernel 4, dilation 3으로 9 positions의 history(8192×9×2=144 KiB, BF16 가정) 필요. 실제 cache allocation은 별도.

테이블은 약 20.5B parameters이지만 token당 lookup은 2048 values(이상적 BF16 4096 bytes / FP8 2048 bytes). 전체 table에 GEMM하지 않는다. CPU pinned memory로 table을 offload하고 GPU layer 연산 중 side stream으로 gather를 겹치는 구현 [2]이 중요하다. CPU DRAM capacity, NUMA affinity, PCIe bandwidth/latency, pinned memory, pod memory limit을 별도로 고려한다. FP8 table 약 20.5 GB는 host RAM에 상주할 수 있으므로 GPU weight size와 분리한다. replica마다 중복되거나 TP ranks 간 공유되는지는 엔진 구현 확인. P/D handoff에는 hash 자체에 필요한 최근 token ID와 PLE convolution state 또는 이를 재구성할 충분한 정보도 필요하다.

## 8. LM head 및 multilingual LoRA 병합

### 8.1 LM head는 무엇인가

최종 normalized hidden h∈R^2048, W_out∈R^(248320×2048), z=W_out h. 각 vocabulary token별 logit 1개를 얻는다. weight 508,559,360개, BF16 payload 1,017,118,720 bytes≈0.947 GiB. 전체 logits 계산은 약 1.017 GFLOPs/위치. 입력 embedding과 shape는 같지만 tie_word_embeddings=false이므로 별개 tensor다. 일반 생성에서 prefill의 모든 위치에 LM head를 적용할 필요가 없고 마지막 위치만 필요할 수 있다; prompt logprobs를 요청하면 비용이 커진다. decode는 보통 각 예측 위치마다 수행한다.

LM head는 hidden representation을 언어 토큰 점수로 변환하는 마지막 learned projection. LM head만 바꿔도 같은 h에 대한 분포가 달라진다. 단, 그 결과 샘플링한 token이 다음 forward에 입력되므로 이후 hidden state도 간접적으로 바뀐다.

### 8.2 LoRA 수학

원본 W[V,d], A[r,d], B[V,r], scale s=alpha/r (일반 LoRA). ΔW=sBA, W'=W+ΔW. 동일 입력에 대해 z'=Wh+sB(Ah). low-rank factorization rank(ΔW)≤r. 37 rank라면 A+B=(2048+248320)×37=9,263,616 values, BF16≈17.67 MiB. 37개의 detector로 얻은 값을 vocabulary 공간으로 투영한다. 전체 원본을 없애고 BA로 교체하는 것이 아니라 원본에 delta를 더하고 **결과 weight로 checkpoint를 교체**한다.

LPFchan 공개 adapter [6]의 설명: 모델 hidden activations로 ridge regression 언어 detector를 구하고 language-specific token penalty를 결합하는 training-free 방식(gradient descent fine-tune을 하지 않는다는 뜻이지 데이터/추정이 필요 없다는 뜻은 아님). 2026-12-09 조회 README는 v3.2 rank37 alpha37이다. 사용한 adapter revision은 별도 확인이 필요하다.

Hidden sample X[N,d], language labels Y[N,r]. Ridge 목적 ||XA^T-Y||_F²+λ||A||_F². 정상방정식 A^T=(X^T X+λI)^(-1)X^T Y (실제로 inverse 대신 solve 사용). Ah는 language detector response, B의 각 column은 특정 detector가 활성일 때 token별 logit correction. 한국어 hidden에서 불필요한 한자 token의 logit을 낮추는 방식이다. detector가 hard classification일 필요는 없다. 점수 변화 δ=-2이면 나머지 logits가 동일할 때 상대 odds는 exp(-2)≈0.135배. 언어 모델의 내부 지식 자체를 지우는 것과 다르다. detector가 틀린 영역, multilingual translation, 한자 고유명사, tool JSON, code, bilingual text에서 회귀 가능하다. 저자의 benchmark 주장은 독립 검증 필요.

### 8.3 병합 검증 및 운영

```python
# PEFT A/B orientation, alpha and actual checkpoint revision 검증 후 적용.
# 아래는 비양자화 weight의 수학적 핵심; 전체 모델 저장 스크립트가 아님.
import torch
assert W.shape == (248320, 2048)
assert A.shape[1] == W.shape[1] and B.shape == (W.shape[0], A.shape[0])
scale = alpha / A.shape[0]
with torch.no_grad():
    expected = W.float() + scale * (B.float() @ A.float())
    merged = expected.to(W.dtype)
    h = torch.randn(W.shape[1], dtype=torch.float32, device=W.device)
    live = W.float() @ h + scale * B.float() @ (A.float() @ h)
    torch.testing.assert_close(expected @ h, live, rtol=2e-3, atol=2e-3)
```

실제 checkpoint에서 safetensors index의 weight_map으로 정확한 lm_head key와 shard를 찾아 target tensor만 변경. 임시 파일에 저장 후 원자적 rename, 원본 revision/hash/adapter hash/scale 기록, 나머지 tensors의 shape/dtype/내용 일치 확인. shard 전체 파일 hash는 tensor 하나가 바뀌어도 달라진다. 저장한 shard 파일 개수만으로 올바른 merge임을 증명할 수 없다. GGUF의 output.weight와 HF의 lm_head.weight는 tensor orientation 및 dtype/format이 다를 수 있어 변환 규칙이 필요하다. FP8/FP4 quantized head는 dequant→FP32 merge→requant 및 scale 갱신이 필요할 수 있다. MTP가 동일 lm_head를 공유하는지 별도 head인지 소스에서 확인한다.

병합은 endpoint 호출마다 동적으로 적용하지 않고 배포 모델 전체에 적용된다. runtime LoRA는 A/B 연산 추가 및 adapter routing을 필요로 하고 여러 adapter에 적합하다. 정적 병합은 원본 head와 동일한 shape로 계산해 추가 low-rank GEMM이 없다. vLLM에서 실제 lm_head runtime LoRA 지원 범위는 해당 버전 확인. 품질 비교: ko/en/zh/ja 번역, 코드, 장문 reasoning, tool call, JSON schema, perplexity, logits KL, mixed-script rate, 동일 seed와 sampling config의 paired eval. 실패 시 원본 checkpoint 롤백. 서로 다른 weight revision의 P/D 및 prefix cache namespace를 섞지 않는다.

## 9. 실제 토큰당 FLOPs: 항목별 계산

단위 GFLOP=10^9. 텍스트 main model 1 token, no MTP, no vision encoder. 아래는 bias 없는 projection의 정확한 shape 기반 MAC 근사와 알고리즘 근사를 구분한다. 구현 차이/패딩/softmax/norm/quantization을 모두 계수한 hardware executed FLOPs가 아니다.

| 항목 | 계산식 | GFLOP/token |
|---|---|---:|
| routed+shared expert GEMMs | 2×40×9×3×2048×512 | 2.2649 |
| MoE router | 2×40×2048×256 | 0.04194 |
| GDN QKV/Z/A/B/output | 2×30×2048×(8192+4096+64+4096) | 2.0211 |
| GDN depthwise conv | 2×30×8192×4 | 0.00197 |
| QSA Q(+gate)/K/V/O | 2×10×2048×(8192+512+512+4096) | 0.54526 |
| LM head | 2×2048×248320 | 1.01712 |
| GDN recurrence (근사) | 30×32×128×128×7 | 0.11010 |
| QSA index dot | 10240×floor(t/4) | 길이 의존 |
| QSA selected QK+AV | 163840×k(t) | 길이 의존 |
| Gated residual (80 sublayers + final mixer) | 2×[80×(2×8192×256+8192×4)+2×8192×256] | 0.68472 |
| Indexer QK projection | 2×10×2048×(4+1)×128 | 0.02621 |
| PLE key/value projection + depthwise conv | 2×2048×(8192+2048)+2×8192×4 | 0.04201 |
| Shared expert gate | 2×40×2048 | 0.00016 |
| Norm, elementwise gates, softmax, selection 등 | 별도 | 미계수 |

GDN recurrence의 7계수: state decay 1, K^T S matvec 약2, rank1 update 약2, Q^T S 약2 FLOPs per state cell. delta subtraction/multiply와 L2 normalization, nonlinear gate 등 제외. QSA Q projection은 gated Q를 포함한 2×Hq×dh 가정으로 계산한다. 소스 및 checkpoint shape를 확인해 다른 경우 수정한다.

**계수된 fixed subtotal ≈6.75555 GFLOPs/예측 위치** (LM head 포함). 공개 GDN/MoE 및 Flash-Next 계열 reference 구현의 gate/indexer/PLE matrix shape까지 반영했다. Norm, softmax, elementwise gate, hash, top-k, quant/dequant, padding 등은 제외되므로 hardware executed FLOPs 확정값이 아니다. 실제 checkpoint inventory와 호출 횟수는 audit 실습으로 검증한다. active parameter가 embedding lookup, router, LM head, gated residual의 포함 여부를 설명하지 않으므로 단순 2×3B는 정확하지 않다.

| Context t | index dot GF | sparse QK/AV GF | 계수된 합 GF (approx) |
|---:|---:|---:|---:|
| 1024 | 0.00262 | 0.16777 | 6.926 |
| 8192 | 0.02097 | 0.33554 | 7.112 |
| 32768 | 0.08389 | 0.33554 | 7.175 |
| 131072 | 0.33554 | 0.33554 | 7.427 |
| 262144 | 0.67109 | 0.33554 | 7.762 |
| 1048576 | 2.68435 | 0.33554 | 9.775 |

표는 t가 4의 배수이고 index score를 전부 계산하는 단순 모델. 실제 짧은 길이 경로에서 indexer를 생략할 수 있다. 1M에서 index가 다시 비용을 증가시키는 현상이 핵심이다.

Prefill T개 위치에서 Σ fixed_body + Σ index/selected_attention + 필요한 LM head 위치만 계산한다. 위 fixed subtotal에서 LM head 1.01712 GF를 빼고 T배 한 뒤, 마지막 head 1개와 길이 의존 합을 더한다. GDN chunkwise 실제 연산과 미계수 항목은 별도. Prefix hit H일 경우 새로 수행하는 위치는 H+1…T (cache 복원 비용 별도). Output O개는 보통 prefill 첫 출력 이후 O-1회 decode; speculative verification 및 draft FLOPs는 별도 회계한다.

## 10. KV cache, GDN state 및 실제 HBM capacity

### 10.1 정확한 payload 공식

QSA main KV: Ls×2(K,V)×Hkv×Dh×t×b = 10×2×2×256×t×b.
BF16=20,480 bytes/token =20 KiB/token. FP8=10 KiB/token (scale 제외). NVFP4 ideal value-only=5120 B/token, illustrative scale-inclusive=5760 B/token.

Indexer compressed keys: Ls×floor(t/4)×1×128×b_idx = 640 B/token (BF16), 320 B/token (FP8) asymptotic. partial block 처리에 필요한 history/padding 추가. GDN recurrent 60 MiB/sequence (FP32), conv logical history 1.40625 MiB BF16. PLE state, MTP extra QSA layer, allocation pages, intermediate state snapshots, quant metadata 및 prefix caching은 별도. 아래는 main-only 논리 모델.

| t (tokens) | BF16 KV + BF16 index + GDN/conv GiB | NVFP4 (0.5625 B) + FP8 index + GDN/conv GiB |
|---:|---:|---:|
| 1024 | 0.0801 | 0.0658 |
| 8192 | 0.2211 | 0.1064 |
| 32768 | 0.7045 | 0.2455 |
| 131072 | 2.6381 | 0.8022 |
| 262144 | 5.2162 | 1.5443 |
| 1048576 | 20.6850 | 5.9975 |

수치는 논리 payload 근사, NVFP4 scale 가정 명시. 공식 vLLM blog [2]는 1M context 약 8 GiB라고 보고한다. main-only 가정 결과 ~6 GiB를 실측 8 GiB와 동일시하면 안 된다. MTP cache, scale/padding, hybrid cache grouping, backend별 index/state layout 등 차이의 원인을 engine allocation에서 확인해야 한다. 1M의 10층 main BF16 KV만은 정확히 20 GiB.

고정 state가 NVFP4+FP8 증가분과 같아지는 길이는 약 64.4 MB/6080≈10.6K tokens. 짧은 context에서는 GDN state가 전체 cache의 상당 부분을 차지한다. 요청 수 N에 비례하는 state이고 prefix snapshot/spec rollback의 추가 상태도 존재할 수 있다.

### 10.2 GPU별 capacity

M_budget=GPU_total×gpu_memory_utilization - resident weights - runtime workspace - CUDA graph - other allocations. 실제 KV budget은 엔진 profiling으로 결정된다. N_max≈floor(M_budget/cache_per_seq(t))의 단순식은 main-only 상한; 여러 길이의 sum, block rounding 및 각 cache group의 제약을 확인한다. max_model_len은 길이 제한, max_num_seqs는 scheduling 제한, max_num_batched_tokens는 한 iteration 토큰 제한이지 모두 memory allocation 자체와 동일하지 않다.

예: 모델 및 runtime 제외 후 cache budget이 한 replica 전체에서 80 GiB라고 가정. 128Ki context BF16 ~2.64 GiB→약30개, NVFP4 main payload ~0.80→약99개. 실제 엔진의 할당 효율을 반영하면 더 낮을 수 있다. TP=2/4로 바꾼다고 메모리가 무조건 1/TP가 되지 않는다. QSA KV heads=2라서 TP>2에서 KV replication이 발생할 수 있다. indexer head=1의 replication, GDN V head sharding, residual gate/embedding/MTP 배치도 확인. head sharding의 경우 per-GPU KV head 수는 최소 1개일 수 있다.

### 10.3 상태 검증

vLLM에서 KVCacheSpec / FullAttentionSpec / MambaSpec (실제 클래스 이름은 버전 확인), hybrid cache manager가 생성한 cache groups 및 tensor shapes를 확인한다. logical cache bytes, allocated bytes, active bytes, transferred bytes를 분리한다. Prefix cache hit가 있는 경우 GDN state boundary 및 index partial-block 복원도 맞아야 한다. 동일 prefix에 대해 cold vs cached 결과의 logit 차이를 측정한다.

## 11. GPU Roofline, batch 및 parallelism

GPU peak compute P(FLOP/s), bandwidth BW(B/s), arithmetic intensity I=F/B(FLOP/B). 이상적 throughput bound=min(P,BW×I). latency 하한=max(F/P,B/BW); 독립적으로 overlapped되지 않는 통신/launch는 추가된다. GEMV에서는 weight 2 B당 대략 2 FLOPs라 BF16 I≈1, batch GEMM은 같은 weights를 여러 token에 재사용해 I를 높인다. MoE에서는 expert별 batch size와 union coverage를 사용해야 한다. QSA indexer는 긴 길이에서 compressed keys scan의 compute와 bandwidth가 증가한다. GDN은 고정 state read/write를 하므로 per-request memory traffic이 크다. PLE는 host memory gather가 포함된다.

정확한 GPU 성능 모델: dtype별 tensor-core compute (dense/sparse 수치 구분), BF16/FP8/FP4 kernel availability, FP32 state update 및 vector reduction, HBM bytes, inter-GPU bytes를 분리한다. 예를 들어 effective compute 1 PFLOP/s와 7 GFLOP/token만으로 약 143k token/s라는 compute-only 상한은 얻지만, 절대 실측 throughput 예측값이 아니다. 4.8 TB/s HBM을 예시로 60 MiB state read+write만 고려해도 ~38k token/s의 독립 bandwidth ceiling이 생긴다. 실제 weights, cache, activations 및 통신이 더해진다.

TP/EP를 늘리면 per-GPU 연산과 weight memory를 줄일 수 있지만 collective/dispatch 증가, 작은 GEMM 비효율, KV 복제, host table의 NUMA 등이 발생한다. TP1이 가능한 모델이라면 TP2/4보다 DP 여러 replica가 유리할 수 있다. 긴 context나 높은 concurrency를 위해 TP를 써야 할 수도 있다. GPU별 지원 kernel을 확인하고 단일 GPU부터 확장한다.

## 12. MTP / speculative decoding

일반 autoregression은 토큰 하나씩 target model을 실행한다. MTP는 추가 학습된 draft layer가 여러 후보 token을 제안하고 target이 한 번의 batched verification으로 검증한다. Qwen4 공식 config는 MTP layer=1, vLLM 공개 예제는 draft 3 tokens를 제안한다. draft depth와 MTP layer 수는 같은 개념이 아니다. Greedy에서는 target 결과와 일치하는 prefix를 승인하고, sampling에서는 올바른 acceptance/rejection correction을 사용해야 원본 target 분포를 유지한다. 실제 acceptance rate와 rollback이 throughput을 좌우한다.

단순 cost model: 한 cycle에서 평균 emitted tokens E[A], target verify time T_v, draft T_d, overhead T_o라면 output rate E[A]/(T_v+T_d+T_o). 일반 decode 대비 개선 여부는 E[A]> (T_v+T_d+T_o)/T_base. verification은 여러 query positions를 처리하고 recurrent state를 speculative rollback할 필요가 있어 메모리와 계산이 증가한다. QSA index reuse가 비용을 줄일 수 있지만 정확한 방식은 backend 확인. LM head merge 이후 draft/target 일치율 재검증.

## 13. P/D Disaggregation (PDD) 판단: 작은 active MoE라고 무조건 유리하지 않다

### 13.1 왜 분리하는가

Prefill은 대량 token GEMM 및 장문 indexer, decode는 반복 GEMV/작은 expert GEMM 및 cache/state traffic이 크다. 동일 GPU에서 긴 prefill이 decode iteration에 섞이면 ITL tail이 커질 수 있다. PDD는 prefill과 decode resource pool을 분리하여 TTFT/TPOT SLO를 독립 제어한다. 대신 model replica, GPU 여유분, transfer, routing, state synchronization 비용이 생긴다. Chunked prefill이 이미 간섭을 줄일 수 있으므로 반드시 비교군에 넣는다.

### 13.2 handoff는 단순 KV tensor 하나가 아니다

QSA full context K/V + index compressed keys 및 partial block, GDN recurrent/conv states, PLE local-history state 또는 재구성 정보, token IDs 및 position metadata, MTP cache/state(활성시), connector bookkeeping을 일관되게 인계해야 한다. transfer 시간의 하한 = payload/effective end-to-end BW + protocol/queue overhead; physical bytes는 TP replication, block padding, cache hit에 따라 달라진다.

예: t=131072에서 main-only NVFP4 가정 0.802 GiB≈0.861 GB. 실제 25 GB/s의 end-to-end aggregate bandwidth를 가정하면 약34 ms, 10 GB/s이면 약86 ms. t=1,048,576이면 5.998 GiB≈6.44 GB, 25 GB/s에서 약258 ms, 10 GB/s에서 약644 ms. BF16 128Ki는 ~2.64 GiB→25 GB/s에서 약113 ms. 이는 RDMA 실측이 아니라 이상적 데이터 전송만의 계산; GDR, PCIe, NIC 공유, registration/metadata, queue 등이 추가된다. 압축 cache는 transfer를 줄이지만 long context의 index scan과 PLE offload는 남는다.

### 13.3 조건식과 fleet sizing

단일 요청에서 분리로 절약한 queue+interference latency가 transfer+extra scheduling latency보다 커야 유리하다는 간단한 조건이 있다. 단, SLO tail과 fleet cost는 전체 workload로 측정한다.

- arrival λ requests/s, 평균 uncached prompt P tokens, 평균 생성 O tokens.
- 독립 P replica가 S_P prompt tokens/s, D replica가 S_D output tokens/s라 가정하면 최소 n_P≥ceil(λ E[P]/S_P), n_D≥ceil(λ E[O]/S_D).
- GPU count g_P n_P+g_D n_D. headroom utilization target을 적용해 나눈다. 길이별 서비스 시간이 달라 실제는 λE[service time]으로 capacity를 모델링하는 편이 낫다.
- fabric load≈λ E[uncached transfer bytes] (cache reuse 방식 별도). tail burst도 고려.
- metric = SLO를 모두 만족한 성공 요청/초/GPU (goodput). 단순 aggregate tok/s가 아니다.

| 상황 | 우선 비교할 배치 |
|---|---|
| short prompt, 낮은 동시성, 낮은 arrival | TP1/작은 TP colocated, PDD 비용 불리할 수 있음 |
| long prompt + latency-sensitive decode 혼합 | chunked prefill baseline과 PDD 직접 비교 |
| 매우 긴 agentic prefix, 높은 APC hit | prefix affinity/colocated vs cache-aware PDD |
| 긴 prompt, 짧은 출력 | P capacity 중심, D가 idle해질 위험 |
| 짧은 prompt, 긴 reasoning | D capacity 중심, P 전용 replica 낭비 가능 |
| 큰 batch의 decode, MoE load skew | DP/EP/TP scaling, MTP acceptance 포함 |

결론: A3B만으로 판단 불가. Qwen4는 GDN 및 QSA+NVFP4로 handoff payload가 줄어 PDD에 유리한 요소가 있으나, 동시에 단일 engine의 long-prefill 비용도 줄인다. 짧은 workload에서는 고정 GDN state와 duplicate weights 및 네트워크가 부담이다. 장문/짧은 출력 혼합에서 decode ITL 격리 효과가 비용을 이기면 PDD를 선택한다. 반드시 동일 총 GPU와 동일 SLO로 비교.

### 13.4 vLLM + NIXL 호환성

[7]의 2026-12-05 compatibility matrix는 Hybrid SSM/GDN basic PD 지원, speculative decode는 미검증 표시, heterogeneous TP는 한쪽 TP가 다른 쪽의 정수배 및 DS conv layout 등 조건, hybrid HMA는 동일 block size 필요라고 설명한다. 그러나 이 generic matrix만으로 Qwen4의 QSA+indexer+PLE+NVFP4+MTP 조합 전체 지원을 증명하지 못한다. 실제 사용하는 vLLM commit, connector version, cache backend를 대상으로 tests가 필요하다. 양쪽 weights revision, model dtype, cache dtype, attention layout, MTP config, transfer mode를 맞춘다. compatibility hash를 끄는 것으로 해결하지 않는다.

첫 배포 실험은 동일 TP, 동일 cache dtype, MTP off, text only로 시작. 성공 후 FP4, MTP, heterogeneous TP 및 multimodal을 하나씩 추가. 긴 prefill에서 state 전송이 실패하면 WAITING_FOR_REMOTE_KVS, timeout, abort cleanup, block leak, retry behavior를 확인한다. 큐가 있는 replica로 무작위 분배하지 않도록 load-aware routing, prefix affinity, backpressure, admission control을 검토한다. network handoff 및 GPU 메모리 lifetime과 request cancel 처리가 핵심이다.

## 14. 멀티모달과 학습 설계의 연결

공식 vision_config: depth27, hidden1152, head16, FFN4304, patch16, spatial merge2, temporal patch2, output hidden2048. 이미지는 patch embedding 및 ViT를 거쳐 2×2 spatial merge 후 text hidden space로 투영된다. 영상은 temporal grouping과 M-RoPE로 위치 표현. vision encoder 비용은 image resolution/frame count에 좌우되고 텍스트 FLOPs와 별도 계산. vision tokens도 text decoder에서 context position을 차지한다. Prompt token 수는 processor/template을 적용한 실제 결과에서 얻는다. Qwen3.8-Next 논문 [3]에서 training stability, gated residual, N-gram embeddings, QSA continued pretraining, sparse expert 설계 및 MTP 원리를 학습한다. Qwen4 정확한 training dataset/optimizer hyperparameters는 공개 범위 이상으로 단정하지 않는다.

## 15. 실습 A: config-driven 계산기 (표 재현)

아래는 Python 표준 라이브러리만 쓰는 계산기. 실제 모델 config.json을 받아 수정할 수 있다. FLOPs는 위에서 계수한 항목만; 실행 시간이 GPU benchmark는 아니다.

```python
import json, math, sys
c = json.load(open(sys.argv[1]))["text_config"]
d, v = c["hidden_size"], c["vocab_size"]
L = c["num_hidden_layers"]
Ls = c["layer_types"].count("full_attention")
Lg = L - Ls
hq, hkv, dh = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
gk, gv = c["linear_num_key_heads"], c["linear_num_value_heads"]
dk, dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
E, K = c["num_experts"], c["num_experts_per_tok"]
ff, shared = c["moe_intermediate_size"], c["shared_expert_intermediate_size"]
ih, ik, idim = c["indexer_n_heads"], c["indexer_kv_heads"], c["indexer_head_dim"]
ratio, budget = c["indexer_compress_ratio"], c["indexer_budget"]
conv = c["linear_conv_kernel_dim"]
qkv = 2*gk*dk + gv*dv
gdn_proj = 2*Lg*d*(qkv + gv*dv + 2*gv + gv*dv)
moe = 2*L*3*d*(K*ff + shared)
router = 2*L*d*E
qsa_proj = 2*Ls*d*(2*hq*dh + 2*hkv*dh + hq*dh)
head = 2*v*d
gdn_rec = 7*Lg*gv*dk*dv
gdn_conv = 2*Lg*qkv*conv
hc, rank = c["hc_count"], c["hc_lowrank"]
wide = hc*d
ple_dim = c["ple_embed_dim"]
ple_layers = len(c["ple_layer_ids"])
gr = 2*(2*L*(2*wide*rank + wide*hc) + 2*wide*rank)
idx_proj = 2*Ls*d*(ih+ik)*idim
ple = ple_layers*(2*ple_dim*(wide+d) + 2*wide*c["ple_conv_kernel_size"])
shared_gate = 2*L*d
fixed = (moe + router + gdn_proj + qsa_proj + head + gdn_rec + gdn_conv
         + gr + idx_proj + ple + shared_gate)
state = Lg*gv*dk*dv*4
conv_state = Lg*qkv*(conv-1)*2
def cost(t):
    blocks, rem = divmod(t, ratio)
    selected = min(blocks, budget//ratio)*ratio + rem
    return 2*Ls*ih*idim*blocks, 4*Ls*hq*dh*selected
def cache(t, kv_bytes=2, idx_bytes=2):
    blocks = t//ratio
    return (Ls*2*hkv*dh*t*kv_bytes
            + Ls*blocks*ik*idim*idx_bytes + state + conv_state)
def prefill(t, hit=0, logits_positions=1):
    assert 0 <= hit <= t
    # reference sum; chunked GDN and omitted projections are not modeled
    return ((fixed-head)*(t-hit)+head*logits_positions
            +sum(sum(cost(i)) for i in range(hit+1,t+1)))
print("fixed subtotal GFLOPs:", fixed/1e9)
for t in (1024,8192,32768,131072,262144,1048576):
    idx, attn = cost(t)
    print(t, "idx GF", round(idx/1e9,4), "attn GF", round(attn/1e9,4),
          "total GF", round((fixed+idx+attn)/1e9,4),
          "BF16 GiB", round(cache(t)/2**30,4),
          "NVFP4+FP8 GiB", round(cache(t,0.5625,1)/2**30,4))
```

실행: python cost.py /path/to/Qwen4-35B-A3B/config.json. FP4 bytes는 illustrative scale-inclusive 가정. cache 계산에 실제 vLLM block spec 및 allocator overhead를 추가하라.

## 16. 실습 B: checkpoint를 읽어 정확한 행렬 inventory 만들기

모델 전체를 GPU에 load할 필요 없이 safetensors header만 읽는다. 파일 내용은 수정하지 않는다. index에 없는 별도 PLE/vision/MTP 파일도 탐지하기 위해 전체 safetensors를 열거한다. 어떤 tensor가 어떤 layer에 속하고 token당 몇 번 호출되는지는 소스와 대응해야 한다. 단순 전체 parameter 합은 FLOPs가 아니다. FP8 scale tensors는 parameter/weight count에서 별도 분류.

```python
import json, pathlib, struct, math, sys
root = pathlib.Path(sys.argv[1])
seen = set()
for p in sorted(root.rglob("*.safetensors")):
    with p.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if size > 100_000_000:
            raise ValueError(f"Unexpected header length: {p}")
        hdr = json.loads(f.read(size))
    for name, item in hdr.items():
        if name == "__metadata__":
            continue
        dims = item["shape"]
        start, end = item["data_offsets"]
        key = (str(p.relative_to(root)), name)
        if key in seen:
            raise ValueError(key)
        seen.add(key)
        print(p.name, name, item["dtype"], dims,
              math.prod(dims), end-start, sep="\t")
```

출력 TSV에서 layer별 matrix 분류: attention q/k/v/o 및 gate, GDN in_proj/out_proj, router, expert gate_up/down, shared expert, gated residual read/write lowrank, PLE projection/conv, indexer projection, head, vision, MTP. 2×prod(shape)는 dense matrix가 한 번 활성될 때만 적용; expert 3D tensor는 selected expert slice만, embedding은 lookup row만, packed quant tensor는 원래 logical shape 사용. head와 embedding 508,559,360 elements 각각을 찾아 tie 설정과 일치 확인. 전체 weight bytes와 GPU residency 구분. merge 전후 동일 key inventory 및 target tensor만 changed 검증.

## 17. 실습 C: 소스코드 추적 순서

| 소스 | 찾을 함수/의미 |
|---|---|
| HF config [1] | text_config, layer_types, vision_config |
| Transformers 모델 [4] | Qwen4MoeTextGatedDeltaNet, torch_recurrent_gated_delta_rule, torch_chunk_gated_delta_rule, Qwen4MoeTextExperts, Qwen4MoeTextTopKRouter, Qwen4MoeTextSparseMoeBlock |
| Transformers experimental 계열 [4b] | QSA indexer, GR, PLE 상속/생성 코드 및 cache |
| vLLM registry [8] | architecture registration, qwen4_moe mapping 확인 |
| vLLM model executor | qwen4 / flash-next 관련 model class, attention backend, fused MoE, PLE gather |
| vLLM v1 scheduler + worker | cache specs, block allocation, model runner, waiting state |
| vLLM NIXL [7][9] | connector handshake, transfer metadata, cache groups, cleanup |

```bash
# 설치한 vLLM/Transformers 소스를 정확히 pin한 clone에서 실행
git rev-parse HEAD
rg -n 'Qwen4MoeForConditionalGeneration|Qwen4MoeTextGatedDeltaNet|qwen4_moe' .
rg -n 'indexer_compress_ratio|indexer_budget|hc_lowrank|ple_layer_ids' .
rg -n 'MambaSpec|FullAttentionSpec|KVCacheSpec|WAITING_FOR_REMOTE_KVS' .
rg -n 'NixlConnector|VLLM_SSM_CONV_STATE_LAYOUT|index_share_for_mtp_iteration' .
```

공개 main 소스가 운영 wheel과 일치한다는 가정 금지. 실제 wheel의 버전/commit, config revision, adapter revision, CUDA 및 kernel dependency를 기록한다.

## 18. 실습 D: PDD A/B 벤치마크 설계

고정: 같은 model weight revision 및 cache dtype, same GPU SKU와 총 GPU 수, 동일 output distribution 및 input dataset, 동일 sampling/reasoning/MTP 설정. prefix cache cold/warm 분리. 모든 input length는 tokenized 값. 실험 matrix:

| 변수 | 값 예시 |
|---|---|
| prompt | 1K, 8K, 32K, 128K, 256K, 1M (설정 허용 시) |
| output | 128, 512, 2K, 8K |
| concurrent/arrival | 1, 8, 32, 64 및 open-loop rate sweep |
| architecture | colocated chunked, colocated non-chunked (지원시), PDD |
| parallelism | TP1/2/4, DP, EP 가능 조합 |
| cache | BF16, NVFP4+FP8 index (지원 조건에 따라) |
| MTP | off, depth1, depth3 |
| prefix | cold, 50%, 90% hit + 실제 trace |
| failure | abort mid-prefill, abort mid-transfer, D restart, saturation |

vLLM 공식 공개 command의 NVFP4 및 indexer/MTP 옵션은 [2]에서 가져와 설치 버전의 --help와 대조한다. 벤치마크 명령 예:

```bash
vllm bench serve --help
# 아래는 일반적 형태; 설치 버전에 따라 option 확인
vllm bench serve --backend openai --base-url http://HOST:PORT \
  --endpoint /v1/completions --model Qwen/Qwen4-35B-A3B \
  --dataset-name random --random-input-len 8192 \
  --random-output-len 512 --num-prompts 200 --request-rate 4
```

기록: TTFT p50/p95/p99, ITL/TPOT p50/p95/p99, E2E latency, successful goodput/GPU, input/output token throughput, queue time, prefill time, transfer wait, bytes/transfer, IB effective bandwidth, cache usage/group occupancy, APC hit, GPU SM/HBM utilization, PCIe and CPU NUMA traffic, MoE expert histogram, MTP acceptance, aborted/failed requests, state leak. TTFT 첫 토큰 정의와 ITL 측정 방법을 통일한다. open-loop traffic에서 overload에 의한 queue growth 확인. Nsight Systems로 kernel sequence 및 통신 overlap, Nsight Compute로 GEMM utilization, HBM traffic, achieved FLOP/s를 확인. CUDA event는 동기화 범위를 정확히 잡아 측정한다. GPU busy time과 wall time을 혼동하지 않는다.

PDD correctness: deterministic greedy에서 동일 prompt와 seed로 colocated vs PDD 비교, split 위치를 micro-block 경계 전후 및 conv history 경계로 변경, prefix hit+abort+retry, 긴 context needle retrieval, MTP on/off 및 rollback 테스트. quantized backend의 부동소수점 차이로 완전 token 동일성이 깨질 수 있으므로 logits tolerance 및 품질 지표도 확인한다.

## 19. 자가 평가 및 풀이

1. 왜 35B model에 110GB 이상의 BF16 checkpoint가 가능한가? → 35B 외 PLE 20B 및 MTP 등을 더한 전체 checkpoint이기 때문. 저장량과 active GEMM 분리.
2. KV heads 2에서 TP4가 KV를 1/4로 나누는가? → 최소 head replication 및 layout 제약으로 무조건 성립하지 않는다.
3. QSA top2048인데 1M KV가 필요한가? → 다음 query의 선택 대상이 바뀌므로 과거 전체를 유지한다.
4. GDN의 60MiB는 token당인가? → sequence당 FP32 recurrent state main 30층의 합. conv 및 rollback 별도.
5. Qwen4에서 128Ki context BF16 cache는? → main KV 2.5 GiB + index 0.078125 GiB + state/conv ~0.05997 GiB = 약2.638 GiB.
6. LM head merge는 W'=BA인가? → W'=W+(alpha/r)BA. BF16 rounding 및 quantization 차이 확인.
7. 2×A3B가 FLOPs 확정값인가? → 아니다. attention, gate, state, head 위치 수, indexer, embedding lookup, MTP, vision 등의 비용이 다르다.
8. 왜 QSA index 비용이 1M에서 커지는가? → 압축했지만 전체 block score scan을 수행하는 모델에서는 query당 block count가 길이에 비례.
9. PDD를 언제 선택? → 동일 GPU 비용과 SLO에서 colocated/chunked baseline을 이기는 goodput 및 tail 개선이 transfer/duplicate model 비용보다 클 때.
10. MTP draft 3개면 3배 빨라지는가? → acceptance, verify cost, rollback, draft overhead로 결정된다.

## 20. 원천 논문 및 자료 읽기 순서

- Transformer [10] → FlashAttention [11] → GQA [12] → RoPE [13]: 기본 attention·메모리·position.
- Linear attention [14] → DeltaNet 및 Gated DeltaNet [5] → Qwen3.8-Next 설계 [3]: 압축 상태 및 chunkwise.
- Switch Transformer [15] → Qwen 설계 [3]: sparse expert routing 및 balance.
- LoRA [16] 및 adapter [6]: rank decomposition, ridge 기반 logit correction.
- PagedAttention [17] → DistServe [18] → vLLM docs [7][9]: memory paging 및 P/D disaggregation.
- Speculative decoding [19] → MTP [20]: draft/verify 원리.
- Qwen4 config [1] + 공식 vLLM [2] + HF blog [21]: 위 기술이 실제로 어떻게 조합되는지 검증.

### 참고 문헌 및 원본 링크

[1] Qwen4 official config: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json (조회 당시 a356675), model card https://huggingface.co/Qwen/Qwen4-35B-A3B  
[2] vLLM Day-0 support, 2026-12-04: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b  
[3] Qwen3.8-Next technical report, architecture lineage: https://arxiv.org/abs/2608.30320 ; https://www.alibabacloud.com/blog/qwen3-8-flash-next-a-new-architecture-towardsultimate-cost-efficiency_603501  
[4] Transformers generated Qwen4 code: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py  
[4b] Architecture predecessor modular source: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modular_qwen4_exp.py  
[5] Gated Delta Networks: https://arxiv.org/abs/2412.06464  
[6] LPFchan multilingual LoRA: https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA ; https://lost.plus/qwen4-lora?lang=en  
[7] NIXL compatibility: https://docs.vllm.ai/en/latest/features/nixl_connector_compatibility/  
[8] vLLM supported models: https://github.com/vllm-project/vllm/blob/main/docs/models/supported_models.md  
[9] vLLM disaggregated prefill: https://docs.vllm.ai/en/stable/features/disagg_prefill/  
[10] Attention Is All You Need: https://arxiv.org/abs/1706.03762  
[11] FlashAttention: https://arxiv.org/abs/2205.14135  
[12] GQA: https://arxiv.org/abs/2305.13245  
[13] RoFormer: https://arxiv.org/abs/2104.09864  
[14] Transformers are RNNs / linear attention: https://arxiv.org/abs/2006.16236  
[15] Switch Transformers: https://arxiv.org/abs/2101.03961  
[16] LoRA: https://arxiv.org/abs/2106.09685  
[17] PagedAttention: https://arxiv.org/abs/2309.06180  
[18] DistServe: https://arxiv.org/abs/2401.09670  
[19] Fast Inference from Transformers via Speculative Decoding: https://arxiv.org/abs/2211.17192  
[20] Better & Faster Large Language Models via Multi-token Prediction: https://arxiv.org/abs/2404.19737  
[21] HF Qwen4 launch: https://huggingface.co/blog/qwen4  

## 21. 검증 상태와 남은 불확실성

공식 config, release 자료, GDN/MLP reference implementation, NIXL generic compatibility 및 LoRA 설명에 근거하여 작성했다. 실제 checkpoint 전체 tensor header를 읽지 않았다. gated residual, index projections, PLE projections는 공개 architecture lineage reference의 shape를 반영했지만 실제 checkpoint inventory 일치 및 vLLM QSA cache packing은 미검증이다. 운영 GPU에 접근하지 않았으므로 throughput/latency 및 Qwen4-specific PDD 지원 여부는 실험이 필요하다. 계산기는 교육용 논리 모델로 제공하며, 실측값을 대신하지 않는다. 실제 adapter revision 및 merge 스크립트는 확인되지 않았으므로 merge가 성공했다고 단정하지 않는다. 문서에서 명시적으로 선택한 기본 비교 기준은 text-only, MTP off, main cache, BF16 state 및 illustrative NVFP4 scale이다.
