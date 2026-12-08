# 2부. Token mixing의 원천 기술: Linear Attention, Delta Rule, GDN, QSA

이 단원은 Qwen4의 40개 layer 중 30개 recurrent layer와 10개 sparse attention layer가 어떤 수학적 근거로 동작하는지 설명한다. Qwen3.8-Next 논문 §2.1의 원리와 Qwen4 config의 실제 dimension을 구분한다.

## 1. RNN, SSM, Attention의 기억 방식

RNN의 상태 h_t=f(h_{t-1},x_t)는 입력 길이에 무관한 state를 가진다. Vanilla RNN에서 gradient가 여러 Jacobian을 거치면 vanish/explode할 수 있다. LSTM/GRU는 gate로 정보의 생존을 제어한다.

선형 state-space model의 이산 형태:
$$h_t=A_t h_{t-1}+B_t x_t,\quad y_t=C_t h_t+D x_t.$$
연속 시스템 dh/dt=Ah+Bx를 간격 Δ에서 zero-order hold로 이산화하면 $\bar A=e^{\Delta A},\bar B=\int_0^\Delta e^{sA} B ds$다. Mamba는 입력 의존 selective parameter로 상태를 제어하며 Mamba-2는 structured state-space duality로 matrix multiplication 기반의 계산을 발전시켰다. GDN은 SSM 계보와 fast-weight/linear attention 계보가 만나는 지점이지 Mamba-2와 동일한 update는 아니다.

Transformer softmax attention은 모든 history의 key/value를 개별 저장하여 직접 접근한다. recurrent mixing은 history를 고정 크기 state로 압축한다. 같은 state로 서로 다른 history가 매핑될 수 있으므로 장문 exact retrieval이 어려울 수 있다. 이 상호보완성이 hybrid 설계의 핵심이다.

## 2. Softmax Attention에서 Linear Attention으로

유사도 kernel을 $\phi(q)^\top\phi(k)$로 분리할 수 있다면 분배법칙을 이용할 수 있다.

$$y_t=\frac{\phi(q_t)^\top\sum_{j\le t}\phi(k_j)v_j^\top}{\phi(q_t)^\top\sum_{j\le t}\phi(k_j)}.$$

$S_t=S_{t-1}+\phi(k_t)v_t^\top$, $z_t=z_{t-1}+\phi(k_t)$로 누적하면 T개 KV를 보관할 필요 없이 S,z를 읽는다. 이는 softmax attention의 정확한 동등 변환이 일반적으로 아니다. feature map 및 정규화에 따라 근사 또는 다른 모델이 된다.

가장 단순한 unnormalized fast-weight memory:
$$S_t=S_{t-1}+k_tv_t^\top,\quad y_t=S_t^\top q_t.$$
S는 [d_k,d_v], q,k=[d_k], v,y=[d_v]. additive update는 유사 key에 대한 쓰기를 반복할 때 이전 값을 제거하지 못한다.

예: k=(1,0), v1=(2,0), v2=(3,0)이라면 additive read=(5,0)으로 합산된다. 우리가 원하는 최신 값은 (3,0)일 수 있다.

## 3. Delta Rule: 오차를 쓰는 메모리

S를 작은 선형 연상 메모리의 weight로 해석한다. 현재 key에 대한 예측 $\hat v=S^\top k$. 손실 $L(S)=\frac12\|S^\top k-v\|^2$의 gradient는 $k(\hat v-v)^\top$. SGD step에서:

$$S_t=S_{t-1}+\beta_t k_t(v_t-S_{t-1}^\top k_t)^\top.$$

즉 현재 값과 목표 값의 차이만 적는다. $\|k\|=1,\beta=1$이면 그 key에 대한 read가 정확히 v가 된다. 직교 key에 대한 read는 그대로 유지된다. 비직교 key는 서로 간섭한다. 이것은 외부 optimizer로 모델 전체를 훈련하는 과정과 다르다. 추론 중에도 activation state가 이 규칙으로 업데이트되며 학습된 projection weight는 그대로다.

## 4. Gated DeltaNet

전역 decay와 delta write를 결합한다. S는 head 하나 기준 [128,128].

$$\tilde S=\alpha_t S_{t-1},\quad e_t=v_t-\tilde S^\top k_t,$$
$$S_t=\tilde S+\beta_t k_t e_t^\top,\quad y_t=S_t^\top q_t.$$

전개하면
$$S_t=\alpha_t(I-\beta_t k_t k_t^\top)S_{t-1}+\beta_t k_t v_t^\top.$$

alpha는 기존 memory 전체의 decay, beta는 현재 key 방향의 correction 강도. 단위 k에서 transition의 고유값은 key 방향 alpha(1-beta), 직교 방향 alpha다. 따라서 alpha,beta가 0~1이면 해당 transition은 spectral norm 기준 비팽창이다. 전체 신경망이 무조건 안정적이라는 증명은 아니다.

### 실제 입력 및 출력 (Qwen 계열 설계 논문)

- normalized input x=[2048] → Q,K projection 각각 [16,128], V=[32,128]. Q/K를 V head 그룹에 맞춰 공유한다.
- Q,K,V에 짧은 depthwise causal convolution과 SiLU. Q/K는 L2 normalization. kernel size 4는 현재와 과거 3 position을 쓰는 로컬 feature.
- $\beta_t=\sigma(W_\beta x_t)$, $\alpha_t=\exp[-\exp(A)\operatorname{softplus}(W_\alpha x_t+b_\alpha)]$. A, b 등은 learned parameter이며 head별 gate 형태를 실제 코드에서 확인한다.
- 32개 V head에 대한 state read 결과 [32,128] → gated RMSNorm 및 projection으로 [2048]. 논문은 sigmoid output gate를 사용하며 config도 output_gate_type=sigmoid이다.

중요: 고정 state는 과거 모든 token KV가 아니다. state payload는 32×128×128=524,288 elements/layer. config의 mamba_ssm_dtype=float32를 그대로 적용하면 2 MiB/layer, 30층 합계 60 MiB/sequence. TP 및 실제 engine dtype에 따라 rank별 배치는 다르다. convolution history도 별도 보관한다.

### 병렬 prefill의 원리

recurrence가 있으니 GPU에서 토큰마다 하나씩 실행해야 할까? transition $(A_t,B_t)$를 $S_t=A_tS_{t-1}+B_t$라 두면 composition은 $(A_2 A_1,A_2 B_1+B_2)$이다. 결합법칙이 성립하므로 prefix scan이 가능하다. 다만 A 전체를 dense matrix로 만드는 단순 scan은 비싸다. DeltaNet의 rank-one 구조 및 WY 표현/triangular solve를 활용하는 chunkwise 알고리즘은 chunk 내부를 GEMM 중심으로 병렬화하고 chunk 간 state를 이어준다.

chunk length C에서 일반적인 연산 구조는 O(T d_k d_v + T C d_k 등), C 고정이면 T에 선형이며 실제 kernel별 정확한 연산량은 다르다. recurrent decode는 C=1 경로. GDN prefill과 반복 decode가 같은 최종 state 및 output을 만들어야 한다(수치 허용오차). FLA, FlashQLA 등 구현을 확인한다.

## 5. 왜 QSA가 필요한가

고정 크기 GDN state는 압축이 강력하지만 수십만 token 중 정확한 원문을 재검색하는 데 한계가 있다. QSA는 원본 KV를 유지한 채 query별로 관련 있는 부분만 읽도록 한다. Sliding window는 위치 기준 고정 범위를 선택하지만 QSA는 내용 의존 선택을 한다. MLA는 KV representation을 압축하는 방법이며 QSA와 같은 개념이 아니다.

### 5.1 indexer

Qwen4 수치: indexer H=4 query heads, 1 key head, dim=128, micro-block r=4, budget K=2048 tokens(512 complete blocks). QSA 본체는 16 Q, 2 KV heads, dim=256.

Qwen3.8-Next 논문에 따른 설계:
1. query별 4개 indexer q를 선형 projection 후 RMSNorm.
2. indexer key를 projection한 뒤 4개 연속 token별 mean pooling, RMSNorm.
3. partial RoPE를 query position과 block 시작 position에 적용한다. 압축한 뒤 rotation을 하는 이유는 서로 다른 회전 위상을 평균내지 않기 위해서다.
4. query i가 끝까지 관측한 block b에 대해 점수를 구한다.

$$I_{ib}=\sum_{h=1}^{4}\max(0,\langle q_i^h,\bar k_b\rangle).$$

block 끝이 미래이면 제외한다. 완성된 block 중 top512를 선택하고 원래 token index로 펼친다. 현재 미완성 block의 causal token도 포함하므로 최대 2048+3개(경계 및 엔진 구현 확인). 이 mask로 core attention을 수행한다. indexer value는 필요하지 않다.

예: r=4, query i=10(0-based)이면 완성 block [0..3],[4..7]만 score 대상, [8..10]은 무조건 tail로 포함, [11]은 미래라 제외. top1이 [0..3]이면 core는 0,1,2,3,8,9,10을 읽는다.

### 5.2 core sparse attention

$$y_i^h=\sum_{j\in \mathcal S_i}\operatorname{softmax}_{j\in\mathcal S_i}(q_i^{h\top}k_j^{g(h)}/\sqrt{256})v_j^{g(h)}.$$

g(h)는 Q head→KV head group mapping. full-attention mask와 동일하지 않지만 선택된 token에 대해서는 정확한 softmax를 계산한다. 선택 budget 밖의 token은 score를 계산하지 않는다. indexer의 compressed key는 core K/V의 대체물이 아니다. 향후 query가 어떤 block을 선택할지 모르므로 일반적으로 모든 history의 core KV는 보존한다.

### 5.3 복잡도와 숫자

길이 N에서 한 decode query 기준:
- dense core: $4H_qd_hN$.
- QSA core: $4H_qd_h\min(N,K+3)$.
- indexer: 약 $2H_Id_I\lfloor N/r\rfloor$ FLOPs + ReLU/reduction/top-k/메모리 접근.
- N=1,048,576이면 dense core 17.18 GFLOPs/layer, sparse core 약 33.55 MFLOPs/layer(2048만), indexer score 약 268.44 MFLOPs/layer. 이 값들은 projection 제외.
- 전체 prefill에서 모든 query가 이전 block을 scan하는 naive indexer의 누적 비용은 여전히 O(T²/r). core는 T×K 수준으로 제한된다. 따라서 QSA 전체를 O(T)라고 부르는 것은 부정확하다.

Sparse attention의 latency는 indexer scan, top-k selection, gather, uncoalesced memory, core compute를 합쳐 평가해야 한다. 작은 T에서는 dense fused attention이 더 빠를 수 있다. QSA가 KV를 budget까지만 저장한다고 가정하면 capacity 계산이 심각하게 틀린다.

### 5.4 학습 원리

Qwen3.8-Next에서 먼저 dense teacher attention probability를 head별 합산 및 normalize하고 block별 max pooling을 수행한다. indexer softmax와 teacher 분포 사이 KL divergence를 낮추는 warmup을 한다. 이후 backbone과 indexer가 sparse attention에 적응하도록 함께 학습한다. KL $D_{KL}(p\|q)=\sum p_i\log(p_i/q_i)$는 teacher가 높은 중요도를 준 block을 놓치는 데 페널티를 준다. 이는 Qwen4의 정확한 학습 데이터/step 공개를 의미하지 않는다.

## 6. 3:1 Hybrid 구조 해석

GDN 3층과 QSA 1층을 한 group으로 하여 10번 반복한다. 각 layer의 token mixing 뒤에는 MoE가 별도로 있다. GR가 각각의 sublayer 주변에서 residual stream을 읽고 쓴다.

GDN은 대다수 층의 길이 의존 KV storage를 제거하고 sequence state를 압축한다. QSA는 선택적 history access를 제공한다. MoE는 feature/channel mixing이고 attention은 token mixing이다. 40개 layer가 서로 다른 방식의 메모리를 유지한다는 사실이 prefix reuse, P/D 분리, abort cleanup에 직접 영향을 준다.

## 7. 확인 문제와 답

1. beta=0이면? 답: state는 alpha만큼 감소, 새로운 v를 기록하지 않는다.
2. alpha=beta=1, k=(1,0), v=(3,4), 기존 첫 행=(2,8)이라면? 답: 첫 행은 (3,4), 다른 행 그대로.
3. QSA에서 1M history를 2048 token만 읽으면 KV cache도 2048개? 답: 아니다. 향후 retrieval 후보인 history 전체를 유지한다.
4. QSA core에서 Q head 수는 왜 16을 써야 하는가? 답: KV를 두 head가 공유해도 16개의 query가 각각 score/aggregation을 수행한다.
5. 1M indexer scan을 더 최적화하려면? 답: 계층형 retrieval, 후보 탐색, 압축 강화 등을 연구할 수 있지만 현재 모델의 exact indexer semantics가 변할 수 있으므로 품질/동등성 검증이 필요하다.

## 원전 (개념 계보)

- Linear Transformers: https://arxiv.org/abs/2006.16236
- Fast Weight Programmers: https://arxiv.org/abs/2102.11174
- Parallelizing DeltaNet: https://arxiv.org/abs/2406.06484
- Mamba: https://arxiv.org/abs/2312.00752
- Mamba-2: https://arxiv.org/abs/2405.21060
- Gated Delta Networks: https://arxiv.org/abs/2412.06464
- GDN 구현: https://github.com/NVlabs/GatedDeltaNet
- Qwen3.8-Next 기술 보고서 §2.1: https://arxiv.org/html/2608.30320v1
- FlashQLA: https://github.com/QwenLM/FlashQLA
- Qwen4 공식 config: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json
- vLLM Qwen4 기술 설명: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b

다음: [3부. MoE, Gated Residual, N-gram, MTP](03-model-components.md).
