# 1부. 신경망에서 Transformer까지

> 학습 목표: 토큰 하나가 벡터가 되어 GPU에서 계산되고 확률 분포로 바뀌는 과정을 수식으로 재현한다. 이후의 GDN, QSA, MoE, GR를 이해하기 위한 공통 언어다.

## 1. 표기와 선형대수

배치 B, 시퀀스 길이 T, hidden dimension d, vocabulary V, head 수 H를 사용한다. 벡터는 열벡터로 표기하되 PyTorch 배치 텐서는 마지막 축을 feature로 둔다. Qwen4에서는 d=2048, V=248320이다. 수치 계산에서 MAC 하나(곱과 합)를 2 FLOPs로 센다.

- 내적 $a^\top b=\sum_i a_i b_i$: 방향과 크기의 유사성. 정규화된 벡터라면 cosine similarity.
- 외적 $ab^\top$: rank 1 행렬. 뒤에서 key-value 결합을 저장하는 핵심 연산.
- 행렬곱 $Y=XW^\top$: X=[B,T,d_in], W=[d_out,d_in], Y=[B,T,d_out]. 연산량 $2BTd_{in}d_{out}$.
- rank: 선형변환의 독립적인 방향 수. rank-r 분해 $W\approx AB$는 $r(d_{in}+d_{out})$개 파라미터를 사용한다.
- L2 norm $\|x\|_2=\sqrt{\sum x_i^2}$, cosine은 내적을 두 norm으로 나눈 것.
- broadcasting은 실제 복제와 다르다. reshape/transpose는 stride를 변경할 수 있고 contiguous 변환은 복사 비용을 유발한다.

예: k=(1,0), v=(3,4)라면 kv^T=[[3,4],[0,0]]. 이 행렬에 q=(1,0)를 왼쪽에서 곱하면 v를 읽어낸다. q=(0,1)이면 0이다. 이 작은 예제가 associative memory의 출발점이다.

## 2. 학습하는 선형변환

선형층만 여러 개 쌓으면 하나의 선형층으로 합칠 수 있다. 비선형 활성화가 복합 함수를 구성하게 한다.

- sigmoid $\sigma(x)=1/(1+e^{-x})$: 0~1의 gate.
- SiLU $x\sigma(x)$: 입력에 따라 부드럽게 활성화되는 비선형.
- GELU: $x\Phi(x)$, 비전 encoder에서 자주 사용.
- softplus $\log(1+e^x)$: 양수인 시간상수 등에 활용.
- SwiGLU: $W_d[\operatorname{SiLU}(W_gx)\odot W_ux]$. 세 가중치 행렬이 필요하다.

d=2048, intermediate m=512인 SwiGLU 하나는 bias 제외 3dm=3,145,728개 파라미터, 토큰당 6,291,456 FLOPs를 쓴다. 비선형 및 원소곱 비용은 별도다.

### 정규화와 residual

LayerNorm은 평균과 분산을 사용한다. RMSNorm은 평균을 빼지 않고 RMS로 나눈다.

$$\mathrm{RMSNorm}(x)=\gamma\odot x/\sqrt{\frac1d\sum_i x_i^2+\epsilon}.$$

zero-centered gain 구현에서는 실제 곱이 (1+weight)일 수 있다. 저장된 weight를 그대로 gamma로 해석하지 말고 구현을 확인한다. L2Norm과 RMSNorm은 스케일이 다르다.

Residual $x'=x+F(\operatorname{Norm}(x))$는 identity gradient 경로를 준다. Jacobian은 $I+J_FJ_N$이므로 깊은 층에서도 항등 경로가 남는다. 그러나 residual 크기가 지속적으로 증가하거나 일부 층의 출력이 과대해지면 안정성 문제가 생길 수 있다. 이것이 4개 branch를 쓰는 GR의 동기 중 하나다.

## 3. 토크나이저와 언어 모델의 목적함수

문장을 BPE 등으로 정수 ID의 시퀀스로 변환한다. BPE는 빈도가 높은 이웃 단위 병합을 학습한다. 토큰은 단어, 문자, 바이트 조각 등일 수 있다. embedding E=[V,d]에서 해당 행을 조회한다. one-hot 벡터를 실제로 구성할 필요 없다.

언어 모델은 다음 조건부 확률을 학습한다.

$$p(x_{1:T})=\prod_{t=1}^T p(x_t|x_{<t}),\quad \mathcal L=-\sum_t\log p(x_t|x_{<t}).$$

hidden h로부터 logits $z=W_{lm}h$, $W_{lm}\in\mathbb R^{V\times d}$를 계산한다. softmax는 $p_i=e^{z_i-\max z}/\sum_j e^{z_j-\max z}$이다. cross entropy의 logit gradient는 p-y(one-hot)로 단순해진다. perplexity는 평균 cross entropy의 exp이며, 서로 다른 tokenizer 간 PPL은 직접 비교하기 어렵다.

teacher forcing은 학습 시 정답 prefix를 넣어 여러 위치의 loss를 병렬로 계산한다. autoregressive inference는 생성한 토큰을 다음 입력으로 사용한다. temperature는 logit을 나누는 값, top-k는 후보 수 제한, top-p는 누적확률에 따른 후보 제한. 같은 seed라도 병렬 커널의 부동소수점 reduction 차이로 결과가 다를 수 있다.

Qwen4는 input/output embedding을 묶지 않는다(tie_word_embeddings=false). 각각 508,559,360개 파라미터다. 모든 vocab logit을 계산하는 출력층은 한 위치에서 약 1.017 GFLOPs이다. 입력 embedding lookup과 동일한 계산이 아님에 주의.

## 4. Self-attention을 처음부터

입력 X=[T,d]. Q=XW_Q^T, K=XW_K^T, V=XW_V^T를 각각 head로 나눈다. 단일 head:

$$A=\operatorname{softmax}(QK^\top/\sqrt{d_k}+M),\quad Y=AV.$$

M은 미래 위치에 -inf를 넣는 causal mask. QK 내적이 유사성, softmax가 검색 가중치, V가 실제 읽어오는 정보다. 차원 d_k가 커지면 독립인 단위분산 원소 내적의 분산은 d_k이므로 sqrt(d_k)로 나눠 안정화한다.

MHA는 Q/K/V head가 1:1. MQA는 K/V head 하나를 전체 Q가 공유. GQA는 그 중간이다. Qwen4 QSA는 Q=16, KV=2, head dim=256이므로 KV 하나를 Q 8개가 공유한다. K/V projection 및 저장량은 줄지만 Q별 score와 value aggregation은 여전히 수행한다.

예시 shape:
- W_Q=[4096,2048], W_K=W_V=[512,2048], W_O=[2048,4096] (추가 gate 제외).
- Q=[T,16,256], K,V=[T,2,256]. Q head 축 합은 hidden size와 같을 필요가 없다.
- 각 Q head의 K,V는 해당 그룹으로 매핑한다. 실제 엔진은 repeat로 KV 메모리를 늘리지 않는 것이 좋다.

QK 및 AV의 dense attention은 비인과 기준 약 $4H_qT^2d_h$ FLOPs, causal 삼각만 계산하면 약 $2H_qT(T+1)d_h$. Q/K/V/O projection은 별도다. Decode 위치 하나가 N개 history를 읽을 때 약 $4H_qNd_h$ FLOPs.

### 위치 인코딩

Attention의 기본 형태는 순서 정보가 없다. RoPE는 2차원 좌표쌍에 위치 p와 주파수 theta_i에 해당하는 회전을 적용한다.

$$R(p\theta)\begin{bmatrix}a\\b\end{bmatrix}=\begin{bmatrix}a\cos(p\theta)-b\sin(p\theta)\\a\sin(p\theta)+b\cos(p\theta)\end{bmatrix}.$$

회전행렬은 $R_p^\top R_q=R_{q-p}$이므로 내적에 상대 위치가 반영된다. Qwen4 core head의 256차원 중 64차원만 회전한다. rope_theta=10000000, partial_rotary_factor=0.25. 긴 context 지원은 theta 하나로 결정되지 않고 훈련 길이, 검색 정확도, 모델 구조와도 관련된다. multimodal RoPE는 공간 및 시간 위치의 회전 성분을 분배한다.

## 5. Cache와 GPU 연산의 관계

Prefill에서는 입력 T개를 한꺼번에 계산해 KV를 적재하고 첫 응답 토큰을 얻는다. Decode에서는 새 토큰의 Q/K/V를 만들고 과거 K/V를 재사용한다. KV cache가 없다면 일반적인 autoregressive 구현에서는 prefix의 각 층을 반복 계산해야 한다.

일반 GQA의 KV payload bytes/token = 2 × L_attn × H_kv × d_h × bytes_per_element. allocator block padding, quant scale, metadata, prefix-sharing, TP 복제는 별도. Qwen4에는 GDN 상태와 QSA indexer cache도 추가된다.

GPU 성능은 peak FLOPs만으로 정해지지 않는다.

$$t\ge \max(F/P,\ M/BW),\quad AI=F/M.$$

F는 FLOPs, M은 해당 메모리 계층에서 이동한 byte, P는 실제 가능한 compute rate, BW는 bandwidth. AI가 P/BW보다 작으면 bandwidth-bound 가능성이 높다. 큰 prefill GEMM은 weight 재사용이 좋아지고 작은 decode GEMV는 weight loading 비중이 커진다. 작은 모델에서는 kernel launch, synchronization, CPU scheduling도 중요하다.

FlashAttention은 softmax attention 자체를 바꾸지 않고 tiled online softmax로 HBM의 T×T 중간행렬 materialization을 줄인다. running max m, denominator l, numerator acc를 block마다 업데이트하며 이전 결과를 exp(old_m-new_m)으로 보정한다. PagedAttention은 KV의 논리 block과 물리 block을 분리하여 할당/공유 효율을 높인다. 둘 다 attention sparsity와는 별개의 축이다.

## 6. 역전파와 최적화 기초

SGD는 $\theta\leftarrow\theta-\eta\nabla L$; momentum은 과거 gradient를 누적하고 AdamW는 1차/2차 모멘트로 gradient를 정규화한 뒤 decoupled weight decay를 적용한다. backprop은 연쇄법칙으로 Jacobian-vector product를 계산한다. Activation checkpointing은 중간값 대신 재계산을 선택한다.

Muon은 2D weight의 momentum update를 근사 직교화하여 singular value의 과도한 편차를 줄이는 접근이다. SVD $G=U\Sigma V^\top$에서 이상화된 방향은 $UV^\top$, 실제 구현은 Newton–Schulz 류의 반복을 사용한다. 모든 parameter에 같은 optimizer를 사용한다는 뜻은 아니다. embedding/norm과 fused matrix split 여부를 구분해야 한다. Qwen3.8-Next 기술 보고서의 optimizer 분석은 Qwen4의 전체 학습 recipe 공개와 동일하지 않다.

## 7. 확인 문제 (답은 접어서 생각하지 말고 직접 유도)

1. [T,2048]에 [4096,2048] weight를 곱하면? T=128일 때 FLOPs? 답: [128,4096], 2×128×2048×4096=2,147,483,648.
2. 40-layer dense GQA에서 BF16 KV는 토큰당? 답: 40×2×2×256×2=81,920 bytes. 10층이면 20,480 bytes.
3. 왜 vocab embedding lookup은 508M parameter가 있어도 508M MAC이 아닌가? 답: 행 주소로 2048개 원소만 가져온다.
4. 왜 FlashAttention으로 dense attention이 선형 복잡도가 되지 않는가? 답: IO 및 중간 메모리를 줄이지만 QK/AV 쌍의 수는 변하지 않는다.
5. 왜 d=2048과 Q projection output 4096이 모순이 아닌가? 답: 독립적인 projection output dimension과 residual dimension이다.

## 원전 및 읽기 순서

- Transformer: https://arxiv.org/abs/1706.03762
- Residual networks: https://arxiv.org/abs/1512.03385
- RMSNorm: https://arxiv.org/abs/1910.07467
- GLU variants: https://arxiv.org/abs/2002.05202
- GQA: https://arxiv.org/abs/2305.13245
- RoFormer: https://arxiv.org/abs/2104.09864
- FlashAttention: https://arxiv.org/abs/2205.14135
- PagedAttention: https://arxiv.org/abs/2309.06180
- Muon: https://kellerjordan.github.io/posts/muon/
- Qwen4 config: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json

다음: [2부. GDN 및 QSA](02-token-mixing.md).
