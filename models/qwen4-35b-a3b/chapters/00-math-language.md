# 00 · 수식 읽는 법 — 이 교재의 공통 언어

> **Qwen4 Inference Engineering · 제3판**  
> [학습 지도](../README.md) · 다음: [01. 수학과 Transformer](01-foundations.md)

이 장은 수학 전공자를 위한 요약이 아니다. 모델 소스에서 만나는 수식을 읽고, 숫자로 계산하며, GPU가 실제로 수행할 연산으로 바꾸는 데 필요한 최소한의 개념을 처음부터 연결한다. 이미 알고 있는 내용은 건너뛰어도 되지만, 각 절의 작은 문제를 풀 수 있는지 확인하자.

## 0.1 수식에는 세 가지 정보가 있다

$$y=Wx$$

이 한 줄을 보면 항상 다음을 질문한다.

| 질문 | 답 |
|---|---|
| 무엇이 입력인가? | 벡터 $x$ |
| 어떤 연산인가? | 행렬과 벡터의 곱 |
| 결과의 형태는? | $W$의 행 개수만큼 원소를 가진 벡터 |

이 교재의 원칙은 **연산의 목적과 shape부터 이해한 뒤 계산량을 세는 것**이다.

### 공통 기호표

| 기호 | 의미 | Qwen4에서의 대표 값 |
|---|---|---:|
| $d$ | hidden size (한 위치의 기본 표현 차원) | 2048 |
| $T$ | 입력 전체 길이 | 변수 |
| $t$ | 현재 위치에서 볼 수 있는 context 길이(현재 토큰 포함) | 변수 |
| $B$ | batch의 token 또는 sequence 수 (문맥에 명시) | 변수 |
| $V$ | vocabulary size | 248320 |
| $H_q,H_{kv}$ | Q 및 KV head 수 | 16, 2 (QSA) |
| $D$ | QSA head dimension | 256 |
| $L_g,L_s$ | GDN 및 QSA layer 수 | 30, 10 |
| $S$ | GDN의 기억 상태 행렬 | head당 [128,128] |
| $\alpha,\beta$ | GDN의 감쇠 및 쓰기 강도 | token마다 변화 |
| $r$ | LoRA 또는 low-rank projection의 내부 차원 (문맥에 명시) | adapter 예: 37 |
| $P$ | GPU compute rate 또는 prefill 관련 변수 (문맥에 명시) | FLOP/s 또는 시간 |
| $BW$ | 실효 bandwidth | byte/s |

이 책에서 벡터를 수학적으로 설명할 때는 기본적으로 **열벡터**를 쓴다. PyTorch는 여러 벡터를 batch의 마지막 축에 배열하므로 코드에서의 전치 방향이 다를 수 있다.

## 0.2 벡터, 행렬, 텐서

- 스칼라(scalar): 숫자 하나. 예: 3.
- 벡터(vector): 순서가 있는 숫자들의 묶음. 예: [2,1].
- 행렬(matrix): 행과 열로 구성한 숫자들의 배열.
- 텐서(tensor): 여러 축을 가진 배열. 예: [batch, sequence, head, head_dim].

Shape [2,3]은 행 2개, 열 3개이고 총 6개 원소를 의미한다. Shape [2,4,3]은 2×4×3=24개 원소다. **차원의 수(rank of tensor)와 선형대수에서의 행렬 rank는 다른 개념이다.**

### 손으로 행렬곱을 해보자

$$
W=\begin{bmatrix}1&2\\3&4\\5&6\end{bmatrix},\quad
x=\begin{bmatrix}2\\1\end{bmatrix}
$$

$$
Wx=\begin{bmatrix}1\cdot2+2\cdot1\\3\cdot2+4\cdot1\\5\cdot2+6\cdot1\end{bmatrix}
=\begin{bmatrix}4\\10\\16\end{bmatrix}
$$

행렬 $W$의 각 행은 입력의 어떤 조합을 계산할지를 정한다. 신경망에서 이 행렬을 학습된 가중치(weight)라고 부른다.

| 항목 | 값 |
|---|---|
| 입력 shape | [2,1] |
| Weight shape | [3,2] |
| 출력 shape | [3,1] |
| Weight 개수 | 6 |
| 실제 scalar 곱셈 | 6 |
| 실제 scalar 덧셈 | 3 |
| 통상 MAC/FMA FLOP 추정 | 12 |

길이 2의 내적에 실제로는 곱셈 2개와 덧셈 1개가 필요하다. GPU의 GEMM 관례에서는 각 weight마다 multiply-accumulate를 2 FLOPs로 계수한다. 이는 실제 instruction 개수와 다르다.

$$
[M,K]\times[K,N]\longrightarrow[M,N],\qquad F_{\rm GEMM}\simeq 2MKN.
$$

PyTorch Linear의 weight는 [out,in]이다. 입력 $X$의 shape가 [B,T,in]이면 코드의 결과는 $XW^\top$이며 shape [B,T,out]이 된다. 이 때문에 수학식 $Wx$와 코드의 $XW^\top$를 같은 projection으로 읽을 수 있다.

## 0.3 내적과 외적: QSA와 GDN으로 갈라지는 길

두 열벡터 $k=(1,2)^\top$, $v=(3,4)^\top$를 생각하자.

$$k^\top v=1\times3+2\times4=11$$

$$kv^\top=\begin{bmatrix}3&4\\6&8\end{bmatrix}$$

| 연산 | 결과 | 모델에서 하는 일 |
|---|---|---|
| 내적 $q^\top k$ | 숫자 1개 | 두 특징이 얼마나 일치하는지 계산 |
| 외적 $kv^\top$ | 행렬 | key 방향과 value 성분의 연관을 기록 |
| $S^\top q$ | 벡터 | 기억 행렬에서 query에 해당하는 값을 회상 |

길이가 128인 두 벡터의 내적에는 약 256 FLOPs가 들지만, 외적 결과는 128×128=16,384개의 원소를 가진다. GDN의 state가 왜 행렬인지 이해하기 위해 이 차이가 필요하다.

### Norm, 단위 벡터, 직교

벡터 $x=(3,4)^\top$의 L2 norm은 $\sqrt{3^2+4^2}=5$. 이를 5로 나누면 길이 1인 단위 벡터 (0.6,0.8)가 된다.

두 벡터가 직교한다는 것은 내적이 0이라는 뜻이다. 예를 들어 (1,0)과 (0,1)은 서로 직교한다. 단위 벡터 $k$에 대해 $kk^\top x$는 $x$의 k 방향 성분을 꺼낸다. $I-kk^\top$는 해당 방향을 제거하고 나머지를 남긴다. 여기서 $I$는 대각선만 1인 항등행렬이다.

$$
k=(1,0)^\top,\quad kk^\top=
\begin{bmatrix}1&0\\0&0\end{bmatrix},\quad
I-kk^\top=\begin{bmatrix}0&0\\0&1\end{bmatrix}
$$

이 식은 [02단원](02-architecture.md)의 GDN에서 특정 기억을 덮어쓰는 원리로 다시 등장한다.

## 0.4 지수함수와 확률

### Sigmoid: 통과 정도를 정하는 숫자

$$\sigma(x)=\frac1{1+\exp(-x)}$$

| x | sigmoid(x) |
|---:|---:|
| -2 | 0.1192 |
| 0 | 0.5 |
| 2 | 0.8808 |

입력이 아무리 커져도 출력은 0과 1 사이에 있다. GDN의 쓰기 강도, shared expert gate, gated residual의 일부 gate에서 이런 성질을 이용한다. SiLU는 $x\sigma(x)$로 입력을 부드럽게 조절한다.

### Softmax: 여러 선택지의 상대적 비율

세 후보의 점수가 (2,1,0)이라면 각각 지수함수를 적용하고 전체 합으로 나눈다.

$$p_i=\frac{\exp(z_i)}{\sum_j\exp(z_j)}$$

결과는 (0.6652,0.2447,0.0900). 모든 값이 양수이고 합은 1이다. 점수에 같은 상수를 더해도 확률이 변하지 않으므로 overflow 방지를 위해 최댓값을 먼저 뺀다.

Temperature $\tau$를 적용하면 $z_i/\tau$를 사용한다. 높은 temperature는 상대 차이를 완화하고 낮은 temperature는 차이를 확대한다. 실제 sampling에는 top-p/top-k 및 다른 logits processor가 더해질 수 있다.

**Attention의 softmax는 과거 위치 간 비율을 만들고, MoE Router의 softmax는 expert 간 비율을 만들고, LM Head의 softmax는 다음 토큰 후보의 확률을 만든다.** 수학 함수는 같지만 대상으로 삼는 축과 목적이 다르다.

## 0.5 미분은 왜 필요한가?

미분은 입력을 아주 조금 바꿨을 때 출력이 얼마나 변하는지 나타낸다. $f(x)=x^2$라면 $f'(x)=2x$. x=3이면 입력을 0.01 증가시켰을 때 출력이 약 0.06 증가한다.

예를 들어 정답 y=5를 맞추는 스칼라 weight w에 대해

$$L(w)=\tfrac12(w-5)^2,\quad L'(w)=w-5.$$

w=1에서 미분은 -4다. 학습률 0.5를 사용해 기울기 반대 방향으로 움직이면

$$w_{\rm new}=1-0.5(-4)=3.$$

정답에 가까워졌다. 여러 원소에 대한 편미분을 모은 벡터 또는 행렬을 gradient라고 부른다. 합성함수는 연쇄법칙을 사용한다. $L(w)=\frac12(y-wx)^2$의 경우

$$
\frac{\partial L}{\partial w}
=\frac{\partial L}{\partial(wx)}\frac{\partial(wx)}{\partial w}
=(wx-y)x.
$$

- 신경망 학습은 weight의 gradient로 parameter를 수정한다.
- GDN은 유사한 수학 구조를 이용해 **추론 중 request state**를 갱신한다. 원본 모델 weight를 학습하는 것이 아니다.
- Ridge Regression은 미분값이 0인 조건을 직접 풀어 detector를 얻을 수 있다. gradient descent 반복이 꼭 필요한 것은 아니다.

이 세 상황을 구분하면 GDN의 Delta Rule과 LM Head 보정이 왜 비슷한 수학을 사용하면서도 완전히 다른 동작인지 이해할 수 있다.

## 0.6 계산량, 저장량, 이동량

FLOPs는 연산 작업량이고 FLOP/s는 처리 속도다. GB와 GiB는 구분한다.

| 단위 | 값 |
|---|---:|
| 1 GFLOP | $10^9$ FLOPs |
| 1 TFLOP | $10^{12}$ FLOPs |
| 1 GB | $10^9$ bytes |
| 1 GiB | $2^{30}$ bytes |
| 1 MiB | $2^{20}$ bytes |
| BF16/FP16 원소 | 2 bytes |
| FP32 원소 | 4 bytes |
| FP8 원소 | 이상적 payload 1 byte |
| FP4 원소 | 이상적 payload 0.5 byte |

Quantization은 표현할 수 있는 숫자의 집합을 줄여 메모리와 데이터 이동을 절약한다. 실제 FP8/FP4는 scale과 packing metadata가 추가될 수 있다. 예를 들어 16개 FP4 값에 1-byte scale을 공유한다는 가정에서는 8+1=9 bytes, 값당 평균 0.5625 bytes. 이것은 04단원에서 사용하는 NVFP4 논리 payload 가정이지 모든 kernel의 실제 allocation이 아니다.

### 작은 연산의 시간 하한

1 GFLOP 연산을 100 TFLOP/s로 실행하는 이상적 compute 시간은 10 μs. 10 MB를 1 TB/s로 읽는 이상적 memory 시간도 10 μs다. 두 작업이 완전히 겹치는 경우 최소 약 10 μs, 전혀 겹치지 않으면 약 20 μs이며 launch 등의 추가 지연은 별도다.

이처럼 parameter 개수, FLOPs, memory bandwidth, 실제 latency는 서로 다른 단위다. 뒤의 모든 성능 계산은 이 구분에서 시작한다.

## 0.7 스스로 계산해 보기

<details><summary>문제 1. Weight [2048,512]에 토큰 32개를 입력한다. 출력 shape, weight bytes(BF16), GEMM FLOPs는?</summary>

출력 [32,2048], weight bytes 2048×512×2=2,097,152 bytes=2 MiB, FLOPs 2×32×2048×512=67,108,864.

</details>

<details><summary>문제 2. 단위 벡터 k=(0,1)에서 I-kkᵀ는 무엇을 하는가?</summary>

행렬 [[1,0],[0,0]]이 된다. 입력의 두 번째 방향 성분을 제거하고 첫 번째 성분은 남긴다.

</details>

<details><summary>문제 3. Attention, MoE, LM head 모두 softmax를 사용한다면 세 확률은 같은 의미인가?</summary>

아니다. attention은 과거 위치에, MoE는 expert에, LM head는 vocabulary에 대한 상대적 비율을 계산한다.

</details>

<details><summary>문제 4. 1,048,576 token의 KV가 token당 20 KiB라면 몇 GiB인가?</summary>

1,048,576×20×1024 / 2³⁰ = 20 GiB. 실제 Qwen4에서는 별도로 index와 recurrent state 등이 추가된다.

</details>

---

다음: [01. 수학과 Transformer](01-foundations.md). 모르는 수식이 나올 때마다 이 장을 찾아보면 된다. 여기의 배경지식만으로 부족한 개념(예: recurrent chunkwise, ridge, sparse selection)은 해당 단원에서 처음부터 유도한다.
