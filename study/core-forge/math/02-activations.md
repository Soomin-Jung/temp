# 02. 활성화 함수와 Gated FFN

[목차](README.md) · [미분](01-functions-calculus.md) · [확률/정규화](04-probability-normalization.md)

## 1. 선형변환만으로 부족한 이유

두 affine layer를 연결하면 $(xW_1+b_1)W_2+b_2=x(W_1W_2)+(b_1W_2+b_2)$다. 깊이를 늘려도 하나의 affine 변환으로 축약 가능하다. 중간에 비선형 함수가 있으면 입력에 따라 서로 다른 변환이 생긴다. 단, Transformer의 attention/normalization 자체도 비선형이므로 FFN activation이 모델 내 유일한 비선형 연산은 아니다.

![활성화 함수의 출력과 미분](assets/activations.svg)

가로축은 pre-activation x, 위 패널은 f(x), 아래는 f'(x). ReLU는 0에서 미분 불가능하므로 그림의 도함수는 0을 제외한 양쪽 값이다.

## 2. 대표 함수의 수학과 역사

| 함수 | 정의 | 음수 처리 | 핵심 특성 |
|---|---|---|---|
| Sigmoid | $1/(1+e^{-x})$ | 양의 작은 값 | 0~1, 양쪽 포화 |
| Tanh | $2\sigma(2x)-1$ | 음수 | -1~1, 양쪽 포화 |
| ReLU | $\max(0,x)$ | 완전 제거 | 양수에서 기울기 1 |
| Leaky ReLU | $\max(\alpha x,x)$ (0<α<1) | 작은 기울기 | 음수 gradient 유지 |
| GELU | $x\Phi(x)$ | 일부 통과 | smooth, 확률적 gating 해석 |
| SiLU | $x\sigma(x)$ | 일부 통과 | smooth, 음수 비단조 구간 |

Sigmoid와 tanh는 오래된 수학 함수로 특정 현대 논문의 최초 발명으로 표시하지 않는다.

- [Nair & Hinton 2010, Rectified Linear Units Improve Restricted Boltzmann Machines](https://icml.cc/Conferences/2010/papers/432.pdf): ReLU 계열이 신경망에서 널리 쓰이게 된 대표 연구(함수 자체의 최초 발명 주장 아님).
- [AlexNet 2012](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html): CNN 학습에서 ReLU 사용.
- [Maas et al. 2013](https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf): rectifier의 음수 영역 기울기를 남기는 대표 연구.
- [Hendrycks & Gimpel 2016, GELU](https://arxiv.org/abs/1606.08415): Gaussian CDF로 입력을 가중.
- [Elfwing et al. 2017, SiLU](https://arxiv.org/abs/1702.03118): sigmoid-weighted linear unit.
- [Ramachandran et al. 2017, Swish](https://arxiv.org/abs/1710.05941): 함수 탐색으로 xσ(βx) 제안. β=1에서 SiLU와 동일.
- [Dauphin et al. 2016 preprint / 2017 ICML, GLU](https://arxiv.org/abs/1612.08083): 학습 가능한 gate와 linear path 결합.
- [Shazeer 2020, GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202): Transformer FFN에 GLU 변형(GEGLU, SwiGLU 등)을 적용.

## 3. Sigmoid, Tanh: 포화의 의미

~~~math
\sigma'(x)=\sigma(x)(1-\sigma(x)),\qquad
\tanh'(x)=1-\tanh^2(x)
~~~

sigmoid 미분은 최대 1/4. 큰 절댓값의 입력에서는 0에 접근한다. 깊은 순차 경로에서 작은 기울기를 반복해서 곱하면 gradient가 줄어든다. 확률이나 gate에는 여전히 매우 유용하며, hidden layer의 activation으로 항상 나쁘다는 뜻은 아니다.

## 4. ReLU: 단순함과 문제

x>0이면 gradient=1, x<0이면 0. 0에서 PyTorch는 0을 사용하는 관례가 있다. 어떤 뉴런의 입력이 모든 데이터에서 음수로 유지되면 해당 경로의 gradient가 사라지는 dying ReLU 문제가 발생할 수 있다. Leaky ReLU는 음수에서 α의 기울기를 유지한다.

## 5. GELU: Gaussian CDF를 활용한 weighting

표준정규분포 밀도 φ(x)=(2π)^(-1/2)exp(-x²/2), 누적분포 Φ(x)는 −∞부터 x까지의 밀도 적분이다.

~~~math
g(x)=x\Phi(x),\qquad g'(x)=\Phi(x)+x\phi(x)
~~~

GELU는 x가 증가함에 따라 입력을 통과시키는 정도를 부드럽게 바꾼다. 확률적으로 x를 유지할 확률이 Φ(x)인 Bernoulli gate를 상정하면 기대 출력은 xΦ(x)다. 실제 GELU는 일반적으로 sampling 없이 결정론적으로 계산한다.

~~~math
g(x)\approx\frac{x}{2}\left(1+\tanh\left[\sqrt{\frac{2}{\pi}}(x+0.044715x^3)\right]\right)
~~~

이는 대표적인 tanh 근사식이며 exact CDF 구현과 동일하지 않다. ViT/Transformer의 많은 구현에서 사용하지만 모델별 config를 확인한다.

## 6. SiLU/Swish: 자기 자신으로 통과량을 조절

~~~math
s(x)=x\sigma(x),\qquad
s'(x)=\sigma(x)+x\sigma(x)(1-\sigma(x))
~~~

x=-1에서 σ≈.269, 출력≈−.269, derivative≈.072. x=0의 출력은 0, derivative=.5. 큰 음수에서는 0에 접근하고, 양수에서는 x에 접근한다. GELU와 SiLU는 negative 영역에서 일부 정보를 유지하고 곡선이 비단조일 수 있다. 이것이 모든 작업에서 ReLU보다 우수하다는 정리는 아니다.

## 7. GLU → GEGLU / SwiGLU: 스칼라 함수가 아닌 구조

~~~mermaid
flowchart LR
    X["X: T × D"] --> A["gate_proj: T × F"]
    X --> B["up_proj: T × F"]
    A --> S["SiLU"]
    S --> P["Element-wise multiply"]
    B --> P
    P --> O["down_proj: T × D"]
~~~

SwiGLU FFN에서

~~~math
G=\mathrm{SiLU}(XW_g),\qquad U=XW_u,\qquad Y=(G\odot U)W_d
~~~

G와 U는 서로 다른 학습 가능한 projection. σ gate인 원래 GLU와 달리 SwiGLU의 SiLU 값은 0~1로 제한되지 않는다. 따라서 확률 gate가 아니라 입력 의존적인 곱셈 modulation이다.

작은 예: G 이전 값 -1, U=3이면 SiLU(-1)×3≈−.807. G 이전 값 2, U=3이면 약 5.285. 이것은 한 feature에 대한 설명이며 실제 게이트는 행렬로 계산한다.

일반 2층 FFN은 weight 약 2DF, gated FFN은 3DF. 동일 파라미터 예산에서 gated hidden width를 일반 FFN의 약 2/3로 설정할 수 있다. GEMM FLOPs는 T tokens에서 일반 약 4TDF, gated 약 6TDF. activation/element-wise 비용 별도.

~~~python
import torch
import torch.nn.functional as F
x = torch.randn(4, 8)
wg, wu, wd = torch.randn(8, 16), torch.randn(8, 16), torch.randn(16, 8)
y = (F.silu(x @ wg) * (x @ wu)) @ wd
assert y.shape == (4, 8)
~~~

## 8. GPU 관점

GEMM은 대량의 곱-합을 수행하고 activation은 대체로 element-wise, normalization은 reduction을 포함한다. SiLU/SwiGLU를 별도 kernel로 실행하면 중간 tensor를 HBM에서 읽고 쓸 수 있다. fused activation-multiply 또는 GEMM epilogue는 memory traffic/kernel launch를 줄일 수 있다. 실제 성능은 dtype, tensor shape, kernel/backend에 의존한다. FLOPs 수만으로 latency 우열을 결정하지 않는다.

**자기 점검:** sigmoid와 SiLU의 gradient 차이, GELU에서 CDF를 곱하는 의미, SwiGLU가 두 개의 up/gate projection을 사용하는 이유, parameter 예산과 GPU 연산량 관계를 직접 설명하라.
