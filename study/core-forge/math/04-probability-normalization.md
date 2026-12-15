# 04. 확률·정보이론·정규화

[목차](README.md) · [활성화 함수](02-activations.md)

![확률 분포와 temperature, normalization](assets/probability.svg)

## 1. 지수와 로그

exp(x)>0이며 exp(a+b)=exp(a)exp(b). log는 역함수이며 곱을 합으로 바꾼다. 여러 토큰의 조건부 확률을 곱하는 대신 log probability를 더할 수 있다. 매우 작은 확률의 곱으로 인한 underflow도 완화할 수 있다.

## 2. 평균, 분산, 표준편차, RMS

평균 μ=Σx_i/n, 분산 v=Σ(x_i−μ)²/n(모집단 정의), RMS=√(Σx_i²/n). RMS²=v+μ². 평균이 0일 때 RMS와 표준편차가 같다.

예 x=[1,2,3]: 평균 2, 분산 2/3, 표준편차≈.8165, RMS≈2.1602. 평균을 제거하는 것과 scale만 바꾸는 것을 구분한다.

## 3. Softmax와 temperature

~~~math
p_i=\frac{\exp(z_i/T)}{\sum_j\exp(z_j/T)},\qquad T>0
~~~

logits [2,1,0]에서 T=1이면 [0.665,0.245,0.090] 근처다. T가 작아지면 최대 score 주변으로 집중되고, 커지면 균등분포에 접근한다. T→0 극한과 greedy 구현은 구분하고 동률도 고려한다. 수치 안정성을 위해 max logit을 뺀 뒤 exp를 계산한다. 같은 상수를 모든 logit에 더해도 softmax 값은 변하지 않는다.

## 4. Entropy, Cross Entropy, KL

~~~math
H(p)=-\sum_i p_i\log p_i
~~~

~~~math
H(p,q)=-\sum_i p_i\log q_i,\qquad
D_{KL}(p\|q)=H(p,q)-H(p)
~~~

one-hot 정답 y에서 cross entropy는 −log q_y. 정답 확률 .9면 .105, .1이면 2.303. natural log를 사용한 단위는 nat. KL은 일반적으로 비대칭이며 거리 metric이 아니다. p_i>0인 곳에 q_i=0이면 KL은 무한대다.

softmax CE에서 ∂L/∂z_i = q_i−1(i=y) (T=1). CLIP은 similarity logits에 이 원리를 적용한다.

## 5. LayerNorm과 RMSNorm

~~~math
\mathrm{LayerNorm}(x)_i=\gamma_i\frac{x_i-\mu}{\sqrt{v+\epsilon}}+\beta_i
~~~

~~~math
\mathrm{RMSNorm}(x)_i=\gamma_i\frac{x_i}{\sqrt{\frac1D\sum_j x_j^2+\epsilon}}
~~~

x=[1,2,3], scale=1,bias=0, ε 무시 시 LayerNorm≈[-1.225,0,1.225], RMSNorm≈[.463,.926,1.389]. 전자는 mean을 제거하고 후자는 제거하지 않는다. 둘 모두 일반적으로 token 내부 hidden feature 축에 적용하며 BatchNorm의 batch 통계와 다르다. learnable scale/bias 및 ε 때문에 최종 출력의 mean/RMS가 항상 정확히 0/1이라고 보장하지 않는다.

RMSNorm의 대표 논문: [Zhang & Sennrich 2019](https://arxiv.org/abs/1910.07467). LayerNorm: [Ba et al. 2016](https://arxiv.org/abs/1607.06450).

## 6. 실습

~~~python
import torch
import torch.nn.functional as F
z = torch.tensor([2., 1., 0.])
for t in [.25, 1., 4.]:
    print(t, (z/t).softmax(-1))
x = torch.tensor([1.,2.,3.])
print(F.layer_norm(x, (3,), eps=0.))
print(x / x.square().mean().sqrt())
~~~

정규화는 GPU에서 reduction과 element-wise 계산을 요구한다. softmax의 안정적인 online 계산과 tiling은 FlashAttention을 이해하기 위한 선수 개념이다. [FlashAttention](https://arxiv.org/abs/2205.14135). 모델 내부의 softmax와 사용자 sampling temperature의 적용 위치를 구분한다.
