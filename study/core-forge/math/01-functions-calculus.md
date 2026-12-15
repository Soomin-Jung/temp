# 01. 함수, 미분, 최적화

[목차](README.md) · [다음: 활성화 함수](02-activations.md)

## 함수는 무엇인가?

함수 f는 입력에 대응하는 출력을 정하는 규칙이다. 그래프에서 가로축은 입력 x, 세로축은 출력 f(x). 선형(엄밀히는 affine) 함수 ax+b에서 a는 입력 변화에 대한 반응률, b는 기준 위치를 결정한다.

![선형·비선형 및 미분](assets/calculus.svg)

예: f(x)=x²에서 x=1→2이면 Δy=3, x=2→3이면 Δy=5. 입력 증가량은 동일해도 출력 증가량은 다르다. 이것이 비선형성이다.

## 평균 변화율에서 순간 변화율

~~~math
f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}h
~~~

x²에 대입하면 분자는 2xh+h²이므로 h≠0에서 2x+h. 극한은 2x. x=2에서는 접선 기울기 4다. h=0으로 나누는 계산이 아니라 h가 0에 접근하는 극한이다. 접선 근사 f(x+δ)≈f(x)+f'(x)δ가 작은 변화의 예측을 가능하게 한다.

## 여러 변수와 gradient

L(w1,w2)=w1²+3w2²이면 각각의 편미분은 2w1, 6w2. gradient는 이들을 벡터로 묶는다.

~~~math
\nabla L=[2w_1,6w_2]^T,\qquad
w_{t+1}=w_t-\eta\nabla L(w_t)
~~~

(2,1)에서 η=0.1이면 (1.6,0.4). loss 7에서 3.04로 감소한다. 경사하강은 국소적으로 가장 가파른 상승 방향의 반대쪽으로 이동한다(유클리드 거리 기준). step이 너무 크면 오히려 loss가 증가할 수 있다.

## 연쇄법칙과 역전파

f(g(x))의 미분은 f'(g(x))g'(x). 신경망에서 출력의 손실을 입력·가중치의 변화에 연결한다.

~~~math
z=wx+b,\quad a=\sigma(z),\quad L=(a-y)^2/2
~~~

~~~math
\frac{\partial L}{\partial w}=(a-y)\,a(1-a)\,x
~~~

w=0,b=0,x=2,y=1이면 a=.5, gradient=-.25. SGD의 learning rate .1이면 w=.025. activation의 기울기가 작다면 뒤에서 큰 gradient가 전달되어도 앞쪽으로 작게 전달된다. 깊은 네트워크에서는 여러 Jacobian의 곱이 나타나므로 vanishing/exploding gradient가 발생할 수 있다. 실제 네트워크는 residual 등 여러 경로를 가지므로 단순한 곱만으로 전체 현상을 설명하지 않는다.

## Hessian, curvature, Jacobian

Jacobian J의 원소 J_ij=∂y_i/∂x_j는 벡터 함수의 국소 선형 근사다. Hessian은 scalar loss의 이차 미분 행렬. 위 L의 Hessian은 diag(2,6), w2 방향 곡률이 더 크다. 최적화 알고리즘은 방향마다 서로 다른 곡률과 scale을 다뤄야 한다.

## 작은 실습

~~~python
import torch
w = torch.tensor([2., 1.], requires_grad=True)
loss = w[0]**2 + 3*w[1]**2
loss.backward()
print(w.grad)  # [4, 6]
print(w.detach() - 0.1*w.grad)  # [1.6, .4]
~~~

자동미분은 forward 계산에 대응하는 연쇄법칙을 실행한다. gradient 계산과 optimizer의 update는 별개의 단계다.

다음: [활성화 함수](02-activations.md). 참고: [Dive into Deep Learning: calculus](https://d2l.ai/chapter_preliminaries/calculus.html), [PyTorch autograd](https://pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html).
