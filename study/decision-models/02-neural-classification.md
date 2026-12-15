# 02 — 신경망은 어떻게 판단 점수를 배우는가

[목차](README.md) · [다음](03-architectures.md)

## 1. 선형 결정 경계

입력 벡터 x가 d차원, 가중치 w가 d차원이면 logit z=w^T x+b는 스칼라다. z=0은 초평면이다. sigmoid는 실수 점수를 0~1로 매핑한다.

```math
\sigma(z)=\frac{1}{1+e^{-z}},\quad \frac{d\sigma}{dz}=\sigma(z)(1-\sigma(z))
```

역변환 log(p/(1-p))=z이므로 logit은 log-odds다. z=0이면 p=0.5이며, z가 1 증가하면 odds가 e배 증가한다.

![Sigmoid와 0.5 기준선](figures/sigmoid.svg)

## 2. 여러 선택지: Softmax

Transformer의 표현 h가 d차원일 때 W는 K×d, b는 K차원이다. z=Wh+b는 K차원이다.

```math
p_i=\frac{e^{z_i}}{\sum_{j=1}^K e^{z_j}},\quad
\log\frac{p_i}{p_j}=z_i-z_j
```

z=[2,1,0]이면 p≈[0.665,0.245,0.090]. 동일한 상수 c를 모든 z에 더해도 확률은 같다. 구현은 최댓값을 빼 overflow를 방지한다. softmax는 상호 배타적 선택에 적합하며 multi-label 문제는 독립 sigmoid와 BCE가 일반적이다. 독립 sigmoid가 실제 사건의 통계적 독립성을 보장하지는 않는다.

## 3. Cross entropy와 gradient 유도

정답이 one-hot y라면 negative log likelihood는 다음과 같다.

```math
\mathcal L=-\sum_i y_i\log p_i=-\sum_i y_i z_i+\log\sum_j e^{z_j}
```

합 y_i=1을 이용해 미분한다.

```math
\frac{\partial\mathcal L}{\partial z_i}=p_i-y_i,\qquad
\frac{\partial\mathcal L}{\partial W}=(p-y)h^T
```

정답 클래스가 첫 번째라면 gradient는 [-0.335,0.245,0.090]. gradient descent는 정답 logit을 올리는 방향으로 갱신한다. 실제 backbone의 gradient는 chain rule로 전달된다.

지식 증류는 hard label 외에 teacher 분포 q를 활용한다. temperature T로 두 분포를 부드럽게 만들고 KL divergence를 최소화할 수 있다.

```math
D_{KL}(q||p)=\sum_i q_i\log\frac{q_i}{p_i}
```

teacher의 편향과 오류도 증류될 수 있다. LoRA로 backbone의 일부 선형 투영을 수정하거나 backbone을 고정하고 head만 학습하는 방식 모두 가능하다. head 학습만으로 새로운 문맥 표현을 충분히 얻을 수 있는지는 실험 문제다.

## 4. 분류·랭킹·회귀·판단

| 문제 | 출력 | 일반 loss |
|---|---|---|
| Binary classification | sigmoid | BCE |
| Exclusive multiclass | softmax | CE |
| Multilabel | K sigmoid | BCE 합 |
| Ranking | 후보별 score | pairwise logistic 등 |
| Regression | 연속값 | MSE/MAE 등 |
| Ordinal | 순서가 있는 범주 | ordinal loss/누적 확률 |

점수 1~5는 연속 회귀와 동일하지 않다. 점수 간 간격이 의미상 동일한지, 5가 1의 다섯 배인지 먼저 정의한다. 확률 분포에서 기대점수를 계산하면 3.4 같은 값이 나오지만 개별 판정 라벨은 정수일 수 있다.

## 5. Preference model과 decision head

두 답변 A,B의 reward가 r_A,r_B이면 Bradley–Terry 형태의 선호 확률은 sigmoid(r_A-r_B)다. reward는 보통 절대적인 정확도 확률이 아니다. 상대적 선호를 학습한 모델은 단독 답변의 사실성 판정에서 오판할 수 있다.

참고: [BERT](https://arxiv.org/abs/1810.04805), [InstructGPT](https://arxiv.org/abs/2203.02155).
