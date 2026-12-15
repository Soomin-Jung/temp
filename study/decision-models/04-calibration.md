# 04 — Confidence, calibration, selective prediction

[목차](README.md) · [다음](05-ecosystem.md)

## 1. 확률이 0.9라는 말의 의미

충분히 큰 동일 분포 표본에서 confidence 0.9로 답한 집합의 약 90%가 맞다면 top-label calibration이 양호하다. 개별 요청이 맞는다는 보장은 아니다. 클래스별 calibration, subgroup calibration, deployment distribution은 별도 문제다.

Aleatoric uncertainty는 관측 자체의 모호성, epistemic uncertainty는 모델 지식 부족을 나타내는 개념이다. 단일 softmax entropy만으로 둘을 정확히 분리할 수 없다.

```math
H(p)=-\sum_i p_i\log p_i
```

## 2. 평가 지표

- NLL: 정답 클래스 확률의 음의 로그 평균. 과신 오답을 강하게 벌한다.
- Brier (binary): 평균 (p-y)^2. multiclass는 클래스별 제곱 오차 합의 평균으로 정의 가능하며 convention 명시.
- ECE: confidence bin별 accuracy-confidence 차이의 가중 평균. bin 개수/표본수에 민감.
- AUROC: 양성/음성의 순위 구분력. 확률 교정과 별개.
- AUPRC: 희귀 양성 탐지에서 유용; prevalence 영향을 받는다.

```math
\mathrm{ECE}=\sum_b\frac{|B_b|}{N}|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)|
```

예: 100건 중 confidence 0.9 그룹 50건에서 35건 정답, 0.6 그룹 50건에서 30건 정답이면 accuracy=65%, ECE=0.1. 첫 bin은 20%p 과신이다.

![가상의 reliability diagram](figures/reliability.svg)

## 3. Temperature scaling

검증 데이터에서 양수 T 하나를 최적화한다.

```math
p_i(T)=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}},\qquad
T^*=\arg\min_{T>0}\sum_n-\log p_{y_n}^{(n)}(T)
```

z=[4,0]이면 T=1에서 p≈0.982, T=2에서 p≈0.881, T=4에서 p≈0.731. 양의 T는 argmax를 바꾸지 않으므로 순위 능력을 개선하지 않는다. binary Platt scaling은 slope와 intercept를 학습하며 isotonic regression은 단조 함수로 교정한다. 과적합 방지를 위해 학습/교정/정책 선택/최종 테스트를 분리한다.

## 4. Risk–coverage

confidence c≥tau인 경우에만 자동 응답한다.

```math
C(\tau)=\frac{1}{N}\sum_n\mathbf1[c_n\ge\tau]
```

```math
R(\tau)=\frac{\sum_n\mathbf1[c_n\ge\tau]\mathbf1[\hat y_n\ne y_n]}{\sum_n\mathbf1[c_n\ge\tau]}
```

분모가 0이면 selective risk는 정의하지 않는다. 기권율을 높이면 보통 risk가 감소하지만 단조성은 보장되지 않는다. 업무 손실을 사용하는 weighted risk도 함께 비교한다. 기권 비용이 존재하므로 accuracy 하나만 최적화하지 않는다.

## 5. 보안/품질에서 필요한 통계

FNR=FN/(TP+FN), FPR=FP/(FP+TN). risk 분포를 언어·길이·업무 유형별로 쪼개고 표본 수와 신뢰구간을 보고한다. 독립적인 양성 표본 n에서 FN=0이면 95% 단측 상한은 1-0.05^(1/n)≈3/n이다. n=300에서 오류 0건이어도 약 1%까지 가능하다. 동일 템플릿 변형은 독립 표본으로 보기 어렵다.

Conformal prediction은 exchangeability 등의 조건 하에 marginal coverage를 제공한다. 선택지 집합을 반환하도록 활용 가능하지만 OOD/분포 변화나 클래스별 보안 FNR에 대한 무조건 보장은 아니다.

읽을거리: [Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a), [Selective Classification, 2017](https://arxiv.org/abs/1705.08500), [Conformal prediction introduction](https://arxiv.org/abs/2107.07511).
