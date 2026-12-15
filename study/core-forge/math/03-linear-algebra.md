# 03. 벡터·행렬·공간

[목차](README.md) · [GEMM과 QKV 실습](../../attention/00a-matrix-gemm-to-qkv-from-zero.md)

![벡터 투영과 선형 변환](assets/geometry.svg)

## 1. 내적과 투영

벡터 a=(3,1), b=(2,2). 내적 a·b=8. 길이는 √10, √8. cosine=8/√80≈.8944. 같은 방향이라도 크기가 다르면 raw dot은 달라진다. CLIP이 정규화된 embedding을 사용하는 이유를 연결할 수 있다.

~~~math
a\cdot b=\|a\|_2\|b\|_2\cos\theta,\qquad
\mathrm{proj}_b(a)=\frac{a\cdot b}{b\cdot b}b
~~~

위 예의 projection은 (2,2), residual은 (1,−1)이고 b와 직교한다. 내적 score는 주어진 방향에서의 성분을 비교하는 데 유용하나, Attention의 QK score가 항상 cosine similarity인 것은 아니다.

## 2. 행렬은 공간 변환

열벡터 관례에서 y=Ax. A=[[2,1],[0,1]]을 사용하면 (1,0)→(2,0), (0,1)→(1,1). 단위 정사각형이 평행사변형으로 바뀐다. 코드에서는 batch row-vector XW 관례도 사용한다. transpose 및 shape를 일관되게 추적한다.

rank는 변환의 독립적인 출력 방향 수. [[1,2],[2,4]]의 두 번째 행은 첫째의 두 배이므로 rank=1. 2D 입력을 1D 방향으로 압축한다. 역변환으로 원본을 유일하게 복원할 수 없다.

## 3. SVD와 저랭크

~~~math
A=U\Sigma V^T,\qquad A_k=\sum_{i=1}^k\sigma_i u_iv_i^T
~~~

특잇값을 큰 순서대로 두고 상위 k개만 남기면 Frobenius norm 기준 최적 rank-k 근사다. 오차 제곱은 나머지 특잇값 제곱의 합. LoRA는 pretrained W에 low-rank update ΔW=BA를 학습하는 방식이지 원본 W 전체를 SVD로 잘라내는 방식은 아니다.

## 4. 회전과 RoPE

~~~math
R(\theta)=\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix}
~~~

R^T R=I이므로 norm이 보존된다. 서로 다른 위치의 두 회전은 R(m)^T R(n)=R(n−m)이 되어 dot-product에 상대 위치 차이를 반영할 수 있다. 2D/3D RoPE는 좌표 축에 여러 frequency pairs를 배치한다. 실제 구현은 모델마다 다르다.

## 5. 검증 실습

~~~python
import torch
a, b = torch.tensor([3.,1.]), torch.tensor([2.,2.])
p = (a @ b) / (b @ b) * b
print(p, (a-p) @ b)  # [2,2], 0
A = torch.tensor([[1.,2.],[2.,4.]])
print(torch.linalg.svdvals(A))
~~~

참고: [RoFormer](https://arxiv.org/abs/2104.09864), [LoRA](https://arxiv.org/abs/2106.09685), [Mathematics for Machine Learning](https://mml-book.github.io/).
