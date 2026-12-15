# From Pixels to Intelligence
## 픽셀에서 언어까지: Vision-Language Model 원리 학습서

> 독자: Transformer 기반 LLM의 기본 추론 구조는 알고 있지만 컴퓨터 비전은 처음 공부하는 엔지니어. 목표는 논문의 용어를 암기하는 것이 아니라 이미지가 어떻게 수치화되고, 의미가 학습되고, 출력 토큰 확률을 바꾸는지 독립적으로 설명하는 것이다.

**학습 순서:** 기초 수학 → 이미지와 특징 → ViT → 이미지-언어 정렬 → 생성형 VLM → OCR/문서 → 현대 아키텍처 → GPU 비용과 서빙. 예제의 숫자는 명시적으로 가정한 값이며 실제 체크포인트 설정이 아니다. 공개 논문에 기반한 교재이며 특정 최신 모델의 성능 순위를 주장하지 않는다.

## 선수 학습과 기술 계보

- [LLM 원리 및 발전 계보](../../study/llm/README.md): 언어 backbone의 공통 수학과 기술 역사.

- [00 — VLM 기술 발전 계보: 원 논문과 아키텍처 조합](00-lineage.md)
- [AI Mathematics: 함수·미분·활성화·선형대수·확률](../../study/core-forge/math/README.md)

## 목차

| 장 | 주제 | 도달 목표 |
|---|---|---|
| 1 | 숫자로서의 이미지 | RGB, 샘플링, 양자화, 보간을 이해 |
| 2 | 신경망과 학습 | 내적, 선형변환, 비선형성, gradient를 직접 계산 |
| 3 | CNN과 특징 | 경계 검출과 receptive field를 유도 |
| 4 | Vision Transformer | Patch, 위치, Attention의 shape 추적 |
| 5 | CLIP과 SigLIP | 이미지와 언어가 같은 의미 공간에 정렬되는 이유 |
| 6 | 생성형 VLM | Projector, fusion, 학습 loss, 토큰 생성 |
| 7 | 사진과 문서 | OCR, layout, 표, 수식 및 오류 이해 |
| 8 | 현대 VLM | Qwen-VL, DeepStack, 동적 해상도, 영상 |
| 9 | 비용 모델 | FLOPs, activation, HBM, KV cache 계산 |
| 10 | Serving | 이미지 캐시, 스케줄러, EPD와 SLO |
| 11 | 교류회 및 실험 | 검증 실험과 설명 순서 |

실행 실습은 [LABS.md](LABS.md)를 참고한다.

---

# 1. 이미지란 무엇인가?

## 1.1 실제 세계에서 텐서까지

광학적으로 카메라는 연속적인 장면의 빛을 센서의 유한한 위치에서 측정한다. 디지털 이미지는 이를 공간적으로 샘플링하고 밝기/색상 값을 양자화한 결과다. 픽셀은 의미 단위가 아니라 측정값이다. 개별 RGB 값만으로 객체를 식별할 수 없고, 주변과 전체 문맥이 필요하다.

RGB 이미지의 shape는 $H\times W\times 3$. 채널은 Red, Green, Blue. 8-bit RGB는 채널마다 0~255 정수로 표현한다. 검은색은 (0,0,0), 흰색은 (255,255,255), 빨간색은 (255,0,0). 흑백 이미지도 중간 밝기가 있을 수 있는 grayscale과 두 값만 갖는 binary image를 구분한다.

예를 들어 1920×1080 RGB uint8 원본은 6,220,800 bytes(약 5.93 MiB). JPEG 파일 크기는 압축 결과이므로 이 숫자와 다르다. 파일을 디코딩한 뒤 float32로 바꾸면 4배가 된다. Base64는 파일 bytes를 문자열로 표현하는 전송 형식이지 시각 모델의 입력 특징이 아니다.

```mermaid
flowchart LR
 A["빛과 장면"] --> B["센서 / 공간 샘플링"]
 B --> C["양자화 / RGB 배열"]
 C --> D["PNG·JPEG 등 파일"]
 D --> E["Decode / Resize"]
 E --> F["Normalize / Tensor"]
```

## 1.2 해상도는 정보량과 어떻게 연결되는가

해상도는 샘플 개수이고, 세부 구조를 보존하는 정도는 렌즈, 초점, 대비, 압축, 노이즈, 샘플링에도 좌우된다. 연속 신호의 최고 주파수가 f라면 이상적인 복원에는 2f보다 높은 샘플링 주파수가 필요하다(Nyquist). 실제 이미지의 급격한 경계는 넓은 주파수 대역을 가지므로 축소 전에 저역통과 필터를 적용하지 않으면 aliasing(모아레, 가짜 패턴)이 생길 수 있다.

보간은 미지의 좌표 값을 주변 샘플로 근사한다. 1D linear interpolation은 x가 a와 b 사이에서 비율 t에 위치할 때 (1−t)a+tb. Bilinear는 두 축에 각각 이를 적용한다. 작은 글자 이미지를 확대해도 이미 소실된 획은 복원된다고 보장할 수 없다.

## 1.3 Normalization은 왜 필요한가

uint8을 [0,1] 범위로 바꾸고 모델 학습 시의 평균과 표준편차를 적용하는 예:


```math
x'_{h,w,c}=\frac{x_{h,w,c}/255-\mu_c}{\sigma_c}
```


모델마다 mean/std, resize, interpolation, crop, 색상 변환 정책이 다르다. pretrained processor를 사용해야 학습 분포와 일치한다. 보통 모델 입력은 PyTorch NCHW([batch,channel,height,width])이지만 patchified tensor를 넘기는 구현도 있다.

**확인 문제:** 1000×1000 RGB를 float16으로 변환하면? 6,000,000 bytes. JPEG 용량과 모델이 보는 해상도가 왜 독립적인가?

---

# 2. 수학과 학습: 의미는 어디에서 생기는가?

## 2.1 벡터, 행렬, 텐서

벡터는 순서가 있는 수의 묶음, 행렬은 2차원 배열, 텐서는 일반적인 다차원 배열이다. 차원 D는 한 표현을 구성하는 수의 개수이고, 시퀀스 길이 N은 표현의 개수다. [N,D]에서 두 축을 혼동하지 않는다.

내적 $a\cdot b=\sum_i a_ib_i$는 대응 성분의 곱을 더한 값이다. 예를 들어 a=[1,2], b=[3,4]이면 11. 내적은 입력과 가중치 패턴의 일치 정도를 측정할 수 있으나 벡터 크기의 영향도 받는다. cosine은 크기를 나눠 방향을 비교한다.

선형 계층 $y=xW+b$에서 x가 [1,3], W가 [3,2]이면 y는 [1,2]. 각 출력 성분은 입력의 서로 다른 가중합. 예를 들어 x=[2,1,0], W의 열이 [1,0,−1], [0,2,1]이면 bias가 없을 때 y=[2,2].

## 2.2 비선형성

선형 계층만 여러 개 연결하면 하나의 선형 계층으로 합칠 수 있다. 복잡한 판별 경계를 만들려면 비선형성이 필요하다. ReLU(x)=max(0,x), GELU(x)=xΦ(x) (Φ는 표준정규 누적분포). Transformer MLP는 선형변환 사이에 활성화 함수를 사용한다. gated MLP는 두 projection을 원소별로 결합하기도 한다.

## 2.3 확률, softmax와 cross entropy

logit은 정규화되지 않은 점수다. softmax는 점수를 확률분포로 바꾼다.


```math
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}},\qquad \mathcal L=-\log p_{y}
```


정답 클래스 y의 확률이 0.9면 loss≈0.105, 0.1이면 ≈2.303. 정답의 logit에 대한 gradient는 p_y−1, 오답은 p_i. 따라서 경사하강은 정답 점수를 올리고 오답 점수를 낮추는 방향으로 작용한다(파라미터 공유 때문에 개별 샘플에서 항상 단조 변화하는 것은 아님).

## 2.4 역전파의 손계산

단일 뉴런 $z=wx$, $p=\sigma(z)=1/(1+e^{-z})$, 정답 y=1, binary CE를 사용하자. 미분의 연쇄법칙으로


```math
\frac{\partial \mathcal L}{\partial w}=(p-y)x
```


x=2,w=0이면 p=0.5, gradient=−1. learning rate 0.1이면 w'=0−0.1(−1)=0.1, 새 p=σ(0.2)≈0.550. 학습은 사람이 '이 숫자는 고양이의 귀'라고 가중치를 지정하는 것이 아니라 데이터와 목표함수에 의해 파라미터를 바꾸는 과정이다.

## 2.5 Embedding, feature, latent representation

Embedding은 입력을 벡터로 표현한 결과. Feature는 예측에 사용되는 특성/표현. Latent는 직접 관찰되지 않는 내부 표현. 어느 벡터의 한 성분이 특정 객체 하나에 대응한다고 보장되지 않는다. 의미는 여러 차원과 계층에 분산될 수 있다.

**핵심:** 텍스트 임베딩과 이미지 임베딩의 차원을 같게 만든다고 의미가 일치하지 않는다. 학습 목적과 데이터가 연결을 만든다.

---

# 3. CNN: 픽셀 사이의 지역적 관계

## 3.1 수직 경계 검출의 직접 계산

흰색=1, 검은색=0인 작은 grayscale 이미지에서 다음 3×3 영역을 생각하자.

```text
X = 0 0 1       K = -1 0 1
    0 0 1           -1 0 1
    0 0 1           -1 0 1
```

원소별 곱의 합은 3. 균일한 밝기 영역에서는 −1+1=0이 각 행에서 성립하므로 0이다. 반대 방향 경계에서는 −3. 이것이 가장 단순한 특징 검출이다. 실제 학습 CNN에서는 K가 학습 가능한 weight이며, RGB이면 각 출력 필터에 모든 입력 채널에 대한 가중치가 있다.

딥러닝 라이브러리의 Conv2d는 보통 수학적 convolution처럼 kernel을 뒤집지 않는 cross-correlation을 계산한다.


```math
Y_{o,i,j}=b_o+\sum_{c,u,v}K_{o,c,u,v}X_{c,is+u-p,js+v-p}
```


stride s, padding p, kernel size k, dilation d일 때 한 축 출력은


```math
O=\left\lfloor\frac{I+2p-d(k-1)-1}{s}\right\rfloor+1
```


예: 32×32, kernel 3, stride 1, padding 1 → 32×32. stride 2 → 16×16. kernel 가중치를 공간 전체에서 공유하므로 임의의 위치별 가중치를 두는 것보다 파라미터가 적고 translation equivariance에 유리하다(경계, stride 등으로 완전하지 않음).

## 3.2 Receptive field

한 출력이 입력의 어느 범위에 의존하는지 나타낸다. 초기 r=1, jump j=1. layer l에서


```math
r_l=r_{l-1}+(k_l-1)d_lj_{l-1},\quad j_l=j_{l-1}s_l
```


3×3 stride1 2층이면 r=5, 3층이면 r=7. 깊은 층은 더 넓은 범위의 특징을 조합한다. 이는 가능한 최대 영역이며 실제 gradient의 영향 분포인 effective receptive field와 구분한다.

## 3.3 사진에서 물체까지

경계·방향 → 질감이나 부분 형태 → 객체와 장면이라는 설명은 유용한 직관이다. 그러나 특정 뉴런이 반드시 그 순서로 의미를 갖는 것은 아니다. 물체의 모양, 배경, 색의 상관관계, 학습 데이터 편향까지 이용할 수 있다. 학습 데이터가 바뀌면 추출되는 특징도 달라진다.

CNN에서 파라미터를 공유하는 지역 필터와 달리, ViT는 입력에 의존하는 attention 가중치로 patch 사이 정보를 혼합한다. ViT도 patch embedding에 convolution을 사용할 수 있으므로 CNN과 ViT가 완전히 배타적인 것은 아니다.

---

# 4. Vision Transformer: 이미지가 시퀀스가 되는 과정

원전: [ViT, 2020](https://arxiv.org/abs/2010.11929). Transformer 기반 이미지 분류의 대표 출발점이다. 현대 VLM은 이 아이디어를 다양한 방식으로 수정한다.

## 4.1 Patch embedding

224×224 RGB, P=16을 가정하면 14×14=196 patches, 한 patch에 16×16×3=768 scalar. flatten은 값을 일정한 순서로 펼칠 뿐 정보 추출을 수행하지 않는다. 각 patch에 공유하는 선형변환을 적용한다.


```math
N=(H/P)(W/P),\quad X_p\in\mathbb R^{N\times P^2C},\quad Z=X_pW_E+b_E
```


D=768이면 W_E는 [768,768], Z는 [196,768]. P=16, stride=16, out_channels=D인 Conv2d는 일치하는 weight 배치로 동일 연산을 구현할 수 있다. 실습에서 검증한다. 원래 ViT의 분류용 CLS 토큰을 더하면 197개이지만 생성형 VLM이 이를 반드시 사용하지는 않는다.

Patch는 문자나 객체 단위가 아니다. 한 patch에 여러 문자의 일부가 있을 수도 있고, 하나의 문자가 여러 patch를 가로지를 수도 있다.

## 4.2 위치 정보

위치를 주지 않은 bidirectional self-attention은 입력 permutation에 equivariant하다. 행 순서를 바꾸면 출력도 동일하게 재배열되므로 위치 자체를 추론할 독립적인 좌표 신호가 없다. 패치 내부 픽셀 순서와 패치 간 위치는 다른 문제다.

학습 가능한 위치 벡터 e_(r,c)를 더하는 방식: z_i←z_i+e_i. 2D sinusoidal 방식은 높이와 너비 좌표 각각을 주파수별 sin/cos로 부호화할 수 있다. 학습된 위치 표를 다른 해상도에 사용할 때는 보간 등이 필요할 수 있다.

RoPE는 벡터의 두 성분을 위치에 따라 회전한다.


```math
R(\theta)=\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix}
```


q를 위치 m, k를 위치 n에서 각 주파수 ω로 회전시키면


```math
(R(m\omega)q)^T(R(n\omega)k)=q^TR((n-m)\omega)k
```


회전행렬의 직교성으로 상대 위치가 내적에 반영된다. 2D는 일부 성분 쌍을 높이, 일부를 너비에 할당할 수 있으며 3D는 시간까지 포함한다. 이는 대표적 구성 방식이지 모든 구현의 정확한 정의는 아니다.

## 4.3 Attention의 수치 예제

Z:[N,D], W_Q/W_K/W_V:[D,D]를 가정한다. h heads이면 d=D/h. head 하나의 Q,K,V는 [N,d]. score=QK^T/√d는 [N,N]. softmax를 행별로 적용하고 V를 곱하면 [N,d]. concat하면 [N,D]로 돌아온다.


```math
A=\mathrm{softmax}(QK^T/\sqrt d),\quad O=AV
```


작은 예제: d=2, q=[1,0], k1=[1,0], k2=[0,1], v1=[2,0], v2=[0,4]. score=[0.707,0], softmax≈[0.670,0.330]. 출력≈[1.340,1.320]. 각 patch의 표현이 다른 patch의 값에 따라 변한다.

왜 √d로 나누는가? q,k 성분을 독립이고 평균 0, 분산 1로 단순 가정하면 곱의 합 분산은 d. 나누면 분산이 약 1로 안정되어 큰 d에서 softmax 포화가 완화된다.

Vision Encoder는 보통 미래 토큰을 차단하는 causal mask가 필요 없다. 모든 patch를 서로 참고할 수 있다. Window attention이나 sparse attention 등은 예외적으로 연결 범위를 제한한다.

## 4.4 Transformer block

```mermaid
flowchart TD
 A["Z: N × D"] --> B["LayerNorm"]
 B --> C["QKV / Multi-head Attention"]
 A --> D["Residual Add"]
 C --> D
 D --> E["LayerNorm"]
 E --> F["MLP / Nonlinearity"]
 D --> G["Residual Add"]
 F --> G
```

LayerNorm은 각 토큰의 feature 축에서 평균/분산을 계산하고 학습 가능한 scale/bias를 적용한다. Residual은 변환 전 입력을 더하여 정보 및 gradient 전달 경로를 제공한다. 위는 pre-norm 예시다. 층을 반복하면서 지역적 특성과 장면 수준 문맥이 상호 작용한다. Attention weight만으로 모델의 인과적 판단을 완전히 설명할 수는 없다.

**확인 문제:** 448×448, P=16이면 784 patches. 해상도를 두 축에서 2배로 키우면 patch 수 4배, full attention의 쌍 수 16배다.

---

# 5. 시각적 의미를 언어와 연결하는 학습

## 5.1 CLIP: 같은 공간의 두 encoder

[CLIP (2021)](https://arxiv.org/abs/2103.00020)은 이미지와 그 설명을 짝으로 학습한다. 이미지 encoder f와 text encoder g는 서로 다른 입력을 정규화된 공통 차원의 벡터로 보낸다.


```math
v_i=f(I_i)/\|f(I_i)\|,\quad t_j=g(T_j)/\|g(T_j)\|
```


배치 B개의 이미지와 문장을 준비하면 similarity matrix [B,B]가 만들어진다. 예를 들어 정답 쌍을 대각선에 배치한다.

| | 고양이 문장 | 사과 문장 | 자동차 문장 |
|---|---:|---:|---:|
| 고양이 이미지 | .9 | .1 | .0 |
| 사과 이미지 | .0 | .8 | .2 |
| 자동차 이미지 | .1 | .0 | .9 |

숫자는 설명용. $s_{ij}=v_i^Tt_j/\tau$, τ는 temperature.


```math
L_{I\to T}=-\frac1B\sum_i\log\frac{e^{s_{ii}}}{\sum_j e^{s_{ij}}}
```


텍스트에서 이미지를 찾는 역방향 loss도 계산하고 평균낸다. score가 [2,0]일 때 정답 확률≈.881, CE≈.127. [0,2]이면 정답 확률≈.119, CE≈2.127. 역전파는 encoder가 의미적으로 관련된 쌍의 score를 높이도록 학습시킨다.

CLIP은 retrieval이나 zero-shot classification에 유용하다. 그러나 전체 이미지 pooled vector가 비슷하다는 것만으로 이미지의 모든 문자와 위치를 보존한다는 뜻은 아니다. 생성형 VLM은 종종 vision encoder의 여러 patch feature를 활용한다.

## 5.2 SigLIP

[SigLIP (2023)](https://arxiv.org/abs/2303.15343)은 배치 전체 softmax 대신 이미지-텍스트 쌍마다 sigmoid 기반 목적함수를 적용한다. 정답 쌍 y=+1, 불일치 쌍 y=−1, score s=a v_i^Tt_j+b.


```math
L=-\frac1B\sum_{i,j}\log\sigma(y_{ij}s_{ij})
```


위는 논문의 배치 정규화 방식에 맞춘 표현이며 scale/bias는 학습 가능하다. softmax 정규화를 위해 전체 row/column이 필요하지 않지만, negative pair 계산/통신 비용이 사라지는 것은 아니다. 큰 배치에서 false negative(실제로 둘 다 고양이인 쌍 등)가 생길 수도 있다.

## 5.3 Contrastive 외의 시각 학습

Supervised classification은 정해진 클래스의 loss를, masked image modeling은 가린 영역의 픽셀/특징 재구성을, self-distillation은 teacher의 표현과 student의 표현 일치를 목표로 한다. 목적함수에 따라 표현의 장점이 다르다. 예: [MAE](https://arxiv.org/abs/2111.06377), [DINOv2](https://arxiv.org/abs/2304.07193) (추가 독서).

---

# 6. 언어 모델이 이미지에 조건화되어 답변하는 방식

## 6.1 대표 아키텍처: visual tokens as embeddings

[LLaVA (2023)](https://arxiv.org/abs/2304.08485)는 pretrained vision encoder와 LLM을 연결하고 visual instruction tuning을 수행하는 대표 사례다.

```mermaid
flowchart TD
 I["Image tensor"] --> V["Vision encoder: N × Dv"]
 V --> M["Projector / Merger: M × Dl"]
 T["Text IDs"] --> E["Embedding: S × Dl"]
 M --> C["Interleave: (M+S) × Dl"]
 E --> C
 C --> P["LLM causal prefill"]
 P --> K["KV Cache"]
 K --> D["Autoregressive decode"]
 D --> O["LM head → softmax → token"]
```

Vision encoder 출력 F:[N,Dv]. 선형 projector W:[Dv,Dl]이면 F W:[N,Dl]. MLP projector는 비선형성을 추가한다. Merger는 N을 M으로 줄이기도 한다. 예를 들어 2×2 인접 patch의 feature를 concatenate하면 [N/4,4Dv], projection을 통해 [N/4,Dl]이 된다(격자가 정확히 나누어떨어질 때).

이미지 placeholder를 실제 visual embedding sequence로 치환하거나 대응 위치에 scatter하는 구현이 있다. 일반 텍스트 token ID는 vocabulary lookup을 하지만 visual embedding은 대개 연속 벡터다. 'visual token'은 반드시 vocabulary의 정수 ID라는 뜻이 아니다.

LLM의 hidden state h가 출력 단계에 도달하면 $z=hW_{lm}$ (W는 [Dl,V])로 vocabulary logits를 계산한다. 이미지 입력으로 인해 h가 달라지고 결과적으로 출력 확률도 변한다. 모델은 이미지 전체를 반드시 텍스트로 변환하고 나서 이해하는 것이 아니다.

## 6.2 어떻게 연결부가 의미를 학습하는가

이미지 I, 질문 x, 정답 y=(y1,...,yT)를 제공한다. Teacher forcing은 정답의 이전 토큰을 조건으로 다음 토큰을 예측하게 한다.


```math
L=-\sum_{t=1}^T\log p_\theta(y_t\mid I,x,y_{<t})
```


실제 SFT에서는 prompt/placeholder 영역의 loss를 masking할 수 있다. 한 training step에서 loss→LM head→LLM→projector→encoder로 gradient 경로가 이어진다. freeze한 파라미터는 update되지 않는다. encoder를 freeze해도 projector 또는 LLM은 학습할 수 있다. LLaVA 원형은 연결부 정렬 단계와 시각 instruction tuning 단계를 사용한다. 모든 현대 VLM이 동일 단계인 것은 아니다.

Caption 학습만으로 정확한 OCR, 위치 grounding, 수식 판독을 보장하지 않는다. 이를 위한 데이터와 학습 목표가 필요하다: image captions, OCR transcription, bounding box 좌표, 표 markup, 문서 QA, interleaved multimodal corpus. SFT 이후 preference optimization/RL 등이 적용될 수 있으나 구조 자체의 필수 조건은 아니다.

## 6.3 다른 결합 방식

| 유형 | 정보 전달 | 비용/특징 |
|---|---|---|
| Embedding insertion | visual features를 LLM 시퀀스에 삽입 | 기존 causal backbone 활용; context 및 KV 부담 |
| Cross-attention | text query가 별도 visual K,V 참조 | 별도 메모리와 attention layer; visual sequence를 text self-attention에 넣지 않을 수 있음 |
| Resampler | 고정/제한된 query들이 많은 visual features를 요약 | LLM 입력 부담 감소; 세밀한 시각 정보 손실 가능 |
| Unified multimodal | 공통 Transformer에서 서로 다른 modality를 처리 | 모달 간 상호작용 및 학습 설계에 따라 다름 |

Cross-attention의 Q:[S,d], K/V:[N,d]이면 score는 [S,N]. self-attention과 달리 두 시퀀스 길이가 다를 수 있다. [Flamingo](https://arxiv.org/abs/2204.14198), [BLIP-2](https://arxiv.org/abs/2301.12597)는 추가 비교 대상. 모델 구현에서 encoder cross-attention cache와 decoder self-attention KV를 구별하라.

---

# 7. 사진과 흑백 문서: OCR이 되는 이유

## 7.1 검은색과 흰색만으로 어떻게 의미를 알까?

색의 다양성과 의미의 다양성은 별개다. 문자에는 획, 모서리, 곡선, 반복되는 글자 모양과 배치라는 공간 정보가 있다.

```text
E          F
#####      #####
#....      #....
####.      ####.
#....      #....
#####      #....
```

이 예에서 E/F를 구분하는 정보는 마지막 행의 네 픽셀이다. Vision encoder는 이런 특징과 다른 주변 patch 정보를 표현할 수 있고, 정답 문자/문서의 생성 loss를 통해 그 차이가 출력 토큰에 영향을 주도록 학습할 수 있다. 다만 실제 feature가 글자 하나씩 명시적으로 분리된다고 단정할 수는 없다.

폰트, 굵기, 기울기, 조명, 배경, 해상도를 다양화한 데이터는 같은 문자에 대한 불필요한 변화를 무시하도록 도울 수 있다. OCR의 특징은 작은 차이를 무시할 때 오히려 오류가 커진다는 것. 자연 이미지 분류에서 유용한 불변성이 문자 인식에서는 항상 유용하지 않다.

## 7.2 전통 OCR과 end-to-end OCR

| 방식 | 처리 |
|---|---|
| 전통 pipeline | 문서/텍스트 영역 검출 → 줄/단어 인식 → 읽기 순서 → 후처리 |
| TrOCR | 이미지 Transformer encoder + 텍스트 Transformer decoder로 문자/wordpiece 생성 |
| Donut | 별도 OCR 엔진 없이 문서 이미지에서 구조화된 결과를 생성 |
| 범용 VLM | 질문과 문서 visual features를 조건으로 transcription/QA/markup 등을 생성 |

OCR-free란 외부 OCR 엔진 의존성이 없다는 뜻이지 문자 인식 능력이 없다는 뜻이 아니다. [TrOCR](https://arxiv.org/abs/2109.10282), [Donut](https://arxiv.org/abs/2111.15664).

CTC도 전통적인 시퀀스 인식 학습을 이해하는 좋은 예다. frame별 문자/blank 확률을 내고, 반복 collapse 및 blank 제거를 통해 target 문자열이 되는 경로 확률의 합을 최대화한다. 예를 들어 A A blank B → AB. AA를 출력하려면 A blank A 같은 경로가 필요하다. 모든 VLM이 CTC를 사용하는 것은 아니며 autoregressive VLM은 보통 다음 토큰 CE로 학습한다.

## 7.3 문자 판독과 언어적 추측의 차이

가려진 '고양_'를 '고양이'로 읽으면 정답일 수도 있으나 보이는 획을 인식한 것인지 언어적 prior로 추측한 것인지 구분하기 어렵다. 개념적으로 Bayes 식:


```math
p(y\mid I)\propto p(I\mid y)p(y)
```


시각적 증거와 언어적 prior가 모두 영향을 줄 수 있음을 보여주는 설명 모델이다. 일반 VLM이 이 두 확률을 독립적으로 계산한다는 주장이 아니다. 무작위 문자열, 동일한 시각 혼동 쌍(0/O, 1/l/I), 가려진 문자로 평가하면 언어적 보정의 영향을 분리하는 데 도움된다.

## 7.4 Layout과 표, 수식

문서 읽기 순서는 단순 좌→우, 위→아래가 아니다. 다단 문서, 표의 병합 셀, 각주, 세로쓰기 등 구조를 고려해야 한다. OCR은 정확한 문자열, layout analysis는 영역/관계, document QA는 질문에 대한 답이라는 서로 다른 과제다.

예를 들어 x²와 x2는 비슷한 문자지만 2의 상대 위치가 다른 수식이다. 분수는 위아래 관계, 행렬은 행·열 관계를 가진다. 모델은 해당 2D 관계에서 LaTeX처럼 직렬화된 문자열을 생성하도록 학습될 수 있다. 표는 Markdown으로 표현할 수 있지만 rowspan/colspan을 보존하려면 HTML/구조화된 데이터가 유리할 수 있다.

## 7.5 문서 인식의 평가

CER=(substitution+deletion+insertion)/정답 문자 수. WER는 단어 단위. 예: ABCD를 ABXD로 출력하면 CER=1/4=25%. insertion 때문에 CER이 100%를 넘을 수도 있다. Unicode normalization, 공백 처리, 대소문자 정책을 사전에 고정한다. 한글은 NFC 문자열 code point 기준과 자모 기준이 다르다. 표는 cell accuracy와 구조 일치도를 분리하고, 수식은 normalized markup 및 렌더링 비교를 고려한다. QA 정확도만으로 OCR의 충실도를 평가하지 않는다.

[DeepSeek-OCR (2025)](https://arxiv.org/abs/2510.18234)은 문서의 시각적 표현을 소수의 visual tokens로 압축하고 decoder에서 복원하는 연구다. 이는 image-to-text가 높은 정보 밀도를 가질 수 있음을 보여주지만 모든 문서에서 무손실 압축을 보장하지 않는다. 실제 압축률과 인식률을 함께 비교해야 한다.

---

# 8. 현대 VLM: 해상도, 위치, 영상

## 8.1 Dynamic resolution과 token merger

고정 224×224 리사이즈는 긴 문서의 작은 글씨를 잃을 수 있다. Dynamic resolution은 aspect ratio와 pixel budget을 고려해 입력 크기를 조절한다. Tiling은 전역 축소 이미지와 지역 crop을 함께 처리할 수 있다. 단점은 중복 feature, 경계 분절, tile 사이 관계 추론 비용이다.

설명용 P=14, 2×2 spatial merge, 1120×1120 RGB 예시:
- vision grid: 80×80=6400 patches
- merger 이후: 40×40=1600 visual tokens
- 2240×2240이면 25600 patches, 6400 visual tokens

Merger는 feature를 학습 가능한 방식으로 압축하지만 잃은 정보를 항상 복구할 수는 없다. 모델에 따라 temporal patch, padding, crop, resize factor, 특수 token이 추가된다. 실제 수는 processor 출력과 모델의 placeholder count를 통해 확인한다.

## 8.2 Qwen-VL 계열에서 배울 점

[Qwen2.5-VL 기술 보고서](https://arxiv.org/abs/2502.13923): 동적 해상도의 vision transformer, window attention, 시공간 위치 표현과 문서/grounding 기능을 공부할 수 있다. window 내부 토큰 수가 w로 고정이라면 window attention의 pair 연산은 N²가 아니라 Nw에 비례한다. global attention layer가 섞여 있다면 각각 합산해야 한다.

[Qwen3-VL 기술 보고서](https://arxiv.org/abs/2511.21631): vision encoder/merger/LLM의 구조에 여러 층의 시각 특징을 LLM 초기 층들에 전달하는 DeepStack, 시공간 좌표에 주파수 성분을 교차 배치하는 interleaved MRoPE, 영상의 명시적인 timestamp 표현을 도입했다. DeepStack은 단순히 입력 visual token 수를 증가시키는 방식과 동일하지 않다.

```mermaid
flowchart LR
 V1["ViT 중간 feature"] --> M1["Merger"]
 V2["ViT 다른 층 feature"] --> M2["Merger"]
 V3["ViT 최종 feature"] --> M3["Merger"]
 M3 --> L0["LLM 입력"]
 L0 --> L1["초기 LLM layer"]
 L1 --> L2["다음 LLM layer"]
 M1 --> L1
 M2 --> L2
```

개념도이며 실제 layer index와 injection 연산은 모델 revision의 구현을 확인한다. 특정 모델이 가장 최신이거나 가장 우수하다고 전제하지 않는다.

## 8.3 영상의 시간 축

비디오는 [T,H,W,C] 텐서 또는 프레임 시퀀스다. 2 fps로 10초를 샘플링하면 단순 계산으로 약 20프레임. temporal patch size t=2이면 padding을 제외하고 10 temporal groups. 공간 P=14, 해상도 280×280이면 10×20×20=4000 patches, 2×2 spatial merge라면 1000 visual tokens의 예가 된다. 실제 시간 샘플 정책은 모델별로 다르다.

프레임 sampling이 너무 성기면 순간적인 이벤트를 누락한다. 시간 좌표는 프레임 순서와 실제 시간 간격을 구분해야 한다. 영상에 소리가 있다고 해서 VLM이 자동으로 오디오 modality도 처리하는 것은 아니다.

---

# 9. 연산량과 GPU 메모리: 직접 유도

이 장은 일반적인 dense ViT와 full attention, 2층 MLP, multiply-add=2 FLOPs를 가정한다. bias, normalization, activation, softmax 등의 부가 연산은 제외하고 주요 GEMM FLOPs만 센다.

## 9.1 ViT FLOPs

행렬 [m,k]×[k,n]의 원소는 k번의 곱과 약 k번의 덧셈이 필요하므로 약 2mkn FLOPs.

| 한 layer | 유도 | FLOPs |
|---|---|---:|
| Q,K,V | 3×2ND² | 6ND² |
| QKᵀ | heads×2N²d | 2N²D |
| AV | heads×2N²d | 2N²D |
| output projection | 2ND² | 2ND² |
| MLP D→rD→D | 2NDrD+2NrDD | 4rND² |


```math
F_{layer}=(8+4r)ND^2+4N^2D
```


r=4, L layers이면 $F\approx L(24ND^2+4N^2D)$. Patch embedding 비용은 별도로 약 2N(P²C)D. Gated MLP는 projection이 세 개이므로 같은 intermediate dim F에서 약 6NDF. Window attention이면 해당 layer의 N²를 window별 n_w²의 합으로 대체한다.

예제: D=1024,L=24,P=14,N=6400,r=4.
- projection+MLP = 24×24×6400×1024² ≈ 3.865 TFLOPs
- attention matrix products = 24×4×6400²×1024 ≈ 4.027 TFLOPs
- 합 ≈ 7.892 TFLOPs / image (patch embed 및 기타 제외)

두 항이 같아지는 N은 (2+r)D, r=4이면 6D. 해상도 증가에 대해 linear 항은 4배, quadratic 항은 16배. 전체는 두 항의 비중에 따라 결정된다. TFLOPs(연산량)와 TFLOP/s(처리율)를 혼용하지 않는다.

## 9.2 Activation과 FlashAttention

일반 attention score를 명시적으로 만들면 h×N×N개 원소. N=6400,h=16,BF16이면 16×6400²×2=1,310,720,000 bytes≈1.22 GiB (한 layer, score tensor만). FlashAttention은 tiled online softmax로 전체 score 행렬의 HBM materialization을 피한다. exact dense attention의 주된 quadratic arithmetic 자체를 제거하는 것은 아니다.

추론에서는 학습처럼 모든 layer activation을 backward를 위해 저장하지 않지만, batching, workspace, CUDA graph, dtype, allocator, intermediate buffer 등에 따라 peak memory가 달라진다. Weight memory는 dense param 수×bytes로 근사하며 quantization scale/metadata 및 replica를 별도로 고려한다.

## 9.3 Visual tokens가 LLM에 미치는 비용

Text S, visual M, 총 prompt T=S+M이라고 하자. insertion 아키텍처의 causal attention pair 수는 T(T+1)/2. 추가 pair 수는


```math
\Delta pairs=SM+M(M+1)/2
```


QK와 AV의 주요 추가 FLOPs는 full causal attention이 실제 삼각 영역만 수행한다고 가정할 때 한 layer당 약 $4D\Delta pairs$. QKV/MLP 비용은 추가 M에 대해 대체로 선형이다. GQA의 Q/K/V projection 비용은 head 수에 맞춰 수정한다. Decode에서도 새 query가 추가 visual K,V를 참조하므로 이미지 비용은 encoder에서 끝나지 않는다. 다만 sliding window, MLA, hybrid attention 등은 별도 모델링한다.

## 9.4 KV Cache

일반 GQA의 layer L, KV heads Hkv, head dim d, dtype bytes b, visual token M에 대해


```math
\Delta KV=2LMH_{kv}db
```


예제 M=1600,L=64,Hkv=8,d=128,b=2 → 419,430,400 bytes = 400 MiB. 이는 전체 모델 논리 크기이며 GPU당 메모리가 아니다. TP로 KV heads를 균등하게 나눌 수 있다면 TP 수로 나뉘나, head 복제와 cache block 정렬 때문에 달라진다. MLA는 latent cache, hybrid는 각 layer별 cache spec으로 계산한다. encoder output cache와 LLM KV cache는 서로 다른 저장물이다.

## 9.5 Roofline과 실측

이론적 lower bound는 max(F/P_peak, bytes/BW_peak)로 근사할 수 있다. Arithmetic intensity=F/bytes(FLOP/byte). 실제 latency는 이용률, kernel launch, communication, memory locality, queueing 등을 포함하므로 peak FLOP/s로 나눈 값을 실측이라고 말하면 안 된다. 작은 요청은 kernel/host overhead가 지배할 수 있다.

---

# 10. vLLM 멀티모달 서빙

```mermaid
flowchart TD
 R["HTTP request / image bytes"] --> P["Decode / resize / processor"]
 P --> E["Vision encoder + merger"]
 E --> F["Visual embeddings"]
 F --> L["LLM prefill"]
 L --> K["KV cache"]
 K --> D["Decode"]
 D --> S["Streaming output"]
```

## 10.1 병목을 분리하는 관측

TTFT를 개념적으로 queue + network + preprocess + encoder + prefill + first-token/sampling + stream overhead로 나눈다. overlap이 존재할 수 있으므로 단순 합은 직렬 모델에 한정된다. ITL은 decode 구간의 token 간 latency, E2E는 전체 요청 시간. GPU utilization만 보지 말고 CPU preprocessing, 이미지 bytes/해상도, patches, visual tokens, encoder time, KV occupancy, cache hit, queue depth, text input/output tokens를 함께 본다.

이미지 장수 제한은 해상도와 visual token 수의 제한과 다르다. 대화 이력에 같은 이미지가 누적되면 request payload가 커질 수 있다. 동일 이미지를 재사용할 때 cache가 있어도 전송 또는 processor overhead가 남을 수 있다.

## 10.2 캐시 세 종류

| 캐시 | 저장 대상 | 절약하는 일 |
|---|---|---|
| Multimodal processor cache | 전처리 결과 | 이미지 decode/resize 등 CPU 측 중복 처리(범위는 구현에 따라 다름) |
| Encoder cache | vision encoder feature | 인코더 재계산 |
| LLM prefix/KV cache | 동일한 prefix의 KV 블록 | LLM prefill 재계산 |

동일 이미지라도 processor 설정, crop, 해상도, 모델 revision, 입력 위치/앞선 prefix가 다르면 cache hit 조건이 달라질 수 있다. encoder cache의 수명과 재사용 범위는 엔진 구현마다 다르다. KV가 hit한다고 모든 시각 처리 비용이 사라진다고 가정하지 않는다.

## 10.3 EPD disaggregation

```mermaid
flowchart LR
 R["Router"] --> E["Encoder pool"]
 E -->|"Visual features"| P["Prefill pool"]
 P -->|"KV cache"| D["Decode pool"]
 D --> C["Client"]
```

Encoder와 LLM을 분리(E+PD), 또는 E/P/D 모두 분리할 수 있다. [vLLM Disaggregated Encoder](https://docs.vllm.ai/en/latest/features/disagg_encoder/), [Disaggregated Prefill](https://docs.vllm.ai/en/latest/features/disagg_prefill/), [Engine Arguments](https://docs.vllm.ai/en/latest/configuration/engine_args/).

M=1600, Dl=4096, BF16 projected features 하나를 전송한다고 가정하면 1600×4096×2=13,107,200 bytes=12.5 MiB. 앞 예제의 KV는 400 MiB. 다만 실제 encoder connector가 보내는 데이터가 projected feature인지, DeepStack 추가 특징/metadata를 포함하는지, TP replication 여부를 확인해야 한다.

대역폭 B가 bytes/s라면 순수 전송 하한은 bytes/B. 실제 transfer에는 serialization, host/device staging, queue, synchronization이 추가된다. EPD가 유리한 경우: 이미지-heavy workload에서 encoder가 text decode의 latency를 교란하고 stage별 자원 요구량과 batch size가 달라 독립 scaling이 이득일 때. 불리한 경우: 저부하, 작은 이미지, cache hit가 많은 환경, 전송 overhead가 큰 경우. 분리 자체가 성능을 보장하지 않는다.

Stage별 처리율을 μE, μP, μD라고 할 때 요청당 작업량과 workload mix가 동일하게 정규화되면 pipeline capacity는 느린 stage에 제한된다. 요청당 encoder patches와 decode output length가 다르므로 raw tokens/s를 바로 비교하지 말고 workload mix 기반 goodput(모든 SLO를 만족한 요청/초)을 측정한다.

---

# 11. 기술교류회에서 전달할 흐름과 검증

발표 시간은 미정이므로 60분을 예시로 사용한다.

| 시간 | 내용 | 데모 |
|---|---|---|
| 0~10분 | 픽셀/특징/학습 | 3×3 경계 검출 |
| 10~22분 | Patch, attention, position | patch embedding 수치/shape |
| 22~33분 | CLIP, projector, 생성 loss | similarity matrix |
| 33~45분 | OCR, 문서, 해상도 | E/F, 무작위 문자열, 문서 축소 |
| 45~55분 | 비용, vLLM, EPD | FLOPs/KV 계산 |
| 55~60분 | 한계 및 토론 | 실험 결과 해석 |

**실험 원칙:** 같은 모델 revision, processor, sampling, prompt, output cap, warmup, 요청률을 통제한다. 해상도 변경 실험에서는 원본 파일의 압축률과 최종 processor 크기를 별도로 기록한다. 각 조건 여러 번 반복하고 median, p95를 집계한다. 실측하지 않은 수치는 예상 결과로 표시한다. [실습 및 재현 가이드](LABS.md).

## 최종 자기 점검 (정답을 본문에서 유도)

1. RGB 배열과 파일 bytes는 어떻게 다른가?
2. 3×3 경계 kernel에서 균일 영역의 출력이 왜 0인가?
3. gradient가 의미를 학습시키는 과정은 무엇인가?
4. 448×448 RGB에서 16×16 patch의 개수와 입력 차원은?
5. 위치 인코딩이 없을 때 attention의 성질은?
6. CLIP loss에서 temperature의 역할은?
7. Projector의 shape를 맞추는 것만으로 의미를 전달할 수 없는 이유는?
8. 외부 OCR이 없는 VLM이 문자를 읽는 방법은?
9. 자연 이미지 분류에 좋은 불변성이 OCR에 위험한 이유는?
10. Dynamic resolution과 merger의 비용/정확도 tradeoff는?
11. 1600 visual tokens의 GQA KV 메모리를 계산할 수 있는가?
12. EPD가 decode ITL을 개선할 수도 악화시킬 수도 있는 이유는?

## 참고문헌과 읽는 순서

핵심 원전: [ViT](https://arxiv.org/abs/2010.11929) → [CLIP](https://arxiv.org/abs/2103.00020) → [SigLIP](https://arxiv.org/abs/2303.15343) → [LLaVA](https://arxiv.org/abs/2304.08485) → [TrOCR](https://arxiv.org/abs/2109.10282) / [Donut](https://arxiv.org/abs/2111.15664) → [Qwen2.5-VL](https://arxiv.org/abs/2502.13923) → [Qwen3-VL](https://arxiv.org/abs/2511.21631) → [DeepSeek-OCR](https://arxiv.org/abs/2510.18234). 추가 배경: [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [RoFormer](https://arxiv.org/abs/2104.09864), [FlashAttention](https://arxiv.org/abs/2205.14135).

**범위 및 한계:** 공개 원전 및 vLLM 문서에 기반한 개념 교재다. 수식은 명시된 일반화 가정에서 유도했다. 체크포인트별 실제 layer/config, processor 동작, GPU profiling, 최신 엔진 버전 호환성은 별도 확인이 필요하다. 본문은 공개 저장소에 적합하도록 사내 모델명, 주소, 운영 통계 및 환경 정보를 제외했다.
