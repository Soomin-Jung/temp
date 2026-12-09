# 03 · LM Head와 언어 혼입 보정

> **Qwen4 Inference Engineering · 제3판**  
> [학습 지도](../README.md) · [근거 및 검증 범위](06-reference.md)

## 8. LM head 및 multilingual LoRA 병합

### 8.1 LM head는 무엇인가

최종 normalized hidden h∈R^2048, W_out∈R^(248320×2048), z=W_out h. 각 vocabulary token별 logit 1개를 얻는다. weight 508,559,360개, BF16 payload 1,017,118,720 bytes≈0.947 GiB. 전체 logits 계산은 약 1.017 GFLOPs/위치. 입력 embedding과 shape는 같지만 tie_word_embeddings=false이므로 별개 tensor다. 일반 생성에서 prefill의 모든 위치에 LM head를 적용할 필요가 없고 마지막 위치만 필요할 수 있다; prompt logprobs를 요청하면 비용이 커진다. decode는 보통 각 예측 위치마다 수행한다.

LM head는 hidden representation을 언어 토큰 점수로 변환하는 마지막 learned projection. LM head만 바꿔도 같은 h에 대한 분포가 달라진다. 단, 그 결과 샘플링한 token이 다음 forward에 입력되므로 이후 hidden state도 간접적으로 바뀐다.

### 8.2 LoRA 수학

원본 W[V,d], A[r,d], B[V,r], scale s=alpha/r (일반 LoRA). ΔW=sBA, W'=W+ΔW. 동일 입력에 대해 z'=Wh+sB(Ah). low-rank factorization rank(ΔW)≤r. 37 rank라면 A+B=(2048+248320)×37=9,263,616 values, BF16≈17.67 MiB. 37개의 detector로 얻은 값을 vocabulary 공간으로 투영한다. 전체 원본을 없애고 BA로 교체하는 것이 아니라 원본에 delta를 더하고 **결과 weight로 checkpoint를 교체**한다.

LPFchan 공개 adapter [6]의 설명: 모델 hidden activations로 ridge regression 언어 detector를 구하고 language-specific token penalty를 결합하는 training-free 방식(gradient descent fine-tune을 하지 않는다는 뜻이지 데이터/추정이 필요 없다는 뜻은 아님). 2026-12-09 조회 README는 v3.2 rank37 alpha37이다. 사용한 adapter revision은 별도 확인이 필요하다.

Hidden sample X[N,d], language labels Y[N,r]. Ridge 목적 ||XA^T-Y||_F²+λ||A||_F². 정상방정식 A^T=(X^T X+λI)^(-1)X^T Y (실제로 inverse 대신 solve 사용). Ah는 language detector response, B의 각 column은 특정 detector가 활성일 때 token별 logit correction. 한국어 hidden에서 불필요한 한자 token의 logit을 낮추는 방식이다. detector가 hard classification일 필요는 없다. 점수 변화 δ=-2이면 나머지 logits가 동일할 때 상대 odds는 exp(-2)≈0.135배. 언어 모델의 내부 지식 자체를 지우는 것과 다르다. detector가 틀린 영역, multilingual translation, 한자 고유명사, tool JSON, code, bilingual text에서 회귀 가능하다. 저자의 benchmark 주장은 독립 검증 필요.

### 8.2a Ridge Regression을 왜 언어 탐지에 쓰는가?

Hidden state의 2048개 값에서 바로 '한국어'라는 이름이 출력되지는 않는다. 대신 언어에 따라 다른 hidden 분포가 생길 수 있고, 그 분포를 분리하는 선형 방향을 찾아볼 수 있다. 이것을 선형 탐침(linear probe)이라고 부른다. 예를 들어 한국어 hidden은 (2,0), 영어 hidden은 (0,2) 근처에 모인다는 교육용 가정 아래, $a=(1,-1)^\top$이면 점수 $a^\top h$의 부호가 두 언어를 구분한다. 실제 detector는 이런 2차원 가정을 하지 않으며 실제 activation으로 추정한다.

$N$개 hidden을 행으로 쌓은 $X\in\mathbb R^{N\times d}$와 목표 label $y\in\mathbb R^N$를 준비한다. 선형 예측 $Xa$가 y에 가까워지게 한다. 단순 least squares는 $\|Xa-y\|_2^2$를 최소화하지만, 특징이 서로 비슷하거나 샘플이 부족하면 $a$의 값이 불안정해질 수 있다. Ridge는 큰 weight를 벌점으로 추가한다.

$J(a)=\|Xa-y\|_2^2+\lambda\|a\|_2^2.$

1. 제곱항을 펼치면 $a^\top X^\top Xa-2a^\top X^\top y+y^\top y+\lambda a^\top a$.
2. $a$로 미분하면 $2X^\top Xa-2X^\top y+2\lambda a$.
3. 미분값이 0인 최소점에서 $(X^\top X+\lambda I)a=X^\top y$.
4. $\lambda>0$이라면 행렬이 양의 정부호이므로 유일한 해가 있다. 실제 코드는 역행렬을 직접 만들기보다 선형방정식 solver를 사용한다.
5. 여러 언어 detector를 행으로 모으면 $A[r,d]$. $Ah[r]$는 입력 hidden에 대한 detector별 점수다.

예: $X=I_2$, $y=(1,-1)^\top$, $\lambda=1$이면 $a=(0.5,-0.5)^\top$. L2 penalty가 없다면 $(1,-1)^\top$이다. Ridge가 weight의 크기를 줄이는 의미를 직접 볼 수 있다.

### 8.2b 왜 low-rank correction이 output head 하나로 합쳐지는가?

원본 vocabulary head는 $z_i=w_i^\top h$. detector j의 점수가 $a_j^\top h$이고, 토큰 i에 대한 detector j의 correction coefficient가 $B_{ij}$이면

$\Delta z_i=s\sum_{j=1}^{r}B_{ij}(a_j^\top h) = \left(s\sum_{j=1}^{r}B_{ij}a_j\right)^\top h.$

괄호를 원래 행 $w_i$에 더해 새 행으로 만들 수 있다. 모든 vocabulary row에 대해 같은 계산을 모으면 $W'=W+sBA$. 이 과정에서 사용자의 요청마다 $A$와 $B$를 따로 실행할 필요가 없어지는 이유다.

단, 이 식은 **선형 adapter와 고정 scale**에 대한 동치이다. Detector 점수에 별도의 비선형 threshold, 요청별 조건 분기, 동적 scale을 적용한다면 단일 정적 행렬로 일반적으로 합칠 수 없다. 해당 adapter의 실제 tensor와 revision은 사용 전 확인한다.

### 8.3 병합 검증 및 운영

```python
# PEFT A/B orientation, alpha and actual checkpoint revision 검증 후 적용.
# 아래는 비양자화 weight의 수학적 핵심; 전체 모델 저장 스크립트가 아님.
import torch
assert W.shape == (248320, 2048)
assert A.shape[1] == W.shape[1] and B.shape == (W.shape[0], A.shape[0])
scale = alpha / A.shape[0]
with torch.no_grad():
    expected = W.float() + scale * (B.float() @ A.float())
    merged = expected.to(W.dtype)
    h = torch.randn(W.shape[1], dtype=torch.float32, device=W.device)
    live = W.float() @ h + scale * B.float() @ (A.float() @ h)
    torch.testing.assert_close(expected @ h, live, rtol=2e-3, atol=2e-3)
```

실제 checkpoint에서 safetensors index의 weight_map으로 정확한 lm_head key와 shard를 찾아 target tensor만 변경. 임시 파일에 저장 후 원자적 rename, 원본 revision/hash/adapter hash/scale 기록, 나머지 tensors의 shape/dtype/내용 일치 확인. shard 전체 파일 hash는 tensor 하나가 바뀌어도 달라진다. 저장한 shard 파일 개수만으로 올바른 merge임을 증명할 수 없다. GGUF의 output.weight와 HF의 lm_head.weight는 tensor orientation 및 dtype/format이 다를 수 있어 변환 규칙이 필요하다. FP8/FP4 quantized head는 dequant→FP32 merge→requant 및 scale 갱신이 필요할 수 있다. MTP가 동일 lm_head를 공유하는지 별도 head인지 소스에서 확인한다.

병합은 endpoint 호출마다 동적으로 적용하지 않고 배포 모델 전체에 적용된다. runtime LoRA는 A/B 연산 추가 및 adapter routing을 필요로 하고 여러 adapter에 적합하다. 정적 병합은 원본 head와 동일한 shape로 계산해 추가 low-rank GEMM이 없다. vLLM에서 실제 lm_head runtime LoRA 지원 범위는 해당 버전 확인. 품질 비교: ko/en/zh/ja 번역, 코드, 장문 reasoning, tool call, JSON schema, perplexity, logits KL, mixed-script rate, 동일 seed와 sampling config의 paired eval. 실패 시 원본 checkpoint 롤백. 서로 다른 weight revision의 P/D 및 prefix cache namespace를 섞지 않는다.

---

## Logit이 어떻게 실제 출력 확률을 바꾸는가?

원본 logits $z=[2,1,0]$에서 첫 번째 토큰에만 -2 penalty를 넣으면 $z'=[0,1,0]$. Softmax 확률은 다음처럼 변한다.

| 후보 | 원본 logit | 보정 logit | 원본 확률 | 보정 확률 |
|---|---:|---:|---:|---:|
| A | 2 | 0 | 0.6652 | 0.2119 |
| B | 1 | 1 | 0.2447 | 0.5761 |
| C | 0 | 0 | 0.0900 | 0.2119 |

일반적으로 후보 i/j의 odds ratio 변화는 $\exp((\Delta z_i-\Delta z_j)/\tau)$. 온도 1에서 -4.8 penalty는 상대 odds 약 0.00823배, 온도 0.5에서는 약 0.0000677배다. 이것은 선택 확률 자체의 고정 배율이 아니다. 정규화와 다른 후보 변화에 의존한다.

```mermaid
flowchart LR
 H["Final hidden h [2048]"] --> W["Original W [248320,2048]"]
 H --> A["A [37,2048]"]
 A --> L["Detector signals [37]"]
 L --> B["B [248320,37]"]
 W --> Z["Original logits"]
 B --> D["Logit correction"]
 Z --> M["Sum and sample"]
 D --> M
```

## 병합의 동치성: 2×3 toy matrix

$$W=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix},\quad A=\begin{bmatrix}1&-1\end{bmatrix},\quad B=\begin{bmatrix}0\\-2\\1\end{bmatrix},\quad h=\begin{bmatrix}3\\1\end{bmatrix}$$

$Ah=2$, $BAh=[0,-4,2]^\top$, $Wh=[3,1,4]^\top$, 따라서 $z'=[3,-3,6]^\top$. 직접 $W'=W+BA$를 만든 뒤 $W'h$를 계산해도 같은 값이 나온다. 유한 정밀도에서는 rounding 차이가 있을 수 있다.

### 반드시 검증할 네 가지

| 검증 층위 | 방법 | 통과 기준 |
|---|---|---|
| 구조 | 원본과 병합 후 tensor key, shape, dtype 비교 | 의도하지 않은 tensor 변경 없음 |
| 수치 | random hidden 및 실제 hidden에서 live adapter vs merged logits | dtype에 적합한 오차 범위 |
| 행동 | 언어 혼입, 번역, 코드, JSON/tool calls, reasoning paired eval | 원하는 개선 및 수용 가능한 회귀 |
| 운영 | draft/target head, model revision 및 prefix namespace | 동일 배포 상태에서 재현 가능 |

LPFchan 모델 카드의 공유 output head 설명은 해당 GGUF/llama.cpp 구성에 대한 근거다. HF/vLLM의 MTP head sharing을 그대로 추정하지 않는다. 실제 adapter revision과 병합 스크립트 확인 전에는 사용자의 병합 성공 여부를 확정하지 않는다.

> [!IMPORTANT]
> 병합은 글로벌 출력 정책 변경이다. 특정 요청에만 동작하는 runtime LoRA와 다르며, logit 보정과 context 오염 또는 engine correctness 문제를 동일한 현상으로 취급하면 안 된다.
