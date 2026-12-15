# 02. Transformer를 하나의 수학적 프로그램으로 읽기

[목차](README.md) · [Attention 상세 교재](../attention/README.md) · [활성화 함수](../core-forge/math/02-activations.md)

## 1. 원형과 현대 decoder

2017 Transformer는 encoder-decoder 구조다. GPT-style decoder-only LM은 causal self-attention을 중심으로 next-token distribution을 학습한다. BERT는 bidirectional masked LM, T5는 encoder-decoder text-to-text다. 목적함수와 mask가 다르므로 같은 Transformer라도 동일한 사용법은 아니다.

~~~mermaid
flowchart TD
    X["Token IDs: B x T"] --> E["Embedding: B x T x D"]
    E --> N["RMSNorm"]
    N --> Q["Q K V projections + position"]
    Q --> A["Causal Attention"]
    E --> R["Residual Add"]
    A --> R
    R --> N2["RMSNorm"]
    N2 --> F["SwiGLU FFN"]
    R --> R2["Residual Add"]
    F --> R2
    R2 --> L["Repeat layers"]
    L --> H["Final norm / LM head"]
    H --> P["Vocabulary logits"]
~~~

pre-norm example. 실제 모델마다 bias, normalization 위치, residual, position 방식이 다르다.

## 2. Attention: 내적에서 정보 혼합까지

X:[T,D], Q:[T,Hq,d], K,V:[T,Hkv,d]. MHA는 Hq=Hkv, GQA는 여러 query head가 하나의 KV head를 공유한다. head 하나에서 score [T,T], softmax row별, weighted sum [T,d].

~~~math
A=\mathrm{softmax}\left(\frac{QK^T}{\sqrt d}+M\right)V
~~~

causal mask M_ij는 j≤i에서 0, 나머지 −∞. 예를 들어 세 token이면 첫 token은 자신만, 둘째는 두 token, 셋째는 세 token을 참조한다. 모든 query가 모든 key를 쓰는 dense prefill의 유효 pair는 T(T+1)/2. 구현은 실제 삼각형보다 더 많은 연산을 수행할 수 있다.

attention weight는 입력에 따라 달라지는 정보 혼합 계수다. 모든 head가 각각 명확한 문법적 기능을 수행하거나 attention weight가 모델의 설명이라고 가정하지 않는다.

## 3. RoPE, Norm, FFN의 역할

RoPE: query와 key의 성분 쌍을 위치별 각도로 회전한다. 회전행렬의 직교성으로 상대 위치 차이가 dot score에 반영된다. [수학 유도](../core-forge/math/03-linear-algebra.md). 위치 표현을 적용하지 않는 현대 모델도 있으며 context 연장은 훈련과 평가가 필요하다.

RMSNorm은 feature RMS를 기준으로 scale을 조절하고 mean을 빼지 않는다. residual은 입력을 더하는 직접 경로를 유지한다. pre-norm 구조에서 Jacobian에 identity term이 생기나 안정적인 학습을 보장하는 정리는 아니다.

SwiGLU FFN: Attention이 token 간 정보를 섞는 것과 달리 token별 hidden feature를 변환한다.

~~~math
Y=(\mathrm{SiLU}(XW_g)\odot XW_u)W_d
~~~

세 weight 행렬의 shape는 [D,F],[D,F],[F,D]. parameter 3DF, T tokens의 GEMM FLOPs 약 6TDF. FFN width를 늘리면 표현 capacity와 비용이 모두 늘어난다.

## 4. 완전한 toy layer의 shape와 파라미터

D=1024, Hq=16,Hkv=4,d=64,F=2816, bias 제외.
- Q [1024,1024], K/V 각각 [1024,256], O [1024,1024].
- attention weight 합 2,621,440.
- SwiGLU weight 합 8,650,752.
- layer 전체 주요 weight 11,272,192. norm scale 등 제외.
- L=24이면 약 270.53M weight. embedding V=32000이면 32.768M 추가, tied LM head 가정.
- KV BF16 per token 전체 모델: 2×24×4×64×2=24,576 bytes=24 KiB.

이 수치는 가상 모델이며 실제 checkpoint와 관계없다. Q/K/V head dim이 서로 다르거나 MLA/hybrid이면 모델별 계산을 적용한다.

## 5. 한 token이 생성될 때

Prefill에서 모든 prompt 위치를 처리하고 KV를 저장한다. 마지막 위치의 logits를 sampling하여 첫 output token을 얻는다. 이어지는 decode에서 새 token을 넣고 과거 KV를 재사용한다. KV cache는 weight를 저장하는 것이 아니고, 일반 full causal attention에서는 과거 token의 K,V projection을 보존하는 것이다.

[직접 구현 실습](06-labs.md)에서 causal mask와 shape를 확인한다.
