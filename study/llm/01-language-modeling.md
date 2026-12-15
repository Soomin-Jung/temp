# 01. 언어 모델의 수학: 문장에서 확률까지

[목차](README.md) · [수학 교재](../core-forge/math/README.md)

## 1. 조건부 확률과 chain rule

문장 x=(x1,...,xT)의 joint probability는 확률의 곱 규칙을 반복해 정확하게 분해할 수 있다.

~~~math
p(x_1,\ldots,x_T)=\prod_{t=1}^T p(x_t\mid x_{<t})
~~~

이것은 Markov 가정이 아니다. 전체 과거를 조건으로 쓰는 항등식이다. n-gram은 조건을 최근 n−1개 token으로 제한하는 근사다. bigram에서 P(B|A)=count(A,B)/count(A). A 다음 B가 3번, C가 1번이면 각각 .75, .25. 본 적 없는 조합의 확률이 0이면 문장 likelihood가 0이 되므로 smoothing/backoff를 고려한다.

## 2. 신경망은 왜 일반화할 수 있는가?

빈도표에서 단어는 독립적인 symbol이다. Bengio의 neural probabilistic LM은 word embedding과 조건부 확률 함수를 함께 학습한다. 비슷한 표현의 단어가 유사한 문맥 분포를 갖도록 일반화할 가능성이 생긴다. 다만 벡터 근접이 항상 사실/의미 동일성을 뜻하지 않는다.

Word2vec의 skip-gram은 중심 단어에서 주변 단어를 예측한다. negative sampling의 대표 목적은 positive pair의 dot score를 높이고 negative sample의 score를 낮춘다. 이것은 causal next-token LM과 동일한 objective가 아니다.

## 3. Tokenization과 정보 단위

문자열은 Unicode code point, UTF-8 bytes, grapheme cluster, subword token으로 서로 다르게 표현된다. token ID는 범주 식별자이지 의미나 크기가 아니다.

BPE toy corpus: aa ab aa. 인접 pair 빈도에서 aa가 가장 많다면 병합 규칙 aa→새 token을 만든다. 실제 tokenizer는 pre-tokenization, special tokens, byte handling, merge rank를 사용한다. SentencePiece는 raw text에서 tokenization 모델을 학습하는 구현이며 BPE와 unigram을 지원한다. [SentencePiece](https://arxiv.org/abs/1808.06226).

Tokenizer가 다르면 같은 문자열의 T가 달라져 FLOPs와 KV, TPS 비교도 달라진다. 모델 변경 시 token 단위 TPS뿐 아니라 동일 workload의 시간과 chars/s도 검토한다.

## 4. Embedding과 출력 분포

Vocabulary size V, hidden dimension D, embedding W_E:[V,D]. token ID i로 W_E의 i번째 row를 가져온다. one-hot 행렬 [T,V]와 W_E를 곱하는 것과 수학적으로 같지만 실제는 lookup. LM head는 h:[T,D]를 logits:[T,V]로 변환한다. weight tying은 embedding transpose를 출력 weight로 재사용할 수 있다.

~~~math
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
~~~

z=[2,1,0]이면 p≈[.665,.245,.090]. 정답이 두 번째 token이면 loss≈1.408. next-token objective의 평균 CE:

~~~math
L=-\frac{1}{T}\sum_t\log p_\theta(x_t\mid x_{<t})
~~~

perplexity=exp(L), natural log 기준. tokenizer와 평가 데이터가 다른 perplexity를 직접 비교하지 않는다. shift된 labels와 causal mask가 핵심이며 padding 및 instruction prompt를 loss에서 제외할 수 있다.

## 5. 왜 같은 loss로 여러 능력이 생길 수 있는가?

데이터에 문법, 세계에 대한 설명, 코드, 문제 해결 과정이 함께 존재한다. 다음 token을 예측하기 위해 이러한 구조를 표현하는 것이 유용할 수 있다. CE 자체가 사실성, 인간 의도, 인과 추론을 직접 보장하지는 않는다. 데이터 분포, model capacity, optimization과 post-training이 행동을 좌우한다.

## 6. 수치 예제와 그래프

![CE and perplexity](assets/probability.svg)

정답 확률이 0.1→0.9이면 CE가 2.303→0.105. loss가 평균 2.0에서 1.5로 감소하면 perplexity는 7.39→4.48. 이를 정확도 39% 개선으로 해석하면 안 된다.

## 7. RNN과 LSTM

~~~math
h_t=\tanh(W_xx_t+W_hh_{t-1}+b)
~~~

state는 고정 dimension에 history를 압축한다. gradient에는 반복 Jacobian의 곱이 나타난다. LSTM의 cell:

~~~math
c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t,\qquad h_t=o_t\odot\tanh(c_t)
~~~

forget/input/output gate는 sigmoid, candidate는 tanh 등을 사용한다. additive path가 gradient 전달에 도움을 줄 수 있다. 현대 GDN/KDA의 state update와 같지는 않지만 **선택적으로 기억을 유지/수정한다**는 공통 질문이 있다.

다음: [Transformer 해부](02-transformer.md).
