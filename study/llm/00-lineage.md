# 00. 언어 모델의 발전 계보

[목차](README.md) · [다음: 언어 모델의 수학](01-language-modeling.md)

## 1. 본질은 확률이다

언어 모델은 텍스트의 joint probability 또는 조건부 확률을 모델링한다. 과거에는 제한된 길이의 문맥에 대한 빈도표, 현대에는 학습된 신경망으로 조건부 분포를 표현한다. 발전을 모델 크기의 증가만으로 이해하면 왜 새로운 구조가 필요한지 놓친다.

## 2. 역사적 이정표

| 연도(대표 최초 공개 기준) | 원전 | 해결 문제 / 한계 |
|---|---|---|
| 1948 | [Shannon, A Mathematical Theory of Communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x) | 정보량과 확률, 언어의 통계적 구조 |
| 1957 | [Firth, A Synopsis of Linguistic Theory](https://archive.org/details/studiesinlinguis0000firt) | 문맥과 단어 의미의 관계에 대한 언어학적 관점 |
| 1986 | [Rumelhart et al., back-propagating errors](https://doi.org/10.1038/323533a0) | 다층 신경망의 표현 학습을 대중화 |
| 1997 | [LSTM](https://doi.org/10.1162/neco.1997.9.8.1735) | 반복 신경망의 장기 gradient 전달 |
| 2003 | [Bengio et al., Neural Probabilistic LM](https://www.jmlr.org/papers/v3/bengio03a.html) | 단어를 분산 벡터로 학습하여 희소한 n-gram을 일반화 |
| 2010 | [RNN Language Model](https://www.isca-archive.org/interspeech_2010/mikolov10_interspeech.html) | 고정 길이 문맥 대신 recurrent state |
| 2013 | [word2vec](https://arxiv.org/abs/1301.3781) | 효율적인 단어 표현 학습 |
| 2014 | [Seq2Seq](https://arxiv.org/abs/1409.3215), [GRU encoder-decoder](https://arxiv.org/abs/1406.1078) | 가변 길이 시퀀스를 다른 시퀀스로 변환 |
| 2014 | [Bahdanau Attention](https://arxiv.org/abs/1409.0473) | 단일 고정 context vector의 bottleneck 완화 |
| 2015 | [ResNet](https://arxiv.org/abs/1512.03385) | 깊은 신경망의 최적화 |
| 2016 | [LayerNorm](https://arxiv.org/abs/1607.06450), [BPE for NMT](https://arxiv.org/abs/1508.07909) (BPE preprint 2015) | normalization과 subword vocabulary |
| 2017 | [Transformer](https://arxiv.org/abs/1706.03762) | recurrence 없이 attention으로 병렬 학습 |
| 2017 | [Sparse MoE](https://arxiv.org/abs/1701.06538) | parameter capacity와 per-example compute의 분리 |
| 2018 | [GPT-1](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf), [BERT](https://arxiv.org/abs/1810.04805) | 사전학습 후 전이, causal vs masked objective |
| 2019 | [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), [T5](https://arxiv.org/abs/1910.10683) | 생성적 zero-shot, text-to-text 통합 |
| 2019 | [MQA](https://arxiv.org/abs/1911.02150), [RMSNorm](https://arxiv.org/abs/1910.07467) | decode KV traffic, normalization 비용 |
| 2020 | [GPT-3](https://arxiv.org/abs/2005.14165), [Scaling Laws](https://arxiv.org/abs/2001.08361) | in-context learning과 compute scaling |
| 2020 | [GLU Variants](https://arxiv.org/abs/2002.05202), [Linear Attention](https://arxiv.org/abs/2006.16236) | gated FFN과 recurrent attention formulation |
| 2021 | [RoFormer](https://arxiv.org/abs/2104.09864), [Switch Transformer](https://arxiv.org/abs/2101.03961) | 회전 위치 표현과 sparse routing |
| 2021 | [LoRA](https://arxiv.org/abs/2106.09685), [FLAN](https://arxiv.org/abs/2109.01652) | 저랭크 adaptation, instruction tuning |
| 2022 | [Chinchilla](https://arxiv.org/abs/2203.15556), [InstructGPT](https://arxiv.org/abs/2203.02155) | compute-optimal pretraining, human preference |
| 2022 | [CoT](https://arxiv.org/abs/2201.11903), [ReAct](https://arxiv.org/abs/2210.03629) | 중간 추론 표현, 행동과 관찰 |
| 2022 | [FlashAttention](https://arxiv.org/abs/2205.14135), [Speculative Decoding](https://arxiv.org/abs/2211.17192) | HBM IO 및 autoregressive latency |
| 2023 | [LLaMA](https://arxiv.org/abs/2302.13971), [GQA](https://arxiv.org/abs/2305.13245) | 현대 decoder 조합, KV heads 절감 |
| 2023 | [PagedAttention](https://arxiv.org/abs/2309.06180), [DPO](https://arxiv.org/abs/2305.18290) | KV 메모리 관리, preference objective |
| 2023 | [Mamba](https://arxiv.org/abs/2312.00752), [Mixtral](https://arxiv.org/abs/2401.04088) (보고서 2024) | selective SSM, sparse expert 모델 |
| 2024 | [DeepSeek-V2](https://arxiv.org/abs/2405.04434), [DeepSeekMoE](https://arxiv.org/abs/2401.06066) | latent KV와 세분화된 expert |
| 2024 | [Mamba-2](https://arxiv.org/abs/2405.21060), [Gated DeltaNet](https://arxiv.org/abs/2412.06464) | state-space/attention 관계, gated recurrent update |
| 2024 | [DeepSeek-V3](https://arxiv.org/abs/2412.19437), [Multi-token prediction](https://arxiv.org/abs/2404.19737) | 대규모 MoE 학습, 여러 미래 토큰 학습 |
| 2025 | [DeepSeek-R1](https://arxiv.org/abs/2501.12948), [Kimi Linear](https://arxiv.org/abs/2510.26692) | reasoning RL, hybrid linear attention |
| 2026 | [Qwen4](https://github.com/QwenLM/Qwen4), [GLM-5.4](https://z.ai/blog/glm-5.4), [Kimi K3.1](https://huggingface.co/moonshotai/Kimi-K3.1-Pro), [DeepSeek V4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | hybrid state + sparse lookup, depth reuse, cache sharing |

표는 대표 이정표이며 모든 아이디어의 최초 발명자를 주장하지 않는다. 예: MoE는 1991년 [Adaptive Mixtures of Local Experts](https://doi.org/10.1162/neco.1991.3.1.79)까지 거슬러 올라간다. BPE는 원래 데이터 압축 알고리즘으로 1994년 Gage가 설명했다. 2026년 최신 스냅샷은 [별도 문서](notes/2026-12-16-frontier.md).

## 3. 왜 순차 모델에서 attention으로?

RNN은 h_t=f(h_(t-1),x_t)로 과거를 한 상태에 압축한다. 긴 거리를 거쳐 gradient가 전달되고 학습 시 시간축 의존성이 강하다. LSTM은 additive cell state와 gate를 사용한다. Bahdanau attention은 encoder의 여러 state에 직접 접근하여 단일 벡터 bottleneck을 줄인다. Transformer는 recurrence 대신 token-to-token attention을 주요 mixer로 사용한다.

~~~mermaid
flowchart LR
    A["N-gram: finite window"] --> B["Neural embedding"]
    B --> C["RNN: compressed history"]
    C --> D["LSTM: gated memory"]
    D --> E["Seq2Seq + Attention"]
    E --> F["Transformer: explicit token interactions"]
    F --> G["Hybrid: selective state + sparse retrieval"]
~~~

현대 hybrid가 다시 recurrent state를 사용한다고 과거 기술로 후퇴하는 것은 아니다. 행렬 상태, gating, hardware-aware chunk algorithm과 sparse lookup을 결합하여 압축의 이점과 과거 token 직접 조회의 장점을 함께 얻으려 한다.

## 4. 현대 모델은 어떻게 조립되는가?

LLaMA 계열의 대표 decoder recipe: GPT식 causal LM + pre-norm residual + RMSNorm + RoPE + SwiGLU. 이 구성요소들은 동일한 논문에서 최초 제안된 것이 아니다. 각각의 개선을 하나의 trainable block으로 묶은 결과다.

DeepSeek-V3: decoder recipe + MLA + 세분화된 routed/shared experts + MTP + load balancing/FP8 학습 시스템. R1은 그 계열의 base architecture 위에 reasoning post-training을 더한다. R1을 단순히 새로운 attention architecture라고 설명하면 안 된다.

Qwen4: hybrid GDN와 QSA, MoE, gated residual, n-gram embeddings, MTP. Kimi K3.1: KDA와 gated DSA의 hybrid. GLM-5.4: loop를 활용한 computational depth. 각각 history, parameter, layer depth, memory라는 다른 자원 축을 조합한다.

## 5. 연구 논문을 분해하는 공통 프레임

| 축 | 물어볼 질문 |
|---|---|
| Representation | Token, embedding, position, state가 무엇을 보존하는가? |
| Mixing | token-to-token, recurrent state, depth-to-depth 중 무엇을 섞는가? |
| Capacity | 모든 weight를 쓰는가? 선택된 expert나 lookup table을 쓰는가? |
| Training | CE, auxiliary loss, preference, RL 중 무엇이 바뀌었는가? |
| Inference | KV/state, FLOPs, HBM traffic, communication은 어떻게 달라지는가? |
| Evidence | ablation과 baseline이 통제됐는가? checkpoint와 코드가 공개됐는가? |

논문에 나온 기술을 단순히 더한다고 품질이 향상되지는 않는다. 데이터, 초기화, optimizer, loss, kernel, scaling regime이 함께 맞아야 한다. 개념적 연결과 실제 citation lineage, 저자 보고, 재현 결과를 구분한다.
