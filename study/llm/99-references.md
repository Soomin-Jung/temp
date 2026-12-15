# 99. 논문 지도와 용어집

[목차](README.md) · [전체 기술 계보](00-lineage.md)

## 선수 개념별 원전

| 학습 단계 | 대표 원전 | 읽을 부분 |
|---|---|---|
| 확률과 정보 | [Shannon 1948](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x), [Bengio 2003](https://www.jmlr.org/papers/v3/bengio03a.html) | entropy, distributed representation, conditional LM |
| 순차 모델 | [LSTM](https://doi.org/10.1162/neco.1997.9.8.1735), [Bahdanau](https://arxiv.org/abs/1409.0473) | memory gate, alignment |
| Transformer | [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [LLaMA](https://arxiv.org/abs/2302.13971) | block, mask, architecture differences |
| FFN/Norm/Position | [GLU variants](https://arxiv.org/abs/2002.05202), [RMSNorm](https://arxiv.org/abs/1910.07467), [RoFormer](https://arxiv.org/abs/2104.09864) | equations and parameter budget |
| Efficiency | [GQA](https://arxiv.org/abs/2305.13245), [DeepSeek-V2](https://arxiv.org/abs/2405.04434), [Mamba-2](https://arxiv.org/abs/2405.21060), [Gated DeltaNet](https://arxiv.org/abs/2412.06464) | KV, latent state, recurrent update |
| MoE | [Sparse MoE](https://arxiv.org/abs/1701.06538), [Switch](https://arxiv.org/abs/2101.03961), [DeepSeekMoE](https://arxiv.org/abs/2401.06066) | conditional routing, balancing |
| Scaling | [Kaplan](https://arxiv.org/abs/2001.08361), [Chinchilla](https://arxiv.org/abs/2203.15556) | empirical fitting, compute assumptions |
| Alignment | [InstructGPT](https://arxiv.org/abs/2203.02155), [DPO](https://arxiv.org/abs/2305.18290), [DeepSeek-R1](https://arxiv.org/abs/2501.12948) | objective, reward, evaluation |
| Serving | [FlashAttention](https://arxiv.org/abs/2205.14135), [PagedAttention](https://arxiv.org/abs/2309.06180), [DistServe](https://arxiv.org/abs/2401.09670), [Speculative Decoding](https://arxiv.org/abs/2211.17192) | IO, paging, goodput, distribution preservation |

## 용어의 경계

- Parameter: 학습 가능한 weight. Activation: 입력에 따라 생성되는 중간 값. Cache: 재사용을 위해 저장하는 값.
- Token: tokenizer 또는 modality representation의 단위. Word와 동일하지 않음.
- Logit: 정규화 이전 score. Probability: 합이 1인 분포.
- Pretraining: base distribution 학습. Post-training: behavior/ability shaping. Inference: 학습된 모델 실행.
- Total/active parameters: 전체 weight 수와 요청/토큰당 사용되는 부분. GPU allocation과 FLOPs는 별도 계산.
- Context window: 허용 입력/sequence 길이. Effective context: 실제 작업에서 유효하게 이용할 수 있는 길이.
- FLOPs: 연산량. FLOP/s: 연산율. Bytes: 데이터량. Bytes/s: 대역폭.
- TTFT: 첫 token까지 latency. ITL: token 간 latency. Goodput: 정의된 SLO 충족 처리량.

## 증거 등급

A: 원 논문, 공식 model card, checkpoint/config/code의 직접 근거.
B: 구현체/엔진의 공식 report 또는 독립 재현.
C: 해설, survey, 비교 사이트. 탐색용으로 사용하고 A/B로 검증.
D: 추정, 예시, 가설. 실측 및 공개 fact와 명시적으로 구별.

논문 링크는 대표 원전의 출발점이다. 본 모듈은 모든 paper revision의 전문/ablation/code를 감사한 결과가 아니며, 최신 현황은 [날짜별 기록](notes/2026-12-16-frontier.md)에서 분리한다.
