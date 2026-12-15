# AI Mathematics — 원리로 내려가는 수학 교재

[Core Forge 로드맵](../README.md) · [VLM 학습서](../../../models/vlm/README.md) · [Attention 학습서](../../attention/README.md)

수학을 공식 모음이 아니라 정보의 변환을 설명하는 언어로 공부한다. 각 장은 직관 → 그래프 → 수식 → 작은 수치 예제 → 신경망 → 구현과 검증 순서로 구성한다.

| 순서 | 장 | 연결되는 기술 |
|---|---|---|
| 01 | [함수, 미분, 최적화](01-functions-calculus.md) | gradient, backprop, SGD |
| 02 | [활성화 함수와 Gated FFN](02-activations.md) | ReLU, GELU, SiLU, SwiGLU |
| 03 | [벡터와 선형대수](03-linear-algebra.md) | CLIP, QKV, LoRA, RoPE |
| 04 | [확률, 정보이론, 정규화](04-probability-normalization.md) | softmax, CE, KL, RMSNorm |
| 05 | [그래프 생성 코드](plot_math.py) | 공식의 시각화 및 재현 |

기존 [행렬곱/GEMM/QKV 실습](../../attention/00a-matrix-gemm-to-qkv-from-zero.md)과 [Attention 기초](../../attention/00-foundations.md)는 반복 작성하지 않고 연결한다. 이 교재는 그 이전의 수학적 의미와 직관을 보완한다.

그래프는 이론 함수의 수치 샘플을 그린 것이며 실제 학습 모델에서 추출한 activation 분포가 아니다. 그림에는 고정 축 범위와 단위 없는 좌표를 표시한다. Python matplotlib를 사용해 직접 재생성할 수 있다.

향후 확장 가능한 독립 주제: Fourier/샘플링, 최적화/AdamW/Muon, 수치 정밀도, 행렬 분해, 정보 압축. 현재는 네 개 기초 장이 실제 작성 범위다.
