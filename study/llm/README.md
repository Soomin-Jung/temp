# LLM — From Probability to Intelligence

언어 모델은 무엇을 학습하고, 왜 지금의 구조가 되었는가? 통계적 언어 모델에서 출발하여 현대의 hybrid sequence mixer, MoE, recurrent depth, reasoning, 분산 추론까지 연결하는 교재다.

## 학습 지도

| 장 | 핵심 질문 |
|---|---|
| [00 — 발전 계보](00-lineage.md) | 어떤 문제 때문에 다음 세대 기술이 등장했는가? |
| [01 — 언어 모델의 수학](01-language-modeling.md) | 문자열에서 확률분포와 표현이 어떻게 생기는가? |
| [02 — Transformer 해부](02-transformer.md) | 하나의 token이 logits에 도달하는 전체 경로는? |
| [03 — 효율적 모델 아키텍처](03-efficient-architectures.md) | Attention, MoE, state, depth, memory를 어떻게 교환하는가? |
| [04 — 학습과 추론 능력](04-training-and-reasoning.md) | Pretraining, SFT, RL, reasoning은 어떻게 다른가? |
| [05 — 실제 GPU와 Serving](05-serving.md) | 모델 수식은 어떤 GPU 비용과 서비스 지표로 나타나는가? |
| [06 — 구현 및 검증](06-labs.md) | 작은 언어 모델을 직접 구현하고 논문을 검증하는 방법은? |
| [99 — 원전 및 학습 지도](99-references.md) | 어떤 순서로 논문을 읽는가? |
| [2026-12-16 공개 연구 스냅샷](notes/2026-12-16-frontier.md) | 최근 모델의 설계 조합과 남은 검증은? |

## 기존 교재와 연결

- [AI Mathematics](../core-forge/math/README.md): 미적분, 활성화, 선형대수, 확률, 정규화.
- [Attention Architecture](../attention/README.md): MHA/GQA/MLA, DeltaNet/GDN/KDA, hybrid/sparse.
- [VLM](../../models/vlm/README.md): 이미지와 언어의 결합.
- [GPU Architecture](../gpu-architecture/README.md), [Serving Optimization](../llm-serving-optimization/README.md), [Speculative Decoding](../speculative-decoding/README.md).
- [Qwen4](../../models/qwen4-35b-a3b/README.md), [DeepSeek V4](../../models/deepseek-v4/README.md), [Kimi K3](../../models/kimi-k3/README.md), [GLM-5.2](../../models/glm-5.2/README.md): 모델별 구체적 분석.

이 모듈은 공통 원리와 기술 계보를 소유한다. 모델별 checkpoint 정보는 models/가, 엔진별 version audit는 vllm/이 소유한다. 최신 연구는 날짜가 있는 notes/로 관리한다. 공개되지 않은 architecture를 추측하지 않으며 최신 release와 최신 아이디어의 발명 시점을 구분한다.

~~~mermaid
flowchart TD
    P["Probability + Information Theory"] --> N["N-gram / Neural LM"]
    N --> R["RNN / LSTM / GRU"]
    R --> T["Seq2Seq + Attention"]
    T --> F["Transformer"]
    F --> G["GPT-style pretraining"]
    G --> A["Modern decoder: RoPE / RMSNorm / SwiGLU"]
    A --> E["Efficient mixing: GQA / MLA / sparse / state"]
    A --> M["MoE / conditional memory / depth"]
    G --> L["Instruction / RL / reasoning"]
    E --> S["Serving: KV / state / kernels / disaggregation"]
    M --> S
    L --> S
~~~

화살표는 학습 의존성 및 개념 연결을 뜻하며 직접적인 논문 인용을 보장하지 않는다.
