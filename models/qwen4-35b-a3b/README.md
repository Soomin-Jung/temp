# Qwen4 · Inference Engineering

**35B-A3B의 원천 기술부터 GPU Serving Architecture까지**

제3판 · 2026-12-09 · 한국어 기술 교재

> 모델을 외우지 않는다. Tensor shape를 따라 연산량을 유도하고, 상태와 메모리의 생명주기를 이해하고, 실제 서비스의 설계 결정을 검증한다.

---

## 이 교재에서 얻게 될 것

| 01 · Understand | 02 · Derive | 03 · Design |
| :--- | :--- | :--- |
| Attention, GDN, QSA, MoE, PLE | FLOPs, Cache Bytes, Traffic, LoRA | GPU 배치, TP/EP/DP, PDD, SLO |

```mermaid
flowchart LR
 A["수학·Transformer"] --> B["Qwen4 아키텍처"]
 B --> C["LM Head / LoRA"]
 B --> D["FLOPs / Cache / Roofline"]
 C --> D
 D --> E["PDD / NIXL / Serving"]
 E --> F["검증 실습"]
```

## 목차 · 순서대로 학습하기

| 단원 | 핵심 질문 | 완료 조건 |
|---|---|---|
| [00. 수식 읽는 법](chapters/00-math-language.md) | 수식의 각 기호가 무엇을 의미하는가? | shape, 내적/외적, 미분, 확률 계산 |
| [01. 수학과 Transformer](chapters/01-foundations.md) | 왜 attention은 문맥 길이에 따라 비싸지는가? | Q/K/V shape 및 causal FLOPs를 직접 유도 |
| [02. Qwen4 핵심 아키텍처](chapters/02-architecture.md) | 왜 GDN, QSA, MoE, GR, PLE를 조합했는가? | 40층의 tensor/state flow 설명 |
| [03. LM Head와 언어 혼입](chapters/03-lm-head.md) | 왜 rank-37 delta가 언어 출력을 바꾸는가? | $W'=W+sBA$ 유도 및 병합 검증 |
| [04. 연산량·메모리·GPU](chapters/04-performance.md) | 무엇이 실제 GPU 병목을 결정하는가? | Context별 FLOPs, residency, traffic 계산 |
| [05. PDD와 운영 설계](chapters/05-serving.md) | P/D 분리는 언제 가치가 있는가? | transfer 및 SLO goodput으로 배치 평가 |
| [06. 실습과 원천 자료](chapters/06-reference.md) | 계산을 어떻게 검증하고 재현하는가? | config와 tensor inventory 및 benchmark 대조 |

각 단원은 **문제 상황 → 필요한 배경지식 → 작은 숫자 예제 → 일반식 유도 → Qwen4 실제 차원 → 물리적 비용 → 검산** 순서로 읽는다. 논문을 먼저 읽을 필요가 없다. 용어를 처음 만났을 때는 한국어로 그 연산의 목적을 이해한 다음 영어 이름을 기억한다. [00. 수식 읽는 법과 선수 지식](chapters/00-math-language.md)은 모든 장에서 사용할 공통 표기와 미분·확률·행렬의 필수 지식을 설명한다. 원천 논문과 공식 자료는 06단원에서 [번호]로 찾아볼 수 있다. 기존 단일 문서는 Git 이력에 보존되어 있다.

## 한눈에 보는 아키텍처

```mermaid
flowchart TD
 X["Token ID"] --> E["Embedding: 2048"]
 E --> R["4 residual streams"]
 N["Hashed N-gram table<br/>Host memory offload"] -.-> L2["Layer 2: PLE + GDN + MoE"]
 R --> L1["GDN + MoE"]
 L1 --> L2
 L2 --> L3["GDN + MoE: remaining linear layers"]
 L3 --> L4["QSA + MoE"]
 L4 --> F["Remaining repeated groups"]
 F --> M["Final stream mixer / norm"]
 M --> H["LM Head: 248320 logits"]
 H --> S["Sampling"]
 M -.-> D["Optional MTP draft / verify"]
 D -.-> S
 classDef core fill:#dbeafe,stroke:#2563eb,color:#172554;
 classDef memory fill:#dcfce7,stroke:#16a34a,color:#14532d;
 classDef out fill:#fef3c7,stroke:#d97706,color:#78350f;
 class L1,L2,L3,L4,F core;
 class N memory;
 class H,S,D out;
```

개념도: 전체 40 layers, GDN 30 / QSA 10 (3:1 반복). PLE는 1-based 두 번째 layer의 attention 이전에 주입된다. Transformers DecoderLayer의 layer_idx+1 조건으로 확인했다. 그림은 layer-by-layer 실행 그래프가 아니다.

| 모델의 특징 | 의미 |
|---|---|
| 35B main + 약 20B PLE + 약 2B MTP | 저장 파라미터와 활성 연산량을 분리 |
| GDN 30층 | FP32 recurrent state 60 MiB/sequence |
| QSA 10층 | 전체 KV 저장, index를 통해 선택적으로 읽기 |
| 256 experts 중 8개 + shared 1개 | 토큰별 sparse compute, batch별 expert union |
| Gated residual 4 streams | feature mixing과 별도 projection 비용 |
| Vocab 248,320 | LM head만 약 1.017 GFLOPs/예측 위치 |

## 숫자로 먼저 보는 결론

**다음 표는 측정값이 아닌 명시적 가정의 main-only 논리 모델이다.** MTP/vision 및 일부 elementwise 연산, allocator overhead 등을 제외한다.

| Context | Decode GFLOPs/token (근사) | BF16 KV + BF16 index | NVFP4 KV + FP8 index |
|---:|---:|---:|---:|
| 1Ki | 6.926 | 0.080 GiB | 0.066 GiB |
| 32Ki | 7.175 | 0.704 GiB | 0.246 GiB |
| 128Ki | 7.427 | 2.638 GiB | 0.802 GiB |
| 256Ki | 7.762 | 5.216 GiB | 1.544 GiB |
| 1Mi | 9.775 | 20.685 GiB | 5.997 GiB |

[유도식 및 가정 → 04단원](chapters/04-performance.md)

- **FLOPs:** 약 6.756 GFLOPs는 계수된 fixed subtotal; QSA index/attention을 추가한다. 주요 projection shape는 Qwen4 Transformers 구현과 대조했으며 실제 checkpoint audit 및 kernel profiling은 남아 있다.
- **Cache:** QSA selection budget 2048은 읽기 제한이지 저장 제한이 아니다. 공식 vLLM 보고는 1Mi context 약 8 GiB로, 위 논리 payload와 구분한다.
- **LM Head:** 정적 병합은 원본에 delta를 더한 weight로 바꾸는 것이다. 같은 shape를 유지하므로 추가 LoRA GEMM이 없지만 출력 분포가 바뀐다.
- **PDD:** A3B만으로 결정하지 않는다. Colocated chunked prefill과 동일 GPU/SLO에서 비교한다.

## 실습

- [FLOPs 및 cache 계산기](scripts/cost.py): 표를 재현하고 context, dtype, sequence 수 변경.
- [Tensor inventory](scripts/inventory.py): 모델을 로드하지 않고 safetensors header로 weight shape 조사.
- [실습 설명 및 참고문헌](chapters/06-reference.md)

## 근거와 한계

공식 [config](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json), [vLLM Day-0 보고](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b), [GDN 논문](https://arxiv.org/abs/2412.06464), [LoRA adapter](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)를 주요 출발점으로 삼았다. 실제 모델 shard, GPU profiler, 운영 엔진의 cache spec, 사용한 adapter revision은 확보되지 않아 직접 실측 및 완전한 checkpoint 검증은 하지 않았다. 공개 reference에서 유도한 값과 공식 보고 수치, 실제 실측이 필요한 부분을 구분한다.

> 학습 종료 기준: 모델 이름이나 A3B 표기에 기대지 않고 config → tensor → FLOPs → HBM traffic → SLO goodput을 독립적으로 분석할 수 있어야 한다.
