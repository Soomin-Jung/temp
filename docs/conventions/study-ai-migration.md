# AI 학술 교재 이관

- 원본 commit: [a700045beb4162728e56a5bf89cfdbcf4eb4cf35](https://github.com/Soomin-Jung/temp/commit/a700045beb4162728e56a5bf89cfdbcf4eb4cf35)
- 대상 commit: [31e1690be3f8527338fb799e7bda3408ba2ff90f](https://github.com/Soomin-Jung/study-ai/commit/31e1690be3f8527338fb799e7bda3408ba2ff90f)
- 파일 151개 이관 대상 경로 확인. Markdown 134개는 기존 경로를 유지하고 정본 링크로 교체.
- 기존 그래프와 실행 코드 17개는 호환성 때문에 양쪽에 유지. 실제 운영 기록, dated notes, 마스터 노트, 발표 자료, Git 및 leadership 교재도 보존.
- 대상의 원전·수식·모델 사양 전체를 재검증하지 않았으며, 이관 여부와 내용의 검증 상태를 구분한다.

| 원본 | 대상 정본 |
|---|---|
| `study/attention/00-foundations.md` | [llm/attention/00-foundations.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/00-foundations.md) |
| `study/attention/00a-matrix-gemm-to-qkv-from-zero.md` | [llm/attention/00a-matrix-gemm-to-qkv-from-zero.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/00a-matrix-gemm-to-qkv-from-zero.md) |
| `study/attention/00b-tp-and-llm-inference-cost-from-first-principles.md` | [llm/attention/00b-tp-and-llm-inference-cost-from-first-principles.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/00b-tp-and-llm-inference-cost-from-first-principles.md) |
| `study/attention/00c-gpu-memory-weight-kv-tiling-from-zero.md` | [llm/attention/00c-gpu-memory-weight-kv-tiling-from-zero.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/00c-gpu-memory-weight-kv-tiling-from-zero.md) |
| `study/attention/01-full-attention.md` | [llm/attention/01-full-attention.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/01-full-attention.md) |
| `study/attention/02-mla-low-rank-attention.md` | [llm/attention/02-mla-low-rank-attention.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/02-mla-low-rank-attention.md) |
| `study/attention/03-linear-recurrent-attention.md` | [llm/attention/03-linear-recurrent-attention.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/03-linear-recurrent-attention.md) |
| `study/attention/04-local-sparse-compressed-hybrid.md` | [llm/attention/04-local-sparse-compressed-hybrid.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/04-local-sparse-compressed-hybrid.md) |
| `study/attention/10-kimi-k3.md` | [llm/attention/10-kimi-k3.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/10-kimi-k3.md) |
| `study/attention/11-qwen.md` | [llm/attention/11-qwen.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/11-qwen.md) |
| `study/attention/12-deepseek.md` | [llm/attention/12-deepseek.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/12-deepseek.md) |
| `study/attention/13-other-major-models.md` | [llm/attention/13-other-major-models.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/13-other-major-models.md) |
| `study/attention/90-serving-engineer-view.md` | [llm/attention/90-serving-engineer-view.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/90-serving-engineer-view.md) |
| `study/attention/99-papers-and-glossary.md` | [llm/attention/99-papers-and-glossary.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/99-papers-and-glossary.md) |
| `study/attention/README.md` | [llm/attention/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/attention/README.md) |
| `study/decision-models/00-lineage.md` | [decision/00-lineage.md](https://github.com/Soomin-Jung/study-ai/blob/main/decision/00-lineage.md) |
| `study/decision-models/01-decision-theory.md` | [decision/01-decision-theory.md](https://github.com/Soomin-Jung/study-ai/blob/main/decision/01-decision-theory.md) |
| `study/decision-models/02-neural-classification.md` | [decision/02-neural-classification.md](https://github.com/Soomin-Jung/study-ai/blob/main/decision/02-neural-classification.md) |
| `study/decision-models/03-architectures.md` | [decision/03-architectures.md](https://github.com/Soomin-Jung/study-ai/blob/main/decision/03-architectures.md) |
| `study/decision-models/04-calibration.md` | [decision/04-calibration.md](https://github.com/Soomin-Jung/study-ai/blob/main/decision/04-calibration.md) |
| `study/decision-models/05-ecosystem.md` | [decision/05-ecosystem.md](https://github.com/Soomin-Jung/study-ai/blob/main/decision/05-ecosystem.md) |
| `study/decision-models/06-serving.md` | [decision/06-serving.md](https://github.com/Soomin-Jung/study-ai/blob/main/decision/06-serving.md) |
| `study/decision-models/07-labs.md` | [decision/07-labs.md](https://github.com/Soomin-Jung/study-ai/blob/main/decision/07-labs.md) |
| `study/decision-models/08-frontier.md` | [decision/08-frontier.md](https://github.com/Soomin-Jung/study-ai/blob/main/decision/08-frontier.md) |
| `study/decision-models/README.md` | [decision/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/decision/README.md) |
| `study/decision-models/figures/reliability.svg` | [decision/figures/reliability.svg](https://github.com/Soomin-Jung/study-ai/blob/main/decision/figures/reliability.svg) |
| `study/decision-models/figures/sigmoid.svg` | [decision/figures/sigmoid.svg](https://github.com/Soomin-Jung/study-ai/blob/main/decision/figures/sigmoid.svg) |
| `study/decision-models/labs/decision_math.py` | [decision/labs/decision_math.py](https://github.com/Soomin-Jung/study-ai/blob/main/decision/labs/decision_math.py) |
| `study/gpu-architecture/00-mental-model-and-terms.md` | [hardware/gpu/00-mental-model-and-terms.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/00-mental-model-and-terms.md) |
| `study/gpu-architecture/01-physical-anatomy-and-hierarchy.md` | [hardware/gpu/01-physical-anatomy-and-hierarchy.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/01-physical-anatomy-and-hierarchy.md) |
| `study/gpu-architecture/02-cuda-execution-model-and-sm.md` | [hardware/gpu/02-cuda-execution-model-and-sm.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/02-cuda-execution-model-and-sm.md) |
| `study/gpu-architecture/03-memory-and-data-movement.md` | [hardware/gpu/03-memory-and-data-movement.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/03-memory-and-data-movement.md) |
| `study/gpu-architecture/04-nvidia-architecture-generations.md` | [hardware/gpu/04-nvidia-architecture-generations.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/04-nvidia-architecture-generations.md) |
| `study/gpu-architecture/05-numerical-precision-and-tensor-cores.md` | [hardware/gpu/05-numerical-precision-and-tensor-cores.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/05-numerical-precision-and-tensor-cores.md) |
| `study/gpu-architecture/06-metrics-and-observability.md` | [hardware/gpu/06-metrics-and-observability.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/06-metrics-and-observability.md) |
| `study/gpu-architecture/07-llm-serving-bottleneck-diagnosis.md` | [hardware/gpu/07-llm-serving-bottleneck-diagnosis.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/07-llm-serving-bottleneck-diagnosis.md) |
| `study/gpu-architecture/08-hands-on-labs.md` | [hardware/gpu/08-hands-on-labs.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/08-hands-on-labs.md) |
| `study/gpu-architecture/09-gpu-communication-mental-model.md` | [hardware/gpu/09-gpu-communication-mental-model.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/09-gpu-communication-mental-model.md) |
| `study/gpu-architecture/10-pcie-nvlink-nvswitch.md` | [hardware/gpu/10-pcie-nvlink-nvswitch.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/10-pcie-nvlink-nvswitch.md) |
| `study/gpu-architecture/11-rdma-and-gpudirect-rdma.md` | [hardware/gpu/11-rdma-and-gpudirect-rdma.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/11-rdma-and-gpudirect-rdma.md) |
| `study/gpu-architecture/12-infiniband-roce-and-hardware.md` | [hardware/gpu/12-infiniband-roce-and-hardware.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/12-infiniband-roce-and-hardware.md) |
| `study/gpu-architecture/13-nccl-collectives-observability-labs.md` | [hardware/gpu/13-nccl-collectives-observability-labs.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/13-nccl-collectives-observability-labs.md) |
| `study/gpu-architecture/99-glossary-and-references.md` | [hardware/gpu/99-glossary-and-references.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/99-glossary-and-references.md) |
| `study/gpu-architecture/README.md` | [hardware/gpu/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/hardware/gpu/README.md) |
| `study/llm/00-lineage.md` | [llm/00-lineage.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/00-lineage.md) |
| `study/llm/01-language-modeling.md` | [llm/01-language-modeling.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/01-language-modeling.md) |
| `study/llm/02-transformer.md` | [llm/02-transformer.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/02-transformer.md) |
| `study/llm/03-efficient-architectures.md` | [llm/03-efficient-architectures.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/03-efficient-architectures.md) |
| `study/llm/04-training-and-reasoning.md` | [llm/04-training-and-reasoning.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/04-training-and-reasoning.md) |
| `study/llm/05-serving.md` | [llm/05-serving.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/05-serving.md) |
| `study/llm/06-labs.md` | [llm/06-labs.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/06-labs.md) |
| `study/llm/99-references.md` | [llm/99-references.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/99-references.md) |
| `study/llm/README.md` | [llm/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/llm/README.md) |
| `study/llm/assets/context-cost.svg` | [llm/assets/context-cost.svg](https://github.com/Soomin-Jung/study-ai/blob/main/llm/assets/context-cost.svg) |
| `study/llm/assets/probability.svg` | [llm/assets/probability.svg](https://github.com/Soomin-Jung/study-ai/blob/main/llm/assets/probability.svg) |
| `study/llm/assets/roofline.svg` | [llm/assets/roofline.svg](https://github.com/Soomin-Jung/study-ai/blob/main/llm/assets/roofline.svg) |
| `study/llm/assets/scaling.svg` | [llm/assets/scaling.svg](https://github.com/Soomin-Jung/study-ai/blob/main/llm/assets/scaling.svg) |
| `study/llm/labs.py` | [llm/labs.py](https://github.com/Soomin-Jung/study-ai/blob/main/llm/labs.py) |
| `models/vlm/00-lineage.md` | [vlm/00-lineage.md](https://github.com/Soomin-Jung/study-ai/blob/main/vlm/00-lineage.md) |
| `models/vlm/LABS.md` | [vlm/LABS.md](https://github.com/Soomin-Jung/study-ai/blob/main/vlm/LABS.md) |
| `models/vlm/README.md` | [vlm/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/vlm/README.md) |
| `models/vlm/labs.py` | [vlm/labs.py](https://github.com/Soomin-Jung/study-ai/blob/main/vlm/labs.py) |
| `study/core-forge/math/01-functions-calculus.md` | [mathematics/01-functions-calculus.md](https://github.com/Soomin-Jung/study-ai/blob/main/mathematics/01-functions-calculus.md) |
| `study/core-forge/math/02-activations.md` | [mathematics/02-activations.md](https://github.com/Soomin-Jung/study-ai/blob/main/mathematics/02-activations.md) |
| `study/core-forge/math/03-linear-algebra.md` | [mathematics/03-linear-algebra.md](https://github.com/Soomin-Jung/study-ai/blob/main/mathematics/03-linear-algebra.md) |
| `study/core-forge/math/04-probability-normalization.md` | [mathematics/04-probability-normalization.md](https://github.com/Soomin-Jung/study-ai/blob/main/mathematics/04-probability-normalization.md) |
| `study/core-forge/math/README.md` | [mathematics/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/mathematics/README.md) |
| `study/core-forge/math/assets/activations.svg` | [mathematics/assets/activations.svg](https://github.com/Soomin-Jung/study-ai/blob/main/mathematics/assets/activations.svg) |
| `study/core-forge/math/assets/calculus.svg` | [mathematics/assets/calculus.svg](https://github.com/Soomin-Jung/study-ai/blob/main/mathematics/assets/calculus.svg) |
| `study/core-forge/math/assets/geometry.svg` | [mathematics/assets/geometry.svg](https://github.com/Soomin-Jung/study-ai/blob/main/mathematics/assets/geometry.svg) |
| `study/core-forge/math/assets/probability.svg` | [mathematics/assets/probability.svg](https://github.com/Soomin-Jung/study-ai/blob/main/mathematics/assets/probability.svg) |
| `study/core-forge/math/plot_math.py` | [mathematics/plot_math.py](https://github.com/Soomin-Jung/study-ai/blob/main/mathematics/plot_math.py) |
| `study/core-forge/README.md` | [learning-paths/core-forge.md](https://github.com/Soomin-Jung/study-ai/blob/main/learning-paths/core-forge.md) |
| `models/deepseek-v4/00-lineage-and-study-map.md` | [models/deepseek-v4/00-lineage-and-study-map.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/deepseek-v4/00-lineage-and-study-map.md) |
| `models/deepseek-v4/01-family-and-latest-checkpoints.md` | [models/deepseek-v4/01-family-and-latest-checkpoints.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/deepseek-v4/01-family-and-latest-checkpoints.md) |
| `models/deepseek-v4/02-hybrid-attention-csa-hca-dsa.md` | [models/deepseek-v4/02-hybrid-attention-csa-hca-dsa.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/deepseek-v4/02-hybrid-attention-csa-hca-dsa.md) |
| `models/deepseek-v4/03-mhc-residual-routing.md` | [models/deepseek-v4/03-mhc-residual-routing.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/deepseek-v4/03-mhc-residual-routing.md) |
| `models/deepseek-v4/04-moe-hash-routing-and-optimization.md` | [models/deepseek-v4/04-moe-hash-routing-and-optimization.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/deepseek-v4/04-moe-hash-routing-and-optimization.md) |
| `models/deepseek-v4/05-mtp-dspark-and-speculative-decoding.md` | [models/deepseek-v4/05-mtp-dspark-and-speculative-decoding.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/deepseek-v4/05-mtp-dspark-and-speculative-decoding.md) |
| `models/deepseek-v4/06-pretraining-posttraining-and-agentic.md` | [models/deepseek-v4/06-pretraining-posttraining-and-agentic.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/deepseek-v4/06-pretraining-posttraining-and-agentic.md) |
| `models/deepseek-v4/07-source-code-architecture-reconstruction.md` | [models/deepseek-v4/07-source-code-architecture-reconstruction.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/deepseek-v4/07-source-code-architecture-reconstruction.md) |
| `models/deepseek-v4/08-systems-and-serving.md` | [models/deepseek-v4/08-systems-and-serving.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/deepseek-v4/08-systems-and-serving.md) |
| `models/deepseek-v4/09-flash-vs-pro-runtime-profile.md` | [models/deepseek-v4/09-flash-vs-pro-runtime-profile.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/deepseek-v4/09-flash-vs-pro-runtime-profile.md) |
| `models/deepseek-v4/99-papers-code-and-glossary.md` | [models/deepseek-v4/99-papers-code-and-glossary.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/deepseek-v4/99-papers-code-and-glossary.md) |
| `models/deepseek-v4/README.md` | [models/deepseek-v4/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/deepseek-v4/README.md) |
| `models/glm-5.2/00-lineage-and-study-map.md` | [models/glm-5.2/00-lineage-and-study-map.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/glm-5.2/00-lineage-and-study-map.md) |
| `models/glm-5.2/01-glm5-foundation-and-scaling.md` | [models/glm-5.2/01-glm5-foundation-and-scaling.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/glm-5.2/01-glm5-foundation-and-scaling.md) |
| `models/glm-5.2/02-mla-dsa-and-lightning-indexer.md` | [models/glm-5.2/02-mla-dsa-and-lightning-indexer.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/glm-5.2/02-mla-dsa-and-lightning-indexer.md) |
| `models/glm-5.2/03-indexshare-and-1m-context.md` | [models/glm-5.2/03-indexshare-and-1m-context.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/glm-5.2/03-indexshare-and-1m-context.md) |
| `models/glm-5.2/04-moe-routing-and-expert-parallelism.md` | [models/glm-5.2/04-moe-routing-and-expert-parallelism.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/glm-5.2/04-moe-routing-and-expert-parallelism.md) |
| `models/glm-5.2/05-mtp-and-speculative-decoding.md` | [models/glm-5.2/05-mtp-and-speculative-decoding.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/glm-5.2/05-mtp-and-speculative-decoding.md) |
| `models/glm-5.2/06-pretraining-posttraining-and-agentic-rl.md` | [models/glm-5.2/06-pretraining-posttraining-and-agentic-rl.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/glm-5.2/06-pretraining-posttraining-and-agentic-rl.md) |
| `models/glm-5.2/07-chip-design-eda-agent-relevance.md` | [models/glm-5.2/07-chip-design-eda-agent-relevance.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/glm-5.2/07-chip-design-eda-agent-relevance.md) |
| `models/glm-5.2/08-source-code-architecture-reconstruction.md` | [models/glm-5.2/08-source-code-architecture-reconstruction.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/glm-5.2/08-source-code-architecture-reconstruction.md) |
| `models/glm-5.2/09-systems-and-serving.md` | [models/glm-5.2/09-systems-and-serving.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/glm-5.2/09-systems-and-serving.md) |
| `models/glm-5.2/99-papers-code-and-glossary.md` | [models/glm-5.2/99-papers-code-and-glossary.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/glm-5.2/99-papers-code-and-glossary.md) |
| `models/glm-5.2/README.md` | [models/glm-5.2/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/glm-5.2/README.md) |
| `models/kimi-k3/00-lineage-and-study-map.md` | [models/kimi-k3/00-lineage-and-study-map.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3/00-lineage-and-study-map.md) |
| `models/kimi-k3/01-kimi-k2-foundation.md` | [models/kimi-k3/01-kimi-k2-foundation.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3/01-kimi-k2-foundation.md) |
| `models/kimi-k3/02-kimi-linear-bridge.md` | [models/kimi-k3/02-kimi-linear-bridge.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3/02-kimi-linear-bridge.md) |
| `models/kimi-k3/03-moe-latentmoe-stable-latentmoe.md` | [models/kimi-k3/03-moe-latentmoe-stable-latentmoe.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3/03-moe-latentmoe-stable-latentmoe.md) |
| `models/kimi-k3/04-attention-residuals-depth-mixing.md` | [models/kimi-k3/04-attention-residuals-depth-mixing.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3/04-attention-residuals-depth-mixing.md) |
| `models/kimi-k3/05-native-multimodal-lineage.md` | [models/kimi-k3/05-native-multimodal-lineage.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3/05-native-multimodal-lineage.md) |
| `models/kimi-k3/06-optimization-scaling-and-pretraining.md` | [models/kimi-k3/06-optimization-scaling-and-pretraining.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3/06-optimization-scaling-and-pretraining.md) |
| `models/kimi-k3/07-posttraining-agentic-rl-and-speculative.md` | [models/kimi-k3/07-posttraining-agentic-rl-and-speculative.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3/07-posttraining-agentic-rl-and-speculative.md) |
| `models/kimi-k3/08-k3-architecture-reconstruction.md` | [models/kimi-k3/08-k3-architecture-reconstruction.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3/08-k3-architecture-reconstruction.md) |
| `models/kimi-k3/09-k3-systems-and-serving.md` | [models/kimi-k3/09-k3-systems-and-serving.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3/09-k3-systems-and-serving.md) |
| `models/kimi-k3/99-papers-and-glossary.md` | [models/kimi-k3/99-papers-and-glossary.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3/99-papers-and-glossary.md) |
| `models/kimi-k3/README.md` | [models/kimi-k3/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3/README.md) |
| `models/kimi-k3.1-blackwell/01-blackwell.md` | [models/kimi-k3.1-blackwell/01-blackwell.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3.1-blackwell/01-blackwell.md) |
| `models/kimi-k3.1-blackwell/02-model.md` | [models/kimi-k3.1-blackwell/02-model.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3.1-blackwell/02-model.md) |
| `models/kimi-k3.1-blackwell/03-cost-memory.md` | [models/kimi-k3.1-blackwell/03-cost-memory.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3.1-blackwell/03-cost-memory.md) |
| `models/kimi-k3.1-blackwell/04-serving.md` | [models/kimi-k3.1-blackwell/04-serving.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3.1-blackwell/04-serving.md) |
| `models/kimi-k3.1-blackwell/05-lab.md` | [models/kimi-k3.1-blackwell/05-lab.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3.1-blackwell/05-lab.md) |
| `models/kimi-k3.1-blackwell/README.md` | [models/kimi-k3.1-blackwell/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3.1-blackwell/README.md) |
| `models/kimi-k3.1-blackwell/experiment-template.md` | [models/kimi-k3.1-blackwell/experiment-template.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3.1-blackwell/experiment-template.md) |
| `models/kimi-k3.1-blackwell/tools/budget.py` | [models/kimi-k3.1-blackwell/tools/budget.py](https://github.com/Soomin-Jung/study-ai/blob/main/models/kimi-k3.1-blackwell/tools/budget.py) |
| `models/qwen4-35b-a3b/README.md` | [models/qwen4-35b-a3b/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/qwen4-35b-a3b/README.md) |
| `models/qwen4-35b-a3b/chapters/00-math-language.md` | [models/qwen4-35b-a3b/chapters/00-math-language.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/qwen4-35b-a3b/chapters/00-math-language.md) |
| `models/qwen4-35b-a3b/chapters/01-foundations.md` | [models/qwen4-35b-a3b/chapters/01-foundations.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/qwen4-35b-a3b/chapters/01-foundations.md) |
| `models/qwen4-35b-a3b/chapters/02-architecture.md` | [models/qwen4-35b-a3b/chapters/02-architecture.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/qwen4-35b-a3b/chapters/02-architecture.md) |
| `models/qwen4-35b-a3b/chapters/03-lm-head.md` | [models/qwen4-35b-a3b/chapters/03-lm-head.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/qwen4-35b-a3b/chapters/03-lm-head.md) |
| `models/qwen4-35b-a3b/chapters/04-performance.md` | [models/qwen4-35b-a3b/chapters/04-performance.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/qwen4-35b-a3b/chapters/04-performance.md) |
| `models/qwen4-35b-a3b/chapters/05-serving.md` | [models/qwen4-35b-a3b/chapters/05-serving.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/qwen4-35b-a3b/chapters/05-serving.md) |
| `models/qwen4-35b-a3b/chapters/06-reference.md` | [models/qwen4-35b-a3b/chapters/06-reference.md](https://github.com/Soomin-Jung/study-ai/blob/main/models/qwen4-35b-a3b/chapters/06-reference.md) |
| `models/qwen4-35b-a3b/scripts/cost.py` | [models/qwen4-35b-a3b/scripts/cost.py](https://github.com/Soomin-Jung/study-ai/blob/main/models/qwen4-35b-a3b/scripts/cost.py) |
| `models/qwen4-35b-a3b/scripts/inventory.py` | [models/qwen4-35b-a3b/scripts/inventory.py](https://github.com/Soomin-Jung/study-ai/blob/main/models/qwen4-35b-a3b/scripts/inventory.py) |
| `study/networking/00-protocol-stack-and-boundaries.md` | [architecture/networking/00-protocol-stack-and-boundaries.md](https://github.com/Soomin-Jung/study-ai/blob/main/architecture/networking/00-protocol-stack-and-boundaries.md) |
| `study/networking/01-http-request-response-and-streaming.md` | [architecture/networking/01-http-request-response-and-streaming.md](https://github.com/Soomin-Jung/study-ai/blob/main/architecture/networking/01-http-request-response-and-streaming.md) |
| `study/networking/02-sse-deep-dive.md` | [architecture/networking/02-sse-deep-dive.md](https://github.com/Soomin-Jung/study-ai/blob/main/architecture/networking/02-sse-deep-dive.md) |
| `study/networking/03-websocket-deep-dive.md` | [architecture/networking/03-websocket-deep-dive.md](https://github.com/Soomin-Jung/study-ai/blob/main/architecture/networking/03-websocket-deep-dive.md) |
| `study/networking/10-kubernetes-service-endpoints.md` | [architecture/networking/10-kubernetes-service-endpoints.md](https://github.com/Soomin-Jung/study-ai/blob/main/architecture/networking/10-kubernetes-service-endpoints.md) |
| `study/networking/11-l4-l7-llm-serving-routing.md` | [architecture/networking/11-l4-l7-llm-serving-routing.md](https://github.com/Soomin-Jung/study-ai/blob/main/architecture/networking/11-l4-l7-llm-serving-routing.md) |
| `study/networking/12-observability-and-labs.md` | [architecture/networking/12-observability-and-labs.md](https://github.com/Soomin-Jung/study-ai/blob/main/architecture/networking/12-observability-and-labs.md) |
| `study/networking/99-glossary-and-references.md` | [architecture/networking/99-glossary-and-references.md](https://github.com/Soomin-Jung/study-ai/blob/main/architecture/networking/99-glossary-and-references.md) |
| `study/networking/README.md` | [architecture/networking/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/architecture/networking/README.md) |
| `study/llm-serving-optimization/00-mental-model.md` | [deployment/optimization/00-mental-model.md](https://github.com/Soomin-Jung/study-ai/blob/main/deployment/optimization/00-mental-model.md) |
| `study/llm-serving-optimization/01-scheduler-token-budget.md` | [deployment/optimization/01-scheduler-token-budget.md](https://github.com/Soomin-Jung/study-ai/blob/main/deployment/optimization/01-scheduler-token-budget.md) |
| `study/llm-serving-optimization/02-cache-state-capacity.md` | [deployment/optimization/02-cache-state-capacity.md](https://github.com/Soomin-Jung/study-ai/blob/main/deployment/optimization/02-cache-state-capacity.md) |
| `study/llm-serving-optimization/03-cuda-graphs-and-compilation.md` | [deployment/optimization/03-cuda-graphs-and-compilation.md](https://github.com/Soomin-Jung/study-ai/blob/main/deployment/optimization/03-cuda-graphs-and-compilation.md) |
| `study/llm-serving-optimization/04-prefill-decode-optimization.md` | [deployment/optimization/04-prefill-decode-optimization.md](https://github.com/Soomin-Jung/study-ai/blob/main/deployment/optimization/04-prefill-decode-optimization.md) |
| `study/llm-serving-optimization/05-parallelism-and-fabric.md` | [deployment/optimization/05-parallelism-and-fabric.md](https://github.com/Soomin-Jung/study-ai/blob/main/deployment/optimization/05-parallelism-and-fabric.md) |
| `study/llm-serving-optimization/06-model-architecture-playbook.md` | [deployment/optimization/06-model-architecture-playbook.md](https://github.com/Soomin-Jung/study-ai/blob/main/deployment/optimization/06-model-architecture-playbook.md) |
| `study/llm-serving-optimization/07-observability-and-experiment-design.md` | [deployment/optimization/07-observability-and-experiment-design.md](https://github.com/Soomin-Jung/study-ai/blob/main/deployment/optimization/07-observability-and-experiment-design.md) |
| `study/llm-serving-optimization/08-production-tuning-runbook.md` | [deployment/optimization/08-production-tuning-runbook.md](https://github.com/Soomin-Jung/study-ai/blob/main/deployment/optimization/08-production-tuning-runbook.md) |
| `study/llm-serving-optimization/99-glossary-and-references.md` | [deployment/optimization/99-glossary-and-references.md](https://github.com/Soomin-Jung/study-ai/blob/main/deployment/optimization/99-glossary-and-references.md) |
| `study/llm-serving-optimization/README.md` | [deployment/optimization/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/deployment/optimization/README.md) |
| `study/speculative-decoding/00-foundations-and-method-lineage.md` | [inference/speculative-decoding/00-foundations-and-method-lineage.md](https://github.com/Soomin-Jung/study-ai/blob/main/inference/speculative-decoding/00-foundations-and-method-lineage.md) |
| `study/speculative-decoding/01-vllm-method-taxonomy-and-selection.md` | [inference/speculative-decoding/01-vllm-method-taxonomy-and-selection.md](https://github.com/Soomin-Jung/study-ai/blob/main/inference/speculative-decoding/01-vllm-method-taxonomy-and-selection.md) |
| `study/speculative-decoding/02-vllm-token-budget-and-slot-topology.md` | [inference/speculative-decoding/02-vllm-token-budget-and-slot-topology.md](https://github.com/Soomin-Jung/study-ai/blob/main/inference/speculative-decoding/02-vllm-token-budget-and-slot-topology.md) |
| `study/speculative-decoding/README.md` | [inference/speculative-decoding/README.md](https://github.com/Soomin-Jung/study-ai/blob/main/inference/speculative-decoding/README.md) |

<br>

## 후속 정리

기존 루트의 Qwen4 초판 2개 문서도 후속 교재의 정본으로 연결했다. 원문은 [정리 전 commit](https://github.com/Soomin-Jung/temp/tree/912c04af064676eef5e58a22a238e2956c564dce/qwen4-35b-a3b-study)에 유지한다. 초기 이관 151개와 별도의 중복 안내 변경이다.

## 2026-12-16 중복 파일 삭제 감사

원본과 이관 시점 및 최신 study-ai 본문을 비교하여 검증된 파일 150개와 수동 검토·보완한 수학 목차 1개, 총 151개를 삭제했다. 구 Qwen4 교재 2개는 후속 본문과의 동일성이 확인되지 않아 원문 이력 참조를 유지했다. 당시 남겨 둔 안내 페이지와 중복 실행 코드·그림도 삭제 대상에 포함했다. 삭제 및 유지의 파일별 근거: [감사 결과](study-ai-cleanup-audit.json). 이전 본문은 Git history에서 복구할 수 있다.
