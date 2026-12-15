# Kimi K3.1 Pro × Blackwell Ultra
## LLM Inference Engineering — 신경망에서 48-GPU 클러스터까지

> [!IMPORTANT]
> 이 교재의 목표는 모델을 실행하는 것이 아니라, **왜 이 배포 구조가 빠른지 수식으로 설명하고 실험으로 반증할 수 있는 능력**이다.
> 공개 정보 기준 2026-12-16. 48 GPU는 8 GPU × 6 HGX 노드라는 실습 가정이다. 실측 데이터가 아니라면 가정/계산/공개 벤치마크로 구분한다.

| 장 | 무엇을 이해하는가 | 도달 목표 |
|---|---|---|
| [01. Blackwell과 저정밀 연산](01-blackwell.md) | SM103, Tensor Core, memory hierarchy, FP4/FP8, Roofline | dtype별 성능 상한을 직접 유도 |
| [02. 모델 원천 구조](02-model.md) | Latent MoE, KDA, MLA, DSA, vision, DSpark | tensor shape과 연산을 직접 복원 |
| [03. 추론 연산량과 메모리](03-cost-memory.md) | FLOPs, HBM traffic, KV/state, VRAM, DCP | 토큰당 비용과 병목을 계산 |
| [04. 분산 추론과 엔진](04-serving.md) | TP/EP/DP/PP/DCP, CUDA Graph, PDD, vLLM | 엔진 내부 실행 경로와 통신 분석 |
| [05. 실험 및 운영 경제성](05-lab.md) | profiling, benchmark, quality, SLO, cost | 재현 가능한 성능 최적화 보고서 작성 |
| [06. 계산기](tools/budget.py) | 메모리 및 연산 하한, DSA traffic | 가정을 바꿔 계산 재현 |
| [07. 실험 기록 양식](experiment-template.md) | 환경 고정, 결과와 결론 분리 | 회귀 및 의사결정 추적 |

```mermaid
flowchart TD
  H["Hardware: FLOPs / BW / topology"] --> Q["Quantization: representation / execution"]
  Q --> M["Model: KDA / DSA / Latent MoE"]
  M --> C["Analytical cost model"]
  H --> C
  C --> S["Serving: parallelism / kernels / cache"]
  S --> E["Experiment: Nsight / metrics / quality"]
  E --> R{"Hypothesis survives?"}
  R -->|No| C
  R -->|Yes| O["SLO goodput / cost / production gate"]
```

## 증거 수준

| 표기 | 의미 |
|---|---|
| **[공식]** | 공개 config, model card, vendor spec, release |
| **[유도]** | 식과 가정에서 계산한 결과 |
| **[가설]** | 검증해야 할 배포/최적화 후보 |
| **[공개 실측]** | 특정 환경의 벤치마크이며 재현 필요 |
| **[현장 실측]** | 실험 기록에 결과를 작성한 경우에만 사용 |

## 읽는 방법

1. 각 장의 수식을 손으로 다시 유도하고, tensor의 shape과 단위를 적는다.
2. 계산기 예제를 수정하여 수치의 민감도를 확인한다.
3. 배포 전에는 문서/코드에서 계약을 확인하고, 배포 후에는 kernel trace와 실제 rank별 메모리를 대조한다.
4. 최적화마다 가설 → 통제군 → 관측 → 반증 → 채택/기각을 기록한다.

> [!NOTE]
> 사전 조사에서 바로잡을 점: HGX B300과 GB300은 동일한 서버 구성/통신 토폴로지가 아니다. FP4 모델은 모든 연산이 FP4라는 뜻이 아니다. sparse Tensor Core peak와 MoE routing sparsity 역시 별개다. DCP는 무료 가속이 아니며, cache 용량과 통신 비용을 교환한다.

## 최종 평가

- [ ] 8 GPU 모델 가중치와 cache 메모리를 rank 단위로 추산할 수 있다.
- [ ] KDA와 DSA의 시간/공간 복잡도를 구분할 수 있다.
- [ ] 2P 근사가 틀리는 이유와 FLOPs ledger를 설명할 수 있다.
- [ ] TP/EP/DCP/PDD를 서로 비교하고 조합 제약을 확인할 수 있다.
- [ ] 단위 GPU당 uncached input/output throughput과 SLO goodput을 계산할 수 있다.
- [ ] 병목이 compute/HBM/NVLink/IB/CPU 중 어디인지 계측으로 뒷받침할 수 있다.
- [ ] 동일 품질과 SLO 조건에서 성능과 비용을 비교할 수 있다.

## 1차 자료

- [Moonshot 공식 모델 카드](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) · [config](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json)
- [NVIDIA HGX 공식 사양](https://www.nvidia.com/en-eu/data-center/hgx/) · [Blackwell Ultra 사양서](https://resources.nvidia.com/en-us-gpu-resources/blackwell-ultra-datasheet)
- [vLLM K3.1 기술 블로그, 2026-11-04](https://vllm-project.github.io/2026/11/04/kimi-k31-pro.html)
- [vLLM 0.35.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) · [공식 recipe](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro)
- [NVIDIA NVFP4 소개](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference) · [OCP Microscaling Formats](https://www.opencompute.org/projects/ocp-microscaling-formats-mx)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) · [NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/) · [Nsight Systems](https://docs.nvidia.com/nsight-systems/) · [Nsight Compute](https://docs.nvidia.com/nsight-compute/)
