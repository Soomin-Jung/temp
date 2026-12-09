# 05 · PDD, NIXL과 운영 설계

> **Qwen4 Inference Engineering · 제3판**  
> [학습 지도](../README.md) · [근거 및 검증 범위](06-reference.md)

## 13. P/D Disaggregation (PDD) 판단: 작은 active MoE라고 무조건 유리하지 않다

### 13.1 왜 분리하는가

Prefill은 대량 token GEMM 및 장문 indexer, decode는 반복 GEMV/작은 expert GEMM 및 cache/state traffic이 크다. 동일 GPU에서 긴 prefill이 decode iteration에 섞이면 ITL tail이 커질 수 있다. PDD는 prefill과 decode resource pool을 분리하여 TTFT/TPOT SLO를 독립 제어한다. 대신 model replica, GPU 여유분, transfer, routing, state synchronization 비용이 생긴다. Chunked prefill이 이미 간섭을 줄일 수 있으므로 반드시 비교군에 넣는다.

### 13.2 handoff는 단순 KV tensor 하나가 아니다

QSA full context K/V + index compressed keys 및 partial block, GDN recurrent/conv states, PLE local-history state 또는 재구성 정보, token IDs 및 position metadata, MTP cache/state(활성시), connector bookkeeping을 일관되게 인계해야 한다. transfer 시간의 하한 = payload/effective end-to-end BW + protocol/queue overhead; physical bytes는 TP replication, block padding, cache hit에 따라 달라진다.

예: t=131072에서 main-only NVFP4 가정 0.802 GiB≈0.861 GB. 실제 25 GB/s의 end-to-end aggregate bandwidth를 가정하면 약34 ms, 10 GB/s이면 약86 ms. t=1,048,576이면 5.998 GiB≈6.44 GB, 25 GB/s에서 약258 ms, 10 GB/s에서 약644 ms. BF16 128Ki는 ~2.64 GiB→25 GB/s에서 약113 ms. 이는 RDMA 실측이 아니라 이상적 데이터 전송만의 계산; GDR, PCIe, NIC 공유, registration/metadata, queue 등이 추가된다. 압축 cache는 transfer를 줄이지만 long context의 index scan과 PLE offload는 남는다.

### 13.3 조건식과 fleet sizing

단일 요청에서 분리로 절약한 queue+interference latency가 transfer+extra scheduling latency보다 커야 유리하다는 간단한 조건이 있다. 단, SLO tail과 fleet cost는 전체 workload로 측정한다.

- arrival λ requests/s, 평균 uncached prompt P tokens, 평균 생성 O tokens.
- 독립 P replica가 S_P prompt tokens/s, D replica가 S_D output tokens/s라 가정하면 최소 n_P≥ceil(λ E[P]/S_P), n_D≥ceil(λ E[O]/S_D).
- GPU count g_P n_P+g_D n_D. headroom utilization target을 적용해 나눈다. 길이별 서비스 시간이 달라 실제는 λE[service time]으로 capacity를 모델링하는 편이 낫다.
- fabric load≈λ E[uncached transfer bytes] (cache reuse 방식 별도). tail burst도 고려.
- metric = SLO를 모두 만족한 성공 요청/초/GPU (goodput). 단순 aggregate tok/s가 아니다.

| 상황 | 우선 비교할 배치 |
|---|---|
| short prompt, 낮은 동시성, 낮은 arrival | TP1/작은 TP colocated, PDD 비용 불리할 수 있음 |
| long prompt + latency-sensitive decode 혼합 | chunked prefill baseline과 PDD 직접 비교 |
| 매우 긴 agentic prefix, 높은 APC hit | prefix affinity/colocated vs cache-aware PDD |
| 긴 prompt, 짧은 출력 | P capacity 중심, D가 idle해질 위험 |
| 짧은 prompt, 긴 reasoning | D capacity 중심, P 전용 replica 낭비 가능 |
| 큰 batch의 decode, MoE load skew | DP/EP/TP scaling, MTP acceptance 포함 |

결론: A3B만으로 판단 불가. Qwen4는 GDN 및 QSA+NVFP4로 handoff payload가 줄어 PDD에 유리한 요소가 있으나, 동시에 단일 engine의 long-prefill 비용도 줄인다. 짧은 workload에서는 고정 GDN state와 duplicate weights 및 네트워크가 부담이다. 장문/짧은 출력 혼합에서 decode ITL 격리 효과가 비용을 이기면 PDD를 선택한다. 반드시 동일 총 GPU와 동일 SLO로 비교.

### 13.4 vLLM + NIXL 호환성

[7]의 2026-12-05 compatibility matrix는 Hybrid SSM/GDN basic PD 지원, speculative decode는 미검증 표시, heterogeneous TP는 한쪽 TP가 다른 쪽의 정수배 및 DS conv layout 등 조건, hybrid HMA는 동일 block size 필요라고 설명한다. 그러나 이 generic matrix만으로 Qwen4의 QSA+indexer+PLE+NVFP4+MTP 조합 전체 지원을 증명하지 못한다. 실제 사용하는 vLLM commit, connector version, cache backend를 대상으로 tests가 필요하다. 양쪽 weights revision, model dtype, cache dtype, attention layout, MTP config, transfer mode를 맞춘다. compatibility hash를 끄는 것으로 해결하지 않는다.

첫 배포 실험은 동일 TP, 동일 cache dtype, MTP off, text only로 시작. 성공 후 FP4, MTP, heterogeneous TP 및 multimodal을 하나씩 추가. 긴 prefill에서 state 전송이 실패하면 WAITING_FOR_REMOTE_KVS, timeout, abort cleanup, block leak, retry behavior를 확인한다. 큐가 있는 replica로 무작위 분배하지 않도록 load-aware routing, prefix affinity, backpressure, admission control을 검토한다. network handoff 및 GPU 메모리 lifetime과 request cancel 처리가 핵심이다.

---

## 14. 멀티모달과 학습 설계의 연결

공식 vision_config: depth27, hidden1152, head16, FFN4304, patch16, spatial merge2, temporal patch2, output hidden2048. 이미지는 patch embedding 및 ViT를 거쳐 2×2 spatial merge 후 text hidden space로 투영된다. 영상은 temporal grouping과 M-RoPE로 위치 표현. vision encoder 비용은 image resolution/frame count에 좌우되고 텍스트 FLOPs와 별도 계산. vision tokens도 text decoder에서 context position을 차지한다. Prompt token 수는 processor/template을 적용한 실제 결과에서 얻는다. Qwen3.8-Next 논문 [3]에서 training stability, gated residual, N-gram embeddings, QSA continued pretraining, sparse expert 설계 및 MTP 원리를 학습한다. Qwen4 정확한 training dataset/optimizer hyperparameters는 공개 범위 이상으로 단정하지 않는다.

---

## 17. 실습 C: 소스코드 추적 순서

| 소스 | 찾을 함수/의미 |
|---|---|
| HF config [1] | text_config, layer_types, vision_config |
| Transformers 모델 [4] | Qwen4MoeTextGatedDeltaNet, torch_recurrent_gated_delta_rule, torch_chunk_gated_delta_rule, Qwen4MoeTextExperts, Qwen4MoeTextTopKRouter, Qwen4MoeTextSparseMoeBlock |
| Transformers experimental 계열 [4b] | QSA indexer, GR, PLE 상속/생성 코드 및 cache |
| vLLM registry [8] | architecture registration, qwen4_moe mapping 확인 |
| vLLM model executor | qwen4 / flash-next 관련 model class, attention backend, fused MoE, PLE gather |
| vLLM v1 scheduler + worker | cache specs, block allocation, model runner, waiting state |
| vLLM NIXL [7][9] | connector handshake, transfer metadata, cache groups, cleanup |

```bash
# 설치한 vLLM/Transformers 소스를 정확히 pin한 clone에서 실행
git rev-parse HEAD
rg -n 'Qwen4MoeForConditionalGeneration|Qwen4MoeTextGatedDeltaNet|qwen4_moe' .
rg -n 'indexer_compress_ratio|indexer_budget|hc_lowrank|ple_layer_ids' .
rg -n 'MambaSpec|FullAttentionSpec|KVCacheSpec|WAITING_FOR_REMOTE_KVS' .
rg -n 'NixlConnector|VLLM_SSM_CONV_STATE_LAYOUT|index_share_for_mtp_iteration' .
```

공개 main 소스가 운영 wheel과 일치한다는 가정 금지. 실제 wheel의 버전/commit, config revision, adapter revision, CUDA 및 kernel dependency를 기록한다.

---

## 18. 실습 D: PDD A/B 벤치마크 설계

고정: 같은 model weight revision 및 cache dtype, same GPU SKU와 총 GPU 수, 동일 output distribution 및 input dataset, 동일 sampling/reasoning/MTP 설정. prefix cache cold/warm 분리. 모든 input length는 tokenized 값. 실험 matrix:

| 변수 | 값 예시 |
|---|---|
| prompt | 1K, 8K, 32K, 128K, 256K, 1M (설정 허용 시) |
| output | 128, 512, 2K, 8K |
| concurrent/arrival | 1, 8, 32, 64 및 open-loop rate sweep |
| architecture | colocated chunked, colocated non-chunked (지원시), PDD |
| parallelism | TP1/2/4, DP, EP 가능 조합 |
| cache | BF16, NVFP4+FP8 index (지원 조건에 따라) |
| MTP | off, depth1, depth3 |
| prefix | cold, 50%, 90% hit + 실제 trace |
| failure | abort mid-prefill, abort mid-transfer, D restart, saturation |

vLLM 공식 공개 command의 NVFP4 및 indexer/MTP 옵션은 [2]에서 가져와 설치 버전의 --help와 대조한다. 벤치마크 명령 예:

```bash
vllm bench serve --help
# 아래는 일반적 형태; 설치 버전에 따라 option 확인
vllm bench serve --backend openai --base-url http://HOST:PORT \
  --endpoint /v1/completions --model Qwen/Qwen4-35B-A3B \
  --dataset-name random --random-input-len 8192 \
  --random-output-len 512 --num-prompts 200 --request-rate 4
```

기록: TTFT p50/p95/p99, ITL/TPOT p50/p95/p99, E2E latency, successful goodput/GPU, input/output token throughput, queue time, prefill time, transfer wait, bytes/transfer, IB effective bandwidth, cache usage/group occupancy, APC hit, GPU SM/HBM utilization, PCIe and CPU NUMA traffic, MoE expert histogram, MTP acceptance, aborted/failed requests, state leak. TTFT 첫 토큰 정의와 ITL 측정 방법을 통일한다. open-loop traffic에서 overload에 의한 queue growth 확인. Nsight Systems로 kernel sequence 및 통신 overlap, Nsight Compute로 GEMM utilization, HBM traffic, achieved FLOP/s를 확인. CUDA event는 동기화 범위를 정확히 잡아 측정한다. GPU busy time과 wall time을 혼동하지 않는다.

PDD correctness: deterministic greedy에서 동일 prompt와 seed로 colocated vs PDD 비교, split 위치를 micro-block 경계 전후 및 conv history 경계로 변경, prefix hit+abort+retry, 긴 context needle retrieval, MTP on/off 및 rollback 테스트. quantized backend의 부동소수점 차이로 완전 token 동일성이 깨질 수 있으므로 logits tolerance 및 품질 지표도 확인한다.

---

## PDD를 이해하기 위한 최소 대기행렬 이론

왜 처리량이 충분한 GPU에도 긴 대기가 생길까? 도착률 $\lambda$ (req/s)와 서비스 시간 $s$ (s/req)를 생각한다. 단일 서버의 평균 utilization은 $\rho=\lambda E[s]$. $\rho\ge1$이면 지속적으로 들어오는 요청을 감당하지 못한다. $\rho<1$이라도 도착·길이의 변동으로 queue가 생긴다.

교육용 M/G/1 모델(포아송 도착, 독립 서비스시간, FCFS 단일 서버)의 평균 queue 시간은 Pollaczek–Khinchine 식

$E[W_q]=\frac{\lambda E[s^2]}{2(1-\rho)}.$

같은 평균 서비스 시간이라도 길이 분산이 크면 $E[s^2]$가 커져 대기가 늘어난다. 실제 vLLM은 continuous batching과 chunked prefill을 사용하므로 이 공식을 그대로 성능 예측에 적용하지 않는다. 다만 긴 prefill이 짧은 decode와 섞일 때 tail이 증가할 수 있는 이유를 이해하는 데 유용하다.

Little's law $L=\lambda W$는 안정적인 시스템에서 평균 동시 체류 요청 수 L이 도착률과 평균 체류 시간의 곱임을 말한다. 예를 들어 decode pool에 초당 4 requests가 들어오고 평균 5초 체류하면 평균 20 requests의 state를 유지해야 한다. 평균 수치가 peak memory capacity를 보장하지 않으므로 길이 및 동시성 분포를 따로 측정한다.

### PDD 손익을 한 요청의 시간선으로 그리기

~~~mermaid
flowchart LR
 A["Colocated: queue"] --> B["Prefill"]
 B --> C["Mixed decode iterations"]
 D["P queue"] --> E["Dedicated prefill"]
 E --> F["Transfer / D queue"]
 F --> G["Dedicated decode"]
~~~

단순 비중첩 모델에서 $T_C=Q_C+P_C+D_C$, $T_{PD}=Q_P+P_P+H+Q_D+D_D$. PDD가 단일 요청 시간을 줄이는 조건은

$H < (Q_C-Q_P-Q_D)+(P_C-P_P)+(D_C-D_D).$

H는 실효 handoff 지연이다. 실제 transfer가 prefill/decode와 겹치거나 first token을 P가 먼저 내보내는 경우에는 critical path를 따라 TTFT와 ITL을 따로 비교한다. GPU당 goodput과 SLO는 별도의 결정 지표다.

## PDD는 모델 분리가 아니라 상태 소유권의 이동이다

```mermaid
sequenceDiagram
 participant R as Router
 participant P as Prefill engine
 participant F as IB / NIXL
 participant D as Decode engine
 R->>P: Admit request + tokens
 P->>P: Process prompt / allocate cache
 P-->>R: Handoff metadata
 R->>D: Decode request + state locator
 D->>F: Register or request transfer
 P-->>F: Export supported state
 F-->>D: KV / recurrent / index / other state
 D->>D: Validate readiness and decode
 D-->>R: Stream output
 D-->>P: Release or completion signal
```

위는 개념적 순서이며 실제 NIXL push/pull, first-token ownership, overlap, acknowledgement 순서는 설치 버전 및 connector에 따라 달라진다.

| State | 예상 life cycle | 검증 항목 |
|---|---|---|
| QSA K/V | context 길이에 비례 | block mapping, dtype/scale, head layout |
| Indexer | 압축 block + partial | micro-block 경계와 position |
| GDN recurrence | sequence당 고정 | state dtype, TP shard, rollback |
| GDN convolution | 최근 history | layout 및 boundary |
| PLE | local history/reconstruction | token IDs, conv state |
| MTP | 활성시에 추가 | draft/verify, speculative rollback |

> [!IMPORTANT]
> NIXL generic hybrid support는 Qwen4의 모든 조합 지원을 증명하지 않는다. 미지원 상태가 하나라도 있으면 correctness가 깨질 수 있다. PDD의 첫 실험은 성능이 아니라 state equivalence 검증이다.

## 8-GPU 가상 배치: 손익분기점 예제

동일한 GPU 8장을 가정한다. 예시 수치는 측정값이 아닌 계산 훈련용이다. 평균 uncached prompt 128Ki, 평균 output 2048, arrival 1 request/s, P replica (TP1) 65,536 input tok/s, D replica (TP1) 1024 output tok/s, 목표 utilization 70%.

$$n_P=\left\lceil\frac{131072}{65536\times0.7}\right\rceil=3$$

$$n_D=\left\lceil\frac{2048}{1024\times0.7}\right\rceil=3$$

6 GPUs 필요(2 GPUs headroom 또는 추가 replica). 이 단순 계산은 queue tail, SLO, 길이별 처리 속도 변동을 반영하지 않는다. P/D 속도는 독립 실험으로 구하고 실제 trace로 검증한다. 동일 GPU 8장에 대해 colocated 8 replicas와 PDD 3P+5D, 4P+4D, 5P+3D를 비교한다. 다른 TP라면 replica의 GPU 수를 반영한다.

### Fabric의 용량 한계

128Ki main NVFP4 payload ~0.861 GB/request. 10 req/s라면 평균 8.61 GB/s를 요구한다. 1M에서 ~6.44 GB/request, 10 req/s라면 64.4 GB/s. 400 Gbit/s NIC의 명목 단방향 상한은 50 GB/s이므로 단일 NIC로는 후자를 지속 처리할 수 없다. multi-rail, request locality, cache hit를 고려하되 nominal bandwidth를 실제 aggregate throughput으로 간주하지 않는다.

## 실험 순서: 기능을 한 번에 켜지 않는다

| 단계 | 실험 | 다음 단계 진입 조건 |
|---|---|---|
| 0 | colocated, TP1, text, MTP off | 정상 결과 및 baseline metric |
| 1 | PDD, 동일 TP와 cache dtype | state parity, transfer 성공, abort cleanup |
| 2 | NVFP4 + FP8 index | quantized baseline과 동등 품질 및 안정성 |
| 3 | prefix cache cold/warm | hit/miss 및 경계별 결과 일관성 |
| 4 | MTP | acceptance, rollback, 재시도 검증 |
| 5 | TP2/4, hetero TP, EP | state sharding 및 통신 안정성 |
| 6 | 장문/혼합 open-loop load | 동일 SLO goodput과 tail 개선 |

**운영 관찰 지점:** ingress queue, P queue, P processing, transfer queue, D admission, D iteration, output stream, cleanup. TTFT와 ITL을 분리하고 queueing과 service time도 따로 기록한다. TTFT가 좋아졌다고 transfer stall이 사라진 것은 아니다. 첫 토큰을 P에서 전송하는 구현에서는 handoff 지연이 첫 ITL에 나타날 수 있다.

### 최종 결정표

| 실측 결과 | 판단 |
|---|---|
| PDD가 ITL p99를 낮추지만 GPU당 goodput 감소 | SLO 위반 비용을 감안한 정책적 tradeoff |
| Colocated chunked prefill이 모든 SLO 충족, goodput 우세 | PDD 도입 불필요 |
| PDD가 동일 GPU 수에서 SLO goodput 및 tail 모두 우세 | PDD 채택 후보 |
| Transfer 또는 hybrid cache correctness 실패 | 성능과 무관하게 도입 중단 |

<details><summary>연습 · 동일 총 GPU를 요구하는 이유는?</summary>

분리 배치에서 더 많은 GPU를 쓰면 단순히 capacity 증가로 latency가 개선될 수 있다. 아키텍처 효과만 비교하려면 GPU 수, 모델 revision, sampling, workload, cache 조건과 SLO를 고정해야 한다.

</details>
