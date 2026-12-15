# 05. 실험실 — benchmark, profiling, cost, 운영 합격 기준

[이전](04-serving.md) · [목차](README.md) · [실험 기록](experiment-template.md)

## 1. 계측 환경부터 고정

```bash
nvidia-smi -L
nvidia-smi -q
nvidia-smi topo -m
nvidia-smi nvlink -s
lscpu
numactl --hardware
ibstat
ibv_devinfo
python -c 'import torch; print(torch.__version__,torch.version.cuda); print(torch.cuda.get_device_properties(0))'
vllm --version
vllm serve --help > vllm-serve-help.txt
```

위 명령은 설치된 도구에 따라 일부 없을 수 있다. driver, GPU clocks/power, ECC, PCIe, NIC/NUMA, GDRDMA 및 firmware를 기록한다. nccl-tests all_reduce_perf, alltoall_perf(해당 빌드 지원 시)와 RDMA perftest를 사용해 size sweep한다. intra/inter-node, rank mapping, bidirectional vs unidirectional bandwidth를 분리한다.

폐쇄망이라면 model/draft revision, image digest, wheel hashes, config, tokenizer, remote code, license를 검토한 뒤 mirror한다. trust-remote-code를 승인되지 않은 코드에 적용하지 않는다.

## 2. Baseline

공식 [B300 recipe](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro?hardware=b300)에서 해당 image digest와 serve command를 저장한다. 다음은 단순화한 비교군 예제로, 실제 image의 CLI와 required flags를 검증한 뒤 사용한다.

```bash
vllm serve /models/Kimi-K3.1-Pro \
  --tensor-parallel-size 8 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 131072 \
  --max-num-seqs 16 \
  --trust-remote-code \
  --enable-auto-tool-choice \
  --tool-call-parser kimi_k3 \
  --reasoning-parser kimi_k3
```

위 경로는 예시이며 spec/EP/DCP/host offload 없이 기본 모델의 동작을 분리하기 위한 시작 후보이다. exact flags 및 parser names는 현재 recipe, local help 확인 후 사용. 131072은 초기 실험 제한이지 모델 자체 context 한도가 아니다.

### 기능 검증

- [ ] non-stream/stream, cancellation, timeout, usage, finish_reason
- [ ] tool call / tool result round-trip, reasoning parser, structured output
- [ ] Unicode, multilingual, long prompt, repeated identical request
- [ ] visual input은 text-only와 별도 실험
- [ ] 동일 sampling 조건의 quality set, long retrieval, tool schema validity
- [ ] spec real verification, 저정밀 cache accuracy 회귀
- [ ] 1M context는 품질/메모리/timeout을 별도 확인

## 3. 실험 행렬

| Stage | 변수 | 고정하는 것 | 판단 |
|---|---|---|---|
| A | TP8 baseline | model revision, prompt set | 기능과 기본 성능 |
| B | DCP 1/2/4/8 | dtype, same batch | capacity vs ITL |
| C | EP off/on | DCP 고정 | expert distribution, TTFT |
| D | FP8 vs NVFP4 latent; index FP8/MXFP4 | parallelism | capacity/accuracy |
| E | graph / low-latency backend | shape, batch | launch/step |
| F | draft 0/2/4/7 (지원값만) | real verification | acceptance / goodput |
| G | MBT 2K/8K/16K/32K; max seq sweep | fixed backend | queue/preemption |
| H | 6 aggregate vs 2P4D vs 3P3D | 동일 48 GPU | SLO goodput |
| I | 24h+ soak, failure injection | candidate | stability |

순차 실험으로 큰 영향을 파악한 뒤 B×C, B×D, E×F, G×H 같은 interaction을 추가한다. 각 run warmup과 steady measurement를 분리하고 동일 seed 및 arrival trace로 최소 3회 비교한다.

## 4. Workload matrix

| 유형 | input | output | prefix hit |
|---|---:|---:|---|
| Interactive | 1K–8K | 128–1K | cold/warm |
| Coding | 32K–128K | 1K–4K | cold/warm |
| Long retrieval | 128K–1M | 128–2K | cold |
| Multi-turn agent | variable, growing | variable | session reuse |
| VLM | image shape/count 별도 | variable | encoder cache 별도 |

합성 workload는 공개/생성 prompt로 만들고 tokenizer 기준 길이를 확인한다. 실제 서비스 workload는 승인된 비식별 통계만 별도 환경에서 사용한다. closed-loop concurrency와 open-loop arrival rate를 구분하고, burst와 long-tail을 재현한다.

## 5. Profiling — 수치에서 원인으로

```mermaid
flowchart TD
  M["SLO miss / throughput plateau"] --> Q{"Queue rises?"}
  Q -->|Yes| S["Scheduler / admission / CPU"]
  Q -->|No| G{"GPU timeline"}
  G --> H["HBM bandwidth / cache gather"]
  G --> C["Tensor Core compute / expert GEMM"]
  G --> N["NCCL / all-to-all / IB"]
  G --> L["Kernel launch gap / graph fallback"]
  G --> K["KV allocation / transfer"]
  H --> E["Single-variable change and remeasure"]
  C --> E
  N --> E
  L --> E
  K --> E
```

| 도구 | 관측 대상 |
|---|---|
| Prometheus/vLLM | TTFT/ITL, waiting/running, preemption, cache hit, tokens |
| DCGM | power, clocks, SM activity, memory activity, link traffic, ECC |
| Nsight Systems | CPU→GPU launch, NCCL timeline, idle gaps, overlap |
| Nsight Compute | kernel roofline, achieved bandwidth, occupancy, tensor utilization |
| NCCL tests | message size별 collective latency / busbw |
| RDMA tests | P/D transfer network lower bound |

```bash
# 별도 격리 실험에서만; profiler 권한과 overhead 확인
nsys profile --trace=cuda,nvtx,osrt -o kimi-trace <controlled-launch-command>
ncu --set roofline -o kimi-kernel <small-repro-command>
```

위 placeholder는 실제 command로 치환한다. profiler가 성능을 교란할 수 있으므로 정상 benchmark run과 profiling run을 분리한다. NCU metric set은 설치 버전에서 확인한다.

## 6. Goodput과 경제성

TTFT = first token arrival − request arrival. ITL은 token 간 지연 (stream chunk coalescing 시 token-level 측정에 유의). TPOT = (last−first)/(output tokens−1). p99는 개별 request/stream observation의 분포에서 구하고 pod별 p99를 평균하지 않는다.

$$
Q_{\rm goodput}=\frac{\sum_{i\in\mathcal S} (P_i+O_i)}{T\,N_{\rm GPU}}
$$

S는 미리 선언한 SLO를 모두 만족하며 성공한 요청 집합. input/output 각각 보고하고 cached input과 uncached input은 분리한다. synthetic acceptance 기반 throughput은 production goodput과 구분한다.

예제: 가상의 64 GPU 기준 20M TPM이라는 가상 정책값은 48 GPU에서 같은 per-GPU 기준 15M TPM. 같은 총량을 목표로 하면 64/48=1.333배 per-GPU 효율이 필요하다. rate limit은 실측 처리량이 아니며, 동일 요청 길이/캐시/품질/지연 조건 없이 경쟁 성능을 주장할 수 없다.

$$
C_{1M}=\frac{C_{\rm hour}\,10^6}{3600Q_{\rm cluster,eff}}
$$

C_hour는 depreciation + electricity + cooling + host/network allocation + operations. effective throughput는 idle 포함 관측 창의 실제 token/s로 계산한다. 이미 idle을 포함했다면 utilization을 다시 곱하지 않는다.

$$
E_{\rm token}=\frac{\int_{t_0}^{t_1}\sum_gP_g(t)dt}{N_{\rm completed\ tokens}}
$$

GPU power만 측정한 값과 facility power/PUE 포함 값을 구분. cache hit token이 분모에 포함되는지 표기한다.

## 7. Production gate

| gate | 통과 조건 (예시 정책, 현장 합의 필요) |
|---|---|
| Correctness | tool/schema/long retrieval 품질 regression 허용치 이내 |
| Performance | fixed SLO에서 baseline보다 goodput 증가 |
| Stability | OOM, fatal CUDA, NCCL hang, state leak 없이 soak |
| Recovery | process/node/transfer failure 후 capacity 및 request cleanup |
| Operability | dashboard, alert, runbook, rollback, version inventory |

가장 빠른 구성보다 가장 높은 **동일 품질·SLO 하의 지속 가능한 goodput**을 선택한다. 성능 변화가 오차 범위 안이면 더 단순한 배포를 유지한다.

<details>
<summary>구술 평가 질문</summary>

1. 왜 MXFP4 모델이 BF16 peak의 영향을 받는가?
2. 왜 TP8+DCP8에서 cache capacity가 늘지만 ITL이 악화될 수 있는가?
3. 왜 1M context에서 index key scan이 중요한가?
4. EP routing histogram에서 무엇을 측정해야 하는가?
5. synthetic speculative acceptance와 real acceptance가 다른 이유는?
6. PDD 이후 p99 ITL이 개선됐으나 TTFT가 증가하면 어떤 정책을 선택할 것인가?

답은 각 장의 식과 자신의 profiling evidence로 설명한다.
</details>
