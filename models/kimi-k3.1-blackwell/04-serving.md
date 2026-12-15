# 04. 분산 추론과 vLLM — 어느 경계를 어떻게 분할하는가

[이전](03-cost-memory.md) · [목차](README.md) · [다음](05-lab.md)

## 1. Parallelism의 의미

| 방식 | 나누는 대상 | 대표 비용 |
|---|---|---|
| TP | layer 내부 행렬/head | layer별 collective |
| EP | expert weight/dispatch | all-to-all, imbalance |
| PP | layer 구간 | activation send/recv, pipeline bubble |
| DP | 요청/배치 | replica weight 또는 MoE DP-EP coupling |
| DCP | attention context/cache | global top-k, softmax reduction |
| PDD | prefill/decode 역할 | cache/state transfer, duplication, queue |

TP8+DCP8은 64개 GPU를 의미하지 않는다. 동일 TP group 내부에서 context를 분할한다. TP+EP도 구현에 따라 같은 ranks를 공유한다. 실제 rank layout, supported size 및 combination을 recipe/코드로 확인한다.

TP ring allreduce에서 rank당 송신량은 ideal 2(p−1)/p×payload (수신도 별도)이고, 단계별 latency/알고리즘과 링크 경합이 더해진다. EP dispatch/return의 naive 전체 routed activation bytes/token/layer는 2krb (local route 및 compression 제외). k=16,r=3584,b=2이면 229,376B. 이 값은 payload이며 실제 wire traffic이 아니다.

```mermaid
flowchart LR
  T["Tokens on local ranks"] --> D["Dispatch: all-to-all"]
  D --> E0["GPU 0 experts"]
  D --> E1["GPU 1 experts"]
  D --> E7["GPU 7 experts"]
  E0 --> C["Combine: all-to-all"]
  E1 --> C
  E7 --> C
  C --> O["Output on origin ranks"]
```

## 2. vLLM의 실제 계약: 2026-12-16 snapshot

| 기능 | 공개 확인 | 주의 |
|---|---|---|
| K3.1 | v0.35.0 release의 Blackwell/MI355X 지원 | 실제 image digest 고정 |
| DCP | 공식 B300 profile | 동일 batch latency와 capacity 교환 |
| Low-latency decode | CuTe DSL specialized path | V2 runner 및 graph 조건 |
| EP | MegaMoE 기반 profile | rank별 expert imbalance, 조합 제한 |
| DSpark | 공식 draft/profile | real acceptance, state replay |
| PDD | packed hybrid cache transfer | connector·버전·TP/DCP 조합 검증 |
| NVFP4 cache | 공식 옵션 | long-context accuracy 별도 |
| Host KV offload | 일부 tuned profile | host RAM/NUMA/PCIe bandwidth |

[release](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) 및 [recipe](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro) 참조. 0.35.0 기본 CUDA 13.2.1 계열로 이동했으므로 driver minimum, CUDA compatibility, PyTorch/NCCL/FlashInfer ABI를 확인한다. 공식 recipe의 검증 image는 일반 release와 같지 않을 수 있다. 지원 여부와 production reliability를 분리한다.

## 3. source-code archaeology

아래는 경로를 찾는 방법이지 해당 tag의 파일/함수 이름을 검증 완료했다는 선언이 아니다. 소스와 설치 package가 일치하도록 commit hash를 기록한다.

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
git checkout v0.35.0
git rev-parse HEAD
git grep -inE 'kimi_k31|kimi_k3|KimiK3' -- vllm
git grep -inE 'indexer_kv_dtype|nvfp4_fp8_ds_mla|prims_ts|DeepSelect' -- vllm
git grep -inE 'decode_context_parallel_size|cp_kv_cache_interleave_size' -- vllm
git grep -inE 'RecoverSSM|replayssm|dspark' -- vllm
git grep -inE 'WAITING_FOR_REMOTE_KVS|MooncakeConnector|NixlConnector' -- vllm
git grep -inE 'FULL_DECODE_ONLY|FULL_AND_PIECEWISE|MegaMoE' -- vllm
```

추적 목표: model config → model class → attention/FFN backend dispatch → cache specification → scheduler → runner → kernel → KV connector. source path, line number, commit, 해당 조건을 표에 기록한다.

```mermaid
sequenceDiagram
  participant API as API server
  participant S as Scheduler
  participant K as KV block manager
  participant R as Model runner
  participant G as GPU kernels
  API->>S: Request / token budget
  S->>K: Allocate or reuse pages
  K-->>S: Block table
  S->>R: Scheduled tokens and metadata
  R->>G: Prefill or decode execution
  G-->>R: Logits / state update
  R-->>S: Sample / acceptance result
  S-->>API: Stream token(s)
```

## 4. CUDA Graph과 speculative path

Graph replay는 반복 launch overhead를 줄인다. capture shape마다 memory pool을 소비하고, shape이 범위를 벗어나면 eager fallback이 발생할 수 있다. speculative decoding은 target iteration당 검증하는 rows가 대략 B(1+draft count)까지 늘어난다. draft time + verify time / accepted output tokens를 baseline decode와 비교한다.

$$
\mathrm{speedup}\approx\frac{A\,t_{\rm baseline}}{t_{\rm draft}+t_{\rm verify}+t_{\rm rollback}}
$$

A는 iteration당 실제 출력된 token 수. 높은 concurrency에서 target batch가 이미 효율적이면 spec 이득이 작아질 수 있다.

## 5. PDD: hybrid state의 전송 계약

```mermaid
sequenceDiagram
  participant R as Router
  participant P as Prefill worker
  participant D as Decode worker
  R->>P: Prompt
  P->>P: Build MLA + index + KDA state
  P-->>R: Transfer handle / metadata
  R->>D: Decode request
  D->>P: Fetch matching packed blocks
  P-->>D: RDMA payload
  D->>D: Validate and install cache/state
  D-->>R: Decode stream
```

P→D에는 MLA latent만 아니라 index keys, recurrent state 및 prefix/position metadata가 호환되어야 한다. packed block layout, cache dtype, model revision, request ID, TP/DCP sharding, connector handshake를 확인한다. NIXL 기존 경험을 그대로 적용할 수 있다고 가정하지 않는다. Mooncake 공식 recipe를 control candidate로 사용한다. 전송 실패/timeout/abort 시 양쪽 block release와 remote-wait 해제를 반드시 테스트한다.

전송 lower bound는 payload bytes / measured goodput + setup latency. prefix locality, cache hit, IB shared bottleneck, sender/receiver sharding에 따라 달라진다.

## 6. 48 GPU 예시 (6 × HGX 8 GPU 가정)

```mermaid
flowchart TD
  R["Router"] --> A["A: 6 independent TP8 nodes"]
  R --> B["B: PDD"]
  R --> C["C: cross-node parallelism candidate"]
  B --> P["P: 2 or 3 nodes"]
  B --> D["D: 4 or 3 nodes"]
  P -->|RDMA state transfer| D
  C --> X["Only after topology and scale tests"]
```

A부터 구축하고 topology, DCP, EP, spec 순으로 통제 실험. B는 p99 ITL 개선이 transfer 및 중복 weight 비용을 상쇄하는지 검증. C는 scale-up보다 inter-node collective가 유리하다는 근거가 있을 때만 선택한다.

P/D node 수는 workload에서 도출한다. arrival rate λ, uncached input p, output o, node별 sustainable P/D throughput q_P,q_D라면

$$
n_P q_P > \lambda p,\quad n_D q_D > \lambda o
$$

단일 평균이 아닌 분포와 SLO headroom을 고려한다. 한 node의 실패 시 degraded mode도 산정한다.

> [!IMPORTANT]
> 모든 레시피의 flags를 한꺼번에 활성화하지 말 것. official baseline → 단일 변경 → 상호작용 실험 → rollback 가능한 배포 순서로 접근한다.
