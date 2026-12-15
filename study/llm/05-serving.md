# 05. 모델 수학에서 GPU 시스템까지

[목차](README.md) · [GPU Architecture](../gpu-architecture/README.md) · [Serving Optimization](../llm-serving-optimization/README.md)

## 1. 연산량과 메모리량은 별개다

[m,k]×[k,n] GEMM은 약 2mkn FLOPs. 모델 weight의 주요 연산을 active parameters P_a로 근사하면 F≈2P_a/token. embedding lookup, output head, attention score, state update, MoE router 등을 분리할 때 정확도가 높아진다. 전체 weight footprint는 total parameters와 dtype, scales/metadata, replication에 의존한다.

일반 dense GQA 모델에서 decode step의 query 한 개당 QK+AV는 대략 4Hq d T FLOPs/layer. 기존 KV에서 Hkv d T에 비례하는 데이터를 읽는다. GQA는 KV head를 줄이지만 query attention 연산도 동일 비율로 감소한다고 단정할 수 없다.

## 2. Roofline을 직접 유도

~~~math
I=F/B,\quad P_{bound}=\min(P_{peak},BW\cdot I)
~~~

F는 FLOPs, B는 이동 bytes, BW는 bytes/s, I는 FLOPs/byte. kernel의 arithmetic intensity가 낮으면 memory bandwidth ceiling, 높으면 compute ceiling에 가까워질 수 있다.

![이론 roofline](assets/roofline.svg)

예시 GPU: 1 PFLOP/s, 2 TB/s라면 ridge point=500 FLOPs/byte. 실제 모델/정밀도/hardware의 측정값이 아니다. 여러 계층의 memory hierarchy와 interconnect, overlap, launch overhead를 고려하면 단순 roofline이 모든 latency를 설명하지 않는다.

## 3. KV cache, state, paging

일반 GQA logical KV는 2LTHkvdb. KV block allocation은 연속 물리 공간이 아닌 block 단위 재사용/할당을 가능하게 한다. PagedAttention은 이러한 cache management와 attention을 연결한다. 동일 prefix를 재사용하면 prefill work를 줄일 수 있다. block rounding, hashing, eviction, cache dtype, cache group을 고려한다.

Hybrid model은 attention layers의 KV와 recurrent layer의 state가 섞인다. recurrent state에는 per-token KV 식을 적용하면 안 된다. speculative rollback 및 prefix caching은 state snapshot 정책을 확인한다.

## 4. Prefill, Decode, Speculation

Prefill은 긴 prompt의 큰 GEMM 및 attention을 처리한다. Decode는 매 step에서 작은 batch로 weight 및 KV/state를 읽을 수 있다. 전형적 workload에서 prefill은 compute-heavy, decode는 bandwidth-heavy인 경향이 있지만 batch, context, MoE, quantization, hardware에 따라 달라진다.

Continuous batching은 요청이 종료될 때까지 고정 batch를 유지하는 대신 step 단위로 작업을 합친다. Chunked prefill은 긴 prompt를 나눠 decode의 tail latency 간섭을 줄일 수 있다.

Speculative decoding은 draft가 후보 token을 제안하고 target이 검증한다. exact sampling 계열은 적절한 acceptance/rejection으로 target distribution을 유지할 수 있다. 속도는 acceptance rate, draft/verify cost, batch와 scheduler에 의존한다. [상세 교재](../speculative-decoding/README.md).

## 5. Distributed inference

| 방식 | 분할 대상 | 대표 통신 |
|---|---|---|
| TP | 행렬/heads | all-reduce, all-gather |
| PP | layer | stage send/recv |
| DP | 요청/복제 | replica routing |
| EP | experts | token dispatch/combine (all-to-all 등) |
| CP/DCP | context/cache 처리 | 구현별 KV/partial attention collective |

실제 collective는 weight layout과 엔진에 따라 다르다. TP 크기가 Hkv보다 크면 KV head replication이 생길 수 있다. EP는 active parameter가 적어도 expert weight placement와 all-to-all을 요구할 수 있다.

## 6. Disaggregation과 SLO

~~~mermaid
flowchart LR
    R["Router"] --> P["Prefill pool"]
    P -->|"KV / state transfer"| D["Decode pool"]
    D --> C["Client"]
~~~

P/D 분리는 workload별 자원 allocation과 interference를 줄일 수 있으나 transfer, synchronization, failure, backpressure가 생긴다. VLM은 encoder를 추가로 분리할 수 있다. [VLM](../../models/vlm/README.md).

예 400 MiB cache를 effective bandwidth 20 GB/s로 전송하면 순수 bytes/BW≈21ms. 실제 latency는 metadata, queue, transport, device staging을 포함한다. stage마다 SLO와 load가 다른 경우 total tok/s만으로 비교하지 않는다.

## 7. 최종 모델 비교 worksheet

1. model config와 revision, engine revision, tokenizer를 고정한다.
2. prompt/output length 분포, cache hit, image/agent/tool 비율을 기록한다.
3. layer type별 FLOPs, total/active params, KV/state 및 workspace를 계산한다.
4. HBM, interconnect, host preprocessing, CPU와 GPU profiler를 관찰한다.
5. TTFT/ITL/E2E p50/p95/p99, failures, throughput, goodput을 산출한다.
6. 동일 GPU 수 또는 동일 비용 기준에서 비교한다.

[Serving optimization](../llm-serving-optimization/README.md)과 [vLLM source audits](../../vllm/README.md)로 실제 구현까지 내려간다.
