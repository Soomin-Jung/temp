# 04 · FLOPs, 메모리, GPU 성능 모델

> **Qwen4 Inference Engineering · 제3판**  
> [학습 지도](../README.md) · [근거 및 검증 범위](06-reference.md)

## 9. 실제 토큰당 FLOPs: 항목별 계산

단위 GFLOP=10^9. 텍스트 main model 1 token, no MTP, no vision encoder. 아래는 bias 없는 projection의 정확한 shape 기반 MAC 근사와 알고리즘 근사를 구분한다. 구현 차이/패딩/softmax/norm/quantization을 모두 계수한 hardware executed FLOPs가 아니다.

| 항목 | 계산식 | GFLOP/token |
|---|---|---:|
| routed+shared expert GEMMs | 2×40×9×3×2048×512 | 2.2649 |
| MoE router | 2×40×2048×256 | 0.04194 |
| GDN QKV/Z/A/B/output | 2×30×2048×(8192+4096+64+4096) | 2.0211 |
| GDN depthwise conv | 2×30×8192×4 | 0.00197 |
| QSA Q(+gate)/K/V/O | 2×10×2048×(8192+512+512+4096) | 0.54526 |
| LM head | 2×2048×248320 | 1.01712 |
| GDN recurrence (근사) | 30×32×128×128×7 | 0.11010 |
| QSA index dot | 10240×floor(t/4) | 길이 의존 |
| QSA selected QK+AV | 163840×k(t) | 길이 의존 |
| Gated residual (80 sublayers + final mixer) | 2×[80×(2×8192×256+8192×4)+2×8192×256] | 0.68472 |
| Indexer QK projection | 2×10×2048×(4+1)×128 | 0.02621 |
| PLE key/value projection + depthwise conv | 2×2048×(8192+2048)+2×8192×4 | 0.04201 |
| Shared expert gate | 2×40×2048 | 0.00016 |
| Norm, elementwise gates, softmax, selection 등 | 별도 | 미계수 |

GDN recurrence의 7계수: state decay 1, K^T S matvec 약2, rank1 update 약2, Q^T S 약2 FLOPs per state cell. delta subtraction/multiply와 L2 normalization, nonlinear gate 등 제외. QSA Q projection은 gated Q를 포함한 2×Hq×dh 가정으로 계산한다. 소스 및 checkpoint shape를 확인해 다른 경우 수정한다.

**계수된 fixed subtotal ≈6.75555 GFLOPs/예측 위치** (LM head 포함). Qwen4 Transformers 실제 공개 구현의 gate/indexer/PLE matrix shape까지 직접 대조했다 (02단원 소스 위치 참조). Norm, softmax, elementwise gate, hash, top-k, quant/dequant, padding 등은 제외되므로 hardware executed FLOPs 확정값이 아니다. 실제 checkpoint inventory와 호출 횟수는 audit 실습으로 검증한다. active parameter가 embedding lookup, router, LM head, gated residual의 포함 여부를 설명하지 않으므로 단순 2×3B는 정확하지 않다.

| Context t | index dot GF | sparse QK/AV GF | 계수된 합 GF (approx) |
|---:|---:|---:|---:|
| 1024 | 0.00262 | 0.16777 | 6.926 |
| 8192 | 0.02097 | 0.33554 | 7.112 |
| 32768 | 0.08389 | 0.33554 | 7.175 |
| 131072 | 0.33554 | 0.33554 | 7.427 |
| 262144 | 0.67109 | 0.33554 | 7.762 |
| 1048576 | 2.68435 | 0.33554 | 9.775 |

표는 t가 4의 배수이고 index score를 전부 계산하는 단순 모델. 실제 짧은 길이 경로에서 indexer를 생략할 수 있다. 1M에서 index가 다시 비용을 증가시키는 현상이 핵심이다.

Prefill T개 위치에서 Σ fixed_body + Σ index/selected_attention + 필요한 LM head 위치만 계산한다. 위 fixed subtotal에서 LM head 1.01712 GF를 빼고 T배 한 뒤, 마지막 head 1개와 길이 의존 합을 더한다. GDN chunkwise 실제 연산과 미계수 항목은 별도. Prefix hit H일 경우 새로 수행하는 위치는 H+1…T (cache 복원 비용 별도). Output O개는 보통 prefill 첫 출력 이후 O-1회 decode; speculative verification 및 draft FLOPs는 별도 회계한다.

---

## 10. KV cache, GDN state 및 실제 HBM capacity

### 10.1 정확한 payload 공식

QSA main KV: Ls×2(K,V)×Hkv×Dh×t×b = 10×2×2×256×t×b.
BF16=20,480 bytes/token =20 KiB/token. FP8=10 KiB/token (scale 제외). NVFP4 ideal value-only=5120 B/token, illustrative scale-inclusive=5760 B/token.

Indexer compressed keys: Ls×floor(t/4)×1×128×b_idx = 640 B/token (BF16), 320 B/token (FP8) asymptotic. partial block 처리에 필요한 history/padding 추가. GDN recurrent 60 MiB/sequence (FP32), conv logical history 1.40625 MiB BF16. PLE state, MTP extra QSA layer, allocation pages, intermediate state snapshots, quant metadata 및 prefix caching은 별도. 아래는 main-only 논리 모델.

| t (tokens) | BF16 KV + BF16 index + GDN/conv GiB | NVFP4 (0.5625 B) + FP8 index + GDN/conv GiB |
|---:|---:|---:|
| 1024 | 0.0801 | 0.0658 |
| 8192 | 0.2211 | 0.1064 |
| 32768 | 0.7045 | 0.2455 |
| 131072 | 2.6381 | 0.8022 |
| 262144 | 5.2162 | 1.5443 |
| 1048576 | 20.6850 | 5.9975 |

수치는 논리 payload 근사, NVFP4 scale 가정 명시. 공식 vLLM blog [2]는 1M context 약 8 GiB라고 보고한다. main-only 가정 결과 ~6 GiB를 실측 8 GiB와 동일시하면 안 된다. MTP cache, scale/padding, hybrid cache grouping, backend별 index/state layout 등 차이의 원인을 engine allocation에서 확인해야 한다. 1M의 10층 main BF16 KV만은 정확히 20 GiB.

고정 state가 NVFP4+FP8 증가분과 같아지는 길이는 약 64.4 MB/6080≈10.6K tokens. 짧은 context에서는 GDN state가 전체 cache의 상당 부분을 차지한다. 요청 수 N에 비례하는 state이고 prefix snapshot/spec rollback의 추가 상태도 존재할 수 있다.

### 10.2 GPU별 capacity

M_budget=GPU_total×gpu_memory_utilization - resident weights - runtime workspace - CUDA graph - other allocations. 실제 KV budget은 엔진 profiling으로 결정된다. N_max≈floor(M_budget/cache_per_seq(t))의 단순식은 main-only 상한; 여러 길이의 sum, block rounding 및 각 cache group의 제약을 확인한다. max_model_len은 길이 제한, max_num_seqs는 scheduling 제한, max_num_batched_tokens는 한 iteration 토큰 제한이지 모두 memory allocation 자체와 동일하지 않다.

예: 모델 및 runtime 제외 후 cache budget이 한 replica 전체에서 80 GiB라고 가정. 128Ki context BF16 ~2.64 GiB→약30개, NVFP4 main payload ~0.80→약99개. 실제 엔진의 할당 효율을 반영하면 더 낮을 수 있다. TP=2/4로 바꾼다고 메모리가 무조건 1/TP가 되지 않는다. QSA KV heads=2라서 TP>2에서 KV replication이 발생할 수 있다. indexer head=1의 replication, GDN V head sharding, residual gate/embedding/MTP 배치도 확인. head sharding의 경우 per-GPU KV head 수는 최소 1개일 수 있다.

### 10.3 상태 검증

vLLM에서 KVCacheSpec / FullAttentionSpec / MambaSpec (실제 클래스 이름은 버전 확인), hybrid cache manager가 생성한 cache groups 및 tensor shapes를 확인한다. logical cache bytes, allocated bytes, active bytes, transferred bytes를 분리한다. Prefix cache hit가 있는 경우 GDN state boundary 및 index partial-block 복원도 맞아야 한다. 동일 prefix에 대해 cold vs cached 결과의 logit 차이를 측정한다.

---

## 11. GPU Roofline, batch 및 parallelism

GPU peak compute P(FLOP/s), bandwidth BW(B/s), arithmetic intensity I=F/B(FLOP/B). 이상적 throughput bound=min(P,BW×I). latency 하한=max(F/P,B/BW); 독립적으로 overlapped되지 않는 통신/launch는 추가된다. GEMV에서는 weight 2 B당 대략 2 FLOPs라 BF16 I≈1, batch GEMM은 같은 weights를 여러 token에 재사용해 I를 높인다. MoE에서는 expert별 batch size와 union coverage를 사용해야 한다. QSA indexer는 긴 길이에서 compressed keys scan의 compute와 bandwidth가 증가한다. GDN은 고정 state read/write를 하므로 per-request memory traffic이 크다. PLE는 host memory gather가 포함된다.

정확한 GPU 성능 모델: dtype별 tensor-core compute (dense/sparse 수치 구분), BF16/FP8/FP4 kernel availability, FP32 state update 및 vector reduction, HBM bytes, inter-GPU bytes를 분리한다. 예를 들어 effective compute 1 PFLOP/s와 7 GFLOP/token만으로 약 143k token/s라는 compute-only 상한은 얻지만, 절대 실측 throughput 예측값이 아니다. 4.8 TB/s HBM을 예시로 60 MiB state read+write만 고려해도 ~38k token/s의 독립 bandwidth ceiling이 생긴다. 실제 weights, cache, activations 및 통신이 더해진다.

TP/EP를 늘리면 per-GPU 연산과 weight memory를 줄일 수 있지만 collective/dispatch 증가, 작은 GEMM 비효율, KV 복제, host table의 NUMA 등이 발생한다. TP1이 가능한 모델이라면 TP2/4보다 DP 여러 replica가 유리할 수 있다. 긴 context나 높은 concurrency를 위해 TP를 써야 할 수도 있다. GPU별 지원 kernel을 확인하고 단일 GPU부터 확장한다.

---

## 12. MTP / speculative decoding

일반 autoregression은 토큰 하나씩 target model을 실행한다. MTP는 추가 학습된 draft layer가 여러 후보 token을 제안하고 target이 한 번의 batched verification으로 검증한다. Qwen4 공식 config는 MTP layer=1, vLLM 공개 예제는 draft 3 tokens를 제안한다. draft depth와 MTP layer 수는 같은 개념이 아니다. Greedy에서는 target 결과와 일치하는 prefix를 승인하고, sampling에서는 올바른 acceptance/rejection correction을 사용해야 원본 target 분포를 유지한다. 실제 acceptance rate와 rollback이 throughput을 좌우한다.

단순 cost model: 한 cycle에서 평균 emitted tokens E[A], target verify time T_v, draft T_d, overhead T_o라면 output rate E[A]/(T_v+T_d+T_o). 일반 decode 대비 개선 여부는 E[A]> (T_v+T_d+T_o)/T_base. verification은 여러 query positions를 처리하고 recurrent state를 speculative rollback할 필요가 있어 메모리와 계산이 증가한다. QSA index reuse가 비용을 줄일 수 있지만 정확한 방식은 backend 확인. LM head merge 이후 draft/target 일치율 재검증.

---

## 먼저 한 토큰의 연산을 한 행렬씩 세어 본다

Qwen4의 GDN 한 층을 예로 들어 보자. hidden의 길이 2048에 대해 Q/K는 각각 $16\times128=2048$, V는 $32\times128=4096$개 출력이 필요하다. 따라서 fused QKV projection의 weight shape는 $[8192,2048]$이고, 1 token당 $2\times8192\times2048=33,554,432$ FLOPs.

| Projection | Shape (out,in) | 1 position FLOPs |
|---|---|---:|
| QKV | [8192,2048] | 33,554,432 |
| Z output gate | [4096,2048] | 16,777,216 |
| A,B scalar gates (각각) | [32,2048] | 131,072 ×2 |
| Out | [2048,4096] | 16,777,216 |
| 한 GDN 층 합계 | — | 67,371,008 |
| 30개 GDN 층 | — | 2,021,130,240 |

여기에는 convolution과 recurrent update가 들어 있지 않다. FP32 state 행렬 $[32,128,128]$의 각 element당 약 7 FLOPs (decay 1, memory read 내적 2, rank-one 갱신 2, query read 내적 2)라서 30층 약 110.1M FLOPs를 별도 계수한다. 정확한 scalar 연산 개수에서는 길이 n의 dot product가 $n$번 곱셈과 $n-1$번 덧셈이므로 2n-1이다. 이 교재는 GEMM/FMA 통상 기준 2n으로 계산한다.

QSA도 동일하다. Q projection은 query 4096개와 output gate 4096개를 함께 생성해 width 8192, K/V는 각각 512, O 입력은 4096. 따라서 $2\times2048\times(8192+512+512+4096)\times10=545,259,520$. QK/AV와 indexer의 길이 의존 연산은 이 합계 밖이다.

## 성능 계산의 3개 장부

| 장부 | 단위 | 질문 |
|---|---|---|
| Compute | FLOPs | 어떤 수학 연산을 얼마나 수행하는가? |
| Residency | bytes | GPU와 host에 무엇을 상주시켜야 하는가? |
| Traffic | bytes/iteration | 매 iteration에 실제 어디서 얼마를 읽고 쓰는가? |

Residency가 60 GB라는 이유로 매 토큰 60 GB를 읽는 것은 아니다. FLOPs를 FP8 peak로 나눈 값도 wall-clock latency가 아니다. GPU는 dtype별 kernel, memory hierarchy, launch, communication 등 제약이 다르다.

## Prefill 연산량: decode 식을 적분하는 이유

계수된 fixed body $f_b=6.755549184-1.01711872=5.738430464$ GFLOPs/position (GDN recurrence를 대입한 근사). LM head는 기본적으로 마지막 예측 위치 1회다.

$$F_{prefill}(T)\approx T f_b+f_{head}+\sum_{t=1}^{T}[F_{idx}(t)+F_{sparse}(t)]$$

위 식은 **GDN prefill kernel의 실제 FLOPs가 아니라 reference recurrence 기반 추정**이다. $T=4n$일 때 $\sum_{t=1}^{T}\lfloor t/4\rfloor=2n^2-n$; $T$가 2048 이상일 때 선택 budget에 도달하더라도 partial block을 고려해야 한다. 실행 스크립트는 floor/rem를 그대로 합산한다.

### BF16 KV와 recurrent state: 1M 비교

| 구성 (비교용 동일 GQA shape) | Cache |
|---|---:|
| 가상의 40층 Full GQA, BF16 | 80 GiB |
| Qwen4 10층 QSA K/V, BF16 | 20 GiB |
| Qwen4 10층 QSA K/V, NVFP4 payload+scale 가정 | 5.625 GiB |
| FP8 compressed index | 0.3125 GiB |
| FP32 GDN + BF16 conv | 0.05997 GiB |

즉 80→20 GiB는 **attention layer 감소**, 20→5.625 GiB는 **KV quantization** 덕분이다. Sparse selection 자체는 K/V 저장량을 2048 tokens로 낮추지 않는다. 공식 vLLM 보고 8 GiB와 위 main-only 합 약 6 GiB의 차이는 실제 cache allocator와 layout을 조사할 대상이다. 공식 수치가 어느 세부 항목을 얼마나 포함하는지는 확인하지 않았으므로 차이의 원인을 확정하지 않는다.

## Decode HBM traffic 모델: 선택된 KV와 전체 index scan

메모리에서 한 번씩 읽는 이상적인 traffic의 예시:

$$M_{KVread}=10\times2\times2\times256\times k(t)\times b_{KV}$$

$$M_{idxread}=10\times\lfloor t/4\rfloor\times128\times b_{idx}$$

$$M_{GDNrw}=2\times60\ \mathrm{MiB}$$

1M NVFP4/FP8에서 main KV selected read는 약 11.25 MiB, index scan은 320 MiB, GDN read/write 120 MiB. 이들을 합하면 약 451 MiB/step(activation, weight, metadata, duplicated reads 제외). 128Ki에서는 index scan이 40 MiB다. **용량의 지배항과 traffic의 지배항이 다를 수 있다.** 단, head별 재읽기, tile 정렬 및 cache locality에 따라 실제 HBM bytes는 달라진다.

## 종합 예제 · 128Ki prompt + 2Ki output 한 건의 비용

**조건:** text-only, prefix hit 없음, MTP off, output 2048 tokens, FP32 recurrent state, NVFP4 KV + FP8 index. 본 교재의 유효 FLOP 근사식을 그대로 사용한다.

| 작업 | 산출값 |
|---|---:|
| Prefill (131,072 positions + LM head 1회) | 817.81 TFLOPs |
| Decode (첫 출력 이후 2,047 positions) | 15.21 TFLOPs |
| Prefill / decode 총 수학적 연산량 비율 | 53.8배 |
| P/D handoff 논리 cache payload | 0.861 GB (0.802 GiB) |
| 전송 하한 (실효 25 GB/s 가정) | 34.5 ms |

Prefill의 수학적 작업량이 훨씬 큰데도 decode가 E2E latency의 큰 비중을 차지할 수 있다. Prefill은 많은 position을 batched GEMM으로 실행하는 반면 decode는 sequential iterations이고 weight/state/launch 비용이 반복된다. 예를 들어 2047회의 iteration이 각각 3 ms라면 decode만 6.141 s다(가상 latency). 따라서 **FLOPs 비율을 GPU 배분 비율로 쓰면 안 된다.**

재현: `python scripts/cost.py --context 131072 --prefill`. Decode 총량은 스크립트의 `model(c)`에서 반환하는 `fixed`와 `cost(t)`로 t=131073…133119를 합산한다. PDD 적용 여부는 [05단원](05-serving.md)의 GPU/SLO 고정 비교로 판단한다.

## GPU 배치 예제: H100 · H200 · B300

| GPU (SXM 기준) | 명목 HBM | 최대 HBM bandwidth |
|---|---:|---:|
| H100 | 80 GB | 3.35 TB/s |
| H200 | 141 GB | 4.8 TB/s |
| B300 | 288 GB | 최대 8 TB/s |

출처: [NVIDIA HGX Reference Architecture](https://docs.nvidia.com/reference-architectures/hgx-ai-factory/components), [H100/H200/B200 표](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components). 실제 사용 가능한 용량은 nvidia-smi 및 vLLM profiling으로 확정한다.

예: H200, FP8 checkpoint model 39.7 GB, PLE host offload, memory utilization 0.9, runtime reserve 10 GB라는 가정.

$$M_{cache}=141\times0.9-39.7-10=77.2\ GB\approx71.9\ GiB$$

128Ki NVFP4 main-only 0.802 GiB/sequence로 약 89개, 1M 공식 보고 8 GiB/sequence로 약 8개가 단순 용량 상한이다. 실제 concurrency는 hybrid cache group 및 runtime workspace, SLO, scheduler limit을 고려하면 낮아질 수 있다. 공식 39.7 GB를 실제 GPU 할당과 동일시하지 않는다.

### MoE weight traffic과 batch

한 expert의 BF16 weight는 6 MiB. batch $B$의 균일 routing 기대 union $U(B)$에 대해

$$M_{expert}(B)\approx40[U(B)+1]\times6\ \mathrm{MiB}$$

예시 B=1에서 약 2.11 GiB/iteration, B=32에서 약 38.5 GiB/iteration. B=32에서 token당 약 1.2 GiB로 weight reuse 효과가 생긴다. 단, 여기에는 non-expert weights와 반복 읽기 및 FP8 scale 등이 포함되지 않는다.

## Roofline을 숫자로 유도한다

GPU가 연산량 $F$를 처리하는 데 걸리는 최소 compute 시간은 $F/P$이고, HBM으로부터 $M$ bytes를 읽고 쓰는 시간은 $M/BW$이다. 두 작업이 이상적으로 완전히 겹쳐도 시간이 더 긴 작업보다 빨리 끝날 수 없다.

$t_{\min}=\max\left(\frac{F}{P},\frac{M}{BW}\right),\qquad I=\frac{F}{M},\qquad I_*=\frac{P}{BW}.$

$I<I_*$이면 bandwidth 상한이 먼저 도달하고, $I>I_*$이면 compute 상한이 먼저 도달한다. 단일 BF16 $2048\times2048$ weight는 8 MiB, token 하나의 GEMV는 약 8.39 MFLOPs. 이상적으로 weight만 한 번 읽는다면 intensity는 약 1 FLOP/byte다. 128 tokens를 같은 weight로 batched GEMM하고 한 번만 읽는다면 약 128 FLOP/byte로 증가한다. 실제 activation traffic과 tile reload는 이를 낮춘다.

가상 GPU의 $P=1$ PFLOP/s, $BW=4$ TB/s라면 ridge point는 250 FLOP/byte다. 이 수치는 특정 H200의 모든 dtype 성능을 의미하지 않는다. 현실에는 dtype별 roofline이 여러 개 있고 kernel launch/collective/CPU 병목은 단순 roofline 바깥에 있다.

## TP/EP 통신: 바이트부터 계산

Ring all-reduce에서 rank당 이상적인 송신량은 $2(p-1)/p\times M$ (M은 각 rank의 full reduction tensor bytes). 실제 알고리즘은 topology 및 collective 구현에 따라 다르다. TP2에서 [B,2048] BF16 output reduction 하나는 rank당 $4096B$ bytes. 80개 sublayer마다 동일 reduction이 있다고 단순 가정하면 $327680B$ bytes/iteration; 실제 GR, MoE 및 fused collectives는 다를 수 있다.

EP token dispatch는 remote expert 선택 수에 비례하고 combine return도 발생한다. 동일 token이 여러 expert를 향하므로 1 token당 hidden vector 하나만 이동한다고 가정하면 안 된다. NVLink, PCIe, IB의 실효 bandwidth와 latency를 각각 측정한다.

> [!CAUTION]
> H200/B300의 tensor-core peak에 GDN FP32 state update, index top-k, sampling까지 모두 나눠 throughput을 계산하지 않는다. 특히 작은 batch는 launch 및 CPU overhead가 큰 비중을 차지한다.

## 공식 성능 수치 읽는 법

vLLM Day-0 공개 benchmark는 단일 B300에서 FP8, MTP-3, 권장 sampling 및 특정 SPEED-Bench workload로 514 output tokens/s/request(동시성 1)를 보고한다. 이것은 다른 prompt 길이, GPU, concurrency, MTP off에서 재현된다고 가정할 수 없다. 같은 발표에서 kernel launch gap, GPU-side metadata update, sampling 병렬화, programmatic dependent launch 최적화를 설명한다. 작은 active 모델의 속도는 FLOPs만이 아니라 engine overhead도 결정한다.

<details><summary>연습 · 128Ki에서 KV 저장량과 KV 읽기량의 비율은?</summary>

BF16 main KV 전체 2.5 GiB, 2048 selected tokens 기준 약 40 MiB. 비율 64배. 단, 실제 gather 및 index scan, GDN state 등은 별도다.

</details>
