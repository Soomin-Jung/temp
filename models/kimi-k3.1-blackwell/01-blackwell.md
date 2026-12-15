# 01. Blackwell Ultra — 물리적 연산 상한부터

[목차](README.md) · [다음: 모델 구조](02-model.md)

## 1. GPU가 실제 수행하는 일

CPU가 커널을 launch하면 GPU의 SM에 thread block이 배치된다. Warp는 32개 thread의 실행 단위이며, Tensor Core는 행렬 조각의 multiply-accumulate를 가속한다. CUDA core의 scalar FLOPs와 Tensor Core peak는 서로 다른 경로다.

```mermaid
flowchart LR
  CPU -->|launch| GPU
  subgraph GPU
    HBM["HBM: weights / KV / activations"] <-->|L2 traffic| L2
    L2 <-->|tiles| SM
    subgraph SM
      SRAM["Shared memory / registers"]
      TMA["TMA: async tile movement"]
      TC["Tensor Core: MMA"]
      TMEM["Tensor memory: MMA operands/results per instruction"]
      SRAM --> TC
      TMA --> SRAM
      TC <--> TMEM
    end
  end
  GPU <-->|NVLink/NVSwitch| Peer["Peer GPU"]
```

TMA는 데이터 이동과 계산을 overlap할 수 있도록 한다. Blackwell의 tcgen05 계열은 TMEM 등 전용 자원을 활용한다. 위 그림은 개념도이며 실제 operand 위치와 지원 shape는 PTX instruction별로 다르다. GPU utilization 100%는 Tensor Core peak 100%가 아니다. occupancy도 active warp 비율일 뿐 useful FLOPs와 동일하지 않다.

## 2. HGX B300 사양을 올바르게 해석

[공식 HGX 사양](https://www.nvidia.com/en-eu/data-center/hgx/) 기준, decimal 단위. 아래는 8-GPU 수치를 나눈 값이다.

| 지표 | 1 GPU | 8 GPU | 48 GPU |
|---|---:|---:|---:|
| HBM3e 명목 | 270 GB | 2.16 TB | 12.96 TB |
| HBM bandwidth | 7.7 TB/s | 61.6 TB/s | 369.6 TB/s |
| FP4 dense | 13.5 PFLOP/s | 108 | 648 |
| FP8/FP6 dense | 4.5 PFLOP/s | 36 | 216 |
| BF16/FP16 dense | 2.25 PFLOP/s | 18 | 108 |
| FP4 sparse | 18 PFLOP/s | 144 | 864 |
| FP8 sparse | 9 PFLOP/s | 72 | 432 |

NVLink GPU-to-GPU 명목 1.8 TB/s는 양방향 합계로 이해하고 unidirectional payload bandwidth와 구분한다. 48-GPU 합산 대역폭은 독립 GPU가 동시에 로컬 HBM을 사용할 때의 합이지, 한 GPU가 원격 HBM을 그 속도로 읽는다는 뜻이 아니다. GB300 NVL72 결과를 HGX B300의 inter-node IB 결과로 대입하지 않는다.

> [!WARNING]
> 명목 GB와 CUDA에서 보이는 GiB를 혼합하지 말 것. 270e9 bytes는 약 251.46 GiB이다. 실제 usable VRAM은 장비 및 driver에서 조회한다. 벤더 표의 sparse/dense 각주를 먼저 확인한다.

## 3. 부동소수점: 왜 FP4가 어려운가

normalized floating-point 값의 일반식:

$$
x=(-1)^s 2^{e-b}(1+m/2^p)
$$

subnormal, zero, NaN 및 saturation은 format마다 별도로 정의된다. exponent bit가 많으면 dynamic range, mantissa bit가 많으면 상대 정밀도에 유리하다.

| format | sign/exponent/mantissa | 관점 |
|---|---|---|
| BF16 | 1/8/7 | FP32와 유사한 exponent 범위 |
| FP16 | 1/5/10 | 더 높은 mantissa, 작은 범위 |
| FP8 E4M3 | 1/4/3 | 상대적으로 정밀한 FP8 |
| FP8 E5M2 | 1/5/2 | 상대적으로 넓은 FP8 범위 |
| FP6 | 1/2/3 또는 1/3/2 | Blackwell 저정밀 경로 |
| FP4 E2M1 | 1/2/1 | 양의 절댓값 0, 0.5, 1, 1.5, 2, 3, 4, 6 |

공유 scale로 block의 표현 범위를 조절한다.

$$
q_i=Q(x_i/s_b),\quad \hat x_i=s_bq_i,\quad \epsilon_i=x_i-\hat x_i
$$

| format | block | scale | 이상적인 bytes/value |
|---|---:|---|---:|
| MXFP4 | 32 | E8M0 | 0.5 + 1/32 = 0.53125 |
| MXFP8 | 32 | E8M0 | 1 + 1/32 = 1.03125 |
| NVFP4 | 16 | E4M3 + tensor scale | 0.5 + 1/16 = 0.5625 + tensor overhead |

```mermaid
flowchart TB
  X["High precision tensor"] --> A["Partition into blocks"]
  A --> B["Choose scale per block"]
  B --> C["Quantize elements to E2M1"]
  C --> D["Pack 2 values per byte"]
  B --> E["Store scale metadata"]
  D --> F["Scaled MMA or dequantize path"]
  E --> F
```

NVFP4의 별도 global scale은 block scale의 표현 범위를 보완한다. 실제 학습/추론에서 outlier, clipping, scale rounding이 오차를 만든다. QAT는 양자화 오차를 학습 과정에서 반영하고 PTQ는 이미 학습된 weight를 변환한다. W4A8은 저장 weight 4bit, activation 8bit라는 계약이지, accumulation 및 output까지 4/8bit라는 의미가 아니다. K3.1은 routed expert MXFP4, 나머지 BF16 checkpoint이며 runtime activation quantization과 GEMM backend를 따로 확인한다.

예제: 32개 원소를 FP4로 표현하면 16B + scale 1B = 17B. BF16 64B 대비 3.76배 압축. 실제는 padding, tile alignment, metadata가 더해진다.

## 4. Roofline Model

행렬 곱 A[M,K] × B[K,N]의 FLOPs는 2MKN, 한 번씩만 읽고 쓴다는 이상적 traffic은

$$
D=MKb_A+KNb_B+MNb_C,\qquad I=2MKN/D
$$

$$
P_{\mathrm{attainable}}\le \min(P_{\mathrm{peak}}, B_{\mathrm{HBM}} I)
$$

$$
I_{\mathrm{ridge}}=P_{\mathrm{peak}}/B_{\mathrm{HBM}}
$$

B300에서 ridge point는 FP4 약 1,753 FLOP/B, FP8 약 584, BF16 약 292. 작은 M에서 큰 weight를 읽는 decode는 낮은 arithmetic intensity, 큰 M에서 weight 재사용이 되는 prefill은 높은 intensity를 가질 가능성이 있다.

```mermaid
flowchart LR
  A["Small batch: low weight reuse"] --> B["HBM bound candidate"]
  C["Larger batch: higher reuse"] --> D["Compute bound candidate"]
  B --> E["Measure bytes + kernel time"]
  D --> E
  E --> F{"Communication or launch dominant?"}
  F -->|Yes| G["Roofline alone insufficient"]
  F -->|No| H["Compare achieved FLOPs and BW"]
```

MoE는 batch 전체가 아니라 expert별 token count가 중요하다. M=128, E=896, k=16의 균등 라우팅 평균은 128×16/896≈2.29 rows/expert. 작은 grouped GEMM 때문에 GPU 전체 batch가 커도 연산 효율이 낮을 수 있다. 실제 분포와 tile utilization을 측정해야 한다.

<details>
<summary>연습 및 해설</summary>

- BF16 1GB를 HBM 7.7TB/s에서 읽는 하한? 약 0.13ms.
- FP4 peak와 FP8 peak를 더해서 단일 kernel 성능이라고 해도 되는가? 아니다. 해당 instruction 경로와 execution overlap을 확인해야 한다.
- MoE routing sparse를 2:4 sparse FLOPs에 대입할 수 있는가? 아니다. 전자는 expert 선택이고 후자는 특정 weight layout의 구조적 sparsity이다.
</details>

출처: [HGX](https://www.nvidia.com/en-eu/data-center/hgx/), [CUDA guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/), [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/), [NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference).
