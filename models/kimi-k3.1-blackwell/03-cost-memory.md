# 03. FLOPs, HBM traffic, VRAM — 숫자를 직접 유도한다

[이전](02-model.md) · [목차](README.md) · [다음](04-serving.md)

## 1. FLOPs ledger

MAC=2 FLOPs. 단순 2P는 선형 weight가 token당 한 번 사용되는 경우의 근사다. embedding lookup, attention history, recurrent state, sampling, vision, quantization 및 padding을 정확히 반영하지 못한다.

| 항목 | token당 주요 FLOPs (유도) |
|---|---|
| routed expert | 2 × 92 × 16 × 3 × 3584 × 3072 |
| router linear | 2 × 92 × 7168 × 896 |
| latent down/up | 2 × 92 × 2 × 7168 × 3584 |
| shared | 2 × 92 × 3 × 7168 × shared intermediate 총폭 |
| dense first layer | 2 × 3 × 7168 × dense intermediate |
| KDA recurrent core | O(69 × heads × key_dim × value_dim) |
| DSA index dot products | 2 × 24 × 32 × 128 × L |
| DSA attention main | O(24 × heads × min(L,2048) × effective dimensions) |
| LM head | 2 × 7168 × vocab_size (logits 위치당) |

shared intermediate 총폭과 attention projection은 checkpoint tensor shape을 조사하여 채운다. 모델 전체 104B active → 208 GFLOP/token은 선형 연산 규모 추정으로만 사용한다. routed expert만큼은 직접 계산 가능하다.

$$
P_E=3(3584)(3072)=33,030,144
$$

$$
F_R=2P_E(16)(92)=97,240,743,936\ \mathrm{FLOP/token}
$$

전체 routed weight 수는 P_E×896×92≈2.723T. MXFP4의 이상적인 저장량은 약 1.447TB (scale 포함, padding 제외). 2.8T 전체를 0.5B씩 곱한 값은 정확한 checkpoint 크기가 아니다.

## 2. Mixed precision roofline 예제

가정: routed FLOPs만 FP4 dense peak, 208G-97.24G 나머지는 BF16 dense peak에 놓는 단순화. 실제 W4A8 kernel의 유효 peak를 확인해야 하며 각 단계가 serial하게 실행된다는 조건이다.

$$
t_{\rm ideal}=\frac{97.24\cdot10^9}{48\cdot13.5\cdot10^{15}}+
\frac{110.76\cdot10^9}{48\cdot2.25\cdot10^{15}}
$$

약 1.176 microseconds/token의 aggregate compute service demand, 약 850k token/s 또는 51M TPM의 낙관적 모델값. 이는 사용자 ITL이 아니며 현실의 목표도 아니다. 모든 GPU가 peak에서 완벽히 분할된 workload를 연속 수행한다고 가정하고 history cost 등을 무시했다.

실제로는 kernel별 실행 경로, HBM, collective, launch, scheduling이 필요하다. 각 phase에서 overlap을 고려하고 rank 중 최대 시간을 본다.

$$
t_{\rm step}\gtrsim\max(t_{\rm compute},t_{\rm memory},t_{\rm comm})
$$

의존적인 kernel의 시간은 합산하되 overlap이 있다면 중복 합산하지 않는다.

### MoE weight traffic

균등 독립 routing 가정에서 batch B tokens가 한 layer에서 접근하는 서로 다른 expert 수의 기댓값:

$$
U(B)=E[1-(1-k/E)^B]
$$

B=1 → 16; B=32 → 약 393; B=128 → 약 807. 실제 expert 빈도와 reuse는 router trace를 측정한다. batch가 커지면 expert weight를 여러 token에 재사용할 가능성이 증가하지만 expert routing의 불균형과 padding이 손실을 만든다.

## 3. DSA memory traffic과 cache capacity를 구분

[공식 vLLM 블로그](https://vllm-project.github.io/2026/11/04/kimi-k31-pro.html)에서 공개한 packed format의 수치로 계산:

| 24 layers | MLA bytes/layer/token | Index bytes | total bytes/token |
|---|---:|---:|---:|
| FP8/FP8 | 576 | 132 | 16,992 |
| NVFP4/FP8 | 352 | 132 | 11,616 |
| NVFP4/MXFP4 | 352 | 68 | 10,080 |

TP에서 replicated per rank인 경우이다. KDA state, block padding, metadata 제외. NVFP4/MXFP4는 FP8 대비 per-token storage 40.68% 절감.

decode에서 한 query의 ideal read traffic:

$$
D_{\rm DSA}(L)=24[L b_I+\min(L,2048)b_C]
$$

dense MLA와의 layer당 비교:

| L | Dense MLA (FP8) | DSA (FP8/FP8) | 비율 |
|---:|---:|---:|---:|
| 2,048 | 1,179,648 B | 1,449,984 B | 123% |
| 32,768 | 18,874,368 B | 5,505,024 B | 29.2% |
| 1,048,576 | 603,979,776 B | 139,591,680 B | 23.1% |

이는 algorithmic read bytes이지 실제 HBM counter가 아니다. cache reuse, paging, indexer intermediate, collective 및 access pattern이 영향을 준다. DSA가 긴 context에서 유리하다는 이유가 수치로 드러난다.

## 4. 실제 rank별 메모리 예산

$$
M_{\rm free,r}=uM_{\rm usable,r}-M_{\rm weights,r}-M_{\rm graph,r}-M_{\rm activation,r}-M_{\rm comm,r}-M_{\rm draft,r}-M_{\rm misc,r}
$$

[가설] 270 decimal GB, checkpoint 1.56 TB를 8등분, runtime 12 GB, u=0.90이면 243−195−12=36GB/rank. 이때 36e9/16992≈2.12M tokens/rank가 순수 FP8 token cache 상한이다. KDA state 등의 비용 때문에 실제 capacity는 낮아질 수 있다. 특히 rank별 replicated weights가 다르면 균등 분할 자체가 성립하지 않는다.

```mermaid
flowchart TB
  M["Rank usable VRAM"] --> W["Resident model weights"]
  M --> A["Peak activation / workspace"]
  M --> G["CUDA graphs / collective / draft"]
  M --> K["Packed cache pool"]
  M --> H["Unallocated safety headroom"]
  K --> C["MLA latent + index keys"]
  K --> S["KDA recurrent state / snapshots"]
  K --> P["Block alignment / metadata"]
```

$$
M_{\rm token,state,r}\approx \frac{C\,b_{\rm token}}{D}+
\sum_{s=1}^{B} n_{\rm snapshot,s} M_{\rm KDA,state,r}+M_{\rm padding,r}
$$

C는 resident logical tokens, D는 DCP factor. KDA state는 실제 head partition 및 snapshot 정책을 사용한다. hybrid packed block planner는 이 항목들을 같은 block pool로 관리할 수 있어 위 식은 독립 할당을 뜻하지 않는 개념적 예산이다. 가장 작은 rank의 capacity가 제한한다.

## 5. DCP의 정확한 softmax 결합

Context partition j에서 local maximum m_j, denominator l_j, weighted value numerator o_j를 계산한다고 하자.

$$
m=\max_jm_j,\quad l=\sum_j e^{m_j-m}l_j
$$

$$
o=\frac{\sum_j e^{m_j-m}o_j}{l}
$$

이렇게 하면 전 context를 복제하지 않고도 global attention을 계산할 수 있다. DSA는 각 rank에서 local top-k 후보를 구해 global top-k를 정확하게 합친 뒤 sparse attention을 수행해야 한다. DCP=8이면 이상적으로 replicated latent/index를 1/8씩 보유하지만 collective, alignment, KDA 등의 비용 때문에 실효 capacity는 8배가 아니다.

```mermaid
flowchart LR
  Q["Query"] --> A["Rank 0: context slice"]
  Q --> B["Rank 1: context slice"]
  Q --> C["Rank 7: context slice"]
  A --> T["Global top-k merge"]
  B --> T
  C --> T
  T --> S["Local attention + stable reduction"]
  S --> O["Global output"]
```

[공개 실측] B300 8-GPU 공식 recipe에서 FP8 cache TP8 약 2.6M, DCP8 약 18.5M tokens로 보고된다. 같은 batch에서 DCP decode step이 느려질 수 있다. 더 많은 session을 받아 goodput이 올라갈 때만 채택한다. GB300 결과는 별도 기록한다.

## 6. 실측 절차

- [ ] 모델 로드 직후, graph capture 직후, peak serving의 rank별 free/allocated memory 기록
- [ ] vLLM startup log의 weights/activation/cache profiling 및 block count 기록
- [ ] u=0.85/0.90/0.92/0.94를 단계별 검증; 0.95+는 장시간 stress와 재시작 여유를 확인한 후
- [ ] context 8K/32K/128K/512K/1M, concurrency 증가에 따른 preemption 및 OOM 기록
- [ ] NVFP4 latent와 MXFP4 index를 별도 변수로 다루고 장문 retrieval/quality 재검증

> [!CAUTION]
> gpu-memory-utilization은 예약/예산 설정이지 OOM을 막는 보장이나 물리 VRAM 증설이 아니다. 실제 VRAM bytes와 모델 파일/allocator memory를 혼동하지 않는다.

[계산기](tools/budget.py) · [공식 recipe](https://recipes.vllm.ai/moonshotai/Kimi-K3.1-Pro)
