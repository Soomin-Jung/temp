# 06 · 실습, 원천 자료 및 검증

> **Qwen4 Inference Engineering · 제3판**  
> [학습 지도](../README.md) · [근거 및 검증 범위](06-reference.md)

## 15. 실습 A: config-driven 계산기 (표 재현)

아래는 Python 표준 라이브러리만 쓰는 계산기. 실제 모델 config.json을 받아 수정할 수 있다. FLOPs는 위에서 계수한 항목만; 실행 시간이 GPU benchmark는 아니다.

```python
import json, math, sys
c = json.load(open(sys.argv[1]))["text_config"]
d, v = c["hidden_size"], c["vocab_size"]
L = c["num_hidden_layers"]
Ls = c["layer_types"].count("full_attention")
Lg = L - Ls
hq, hkv, dh = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
gk, gv = c["linear_num_key_heads"], c["linear_num_value_heads"]
dk, dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
E, K = c["num_experts"], c["num_experts_per_tok"]
ff, shared = c["moe_intermediate_size"], c["shared_expert_intermediate_size"]
ih, ik, idim = c["indexer_n_heads"], c["indexer_kv_heads"], c["indexer_head_dim"]
ratio, budget = c["indexer_compress_ratio"], c["indexer_budget"]
conv = c["linear_conv_kernel_dim"]
qkv = 2*gk*dk + gv*dv
gdn_proj = 2*Lg*d*(qkv + gv*dv + 2*gv + gv*dv)
moe = 2*L*3*d*(K*ff + shared)
router = 2*L*d*E
qsa_proj = 2*Ls*d*(2*hq*dh + 2*hkv*dh + hq*dh)
head = 2*v*d
gdn_rec = 7*Lg*gv*dk*dv
gdn_conv = 2*Lg*qkv*conv
hc, rank = c["hc_count"], c["hc_lowrank"]
wide = hc*d
ple_dim = c["ple_embed_dim"]
ple_layers = len(c["ple_layer_ids"])
gr = 2*(2*L*(2*wide*rank + wide*hc) + 2*wide*rank)
idx_proj = 2*Ls*d*(ih+ik)*idim
ple = ple_layers*(2*ple_dim*(wide+d) + 2*wide*c["ple_conv_kernel_size"])
shared_gate = 2*L*d
fixed = (moe + router + gdn_proj + qsa_proj + head + gdn_rec + gdn_conv
         + gr + idx_proj + ple + shared_gate)
state = Lg*gv*dk*dv*4
conv_state = Lg*qkv*(conv-1)*2
def cost(t):
    blocks, rem = divmod(t, ratio)
    selected = min(blocks, budget//ratio)*ratio + rem
    return 2*Ls*ih*idim*blocks, 4*Ls*hq*dh*selected
def cache(t, kv_bytes=2, idx_bytes=2):
    blocks = t//ratio
    return (Ls*2*hkv*dh*t*kv_bytes
            + Ls*blocks*ik*idim*idx_bytes + state + conv_state)
def prefill(t, hit=0, logits_positions=1):
    assert 0 <= hit <= t
    # reference sum; chunked GDN and omitted projections are not modeled
    return ((fixed-head)*(t-hit)+head*logits_positions
            +sum(sum(cost(i)) for i in range(hit+1,t+1)))
print("fixed subtotal GFLOPs:", fixed/1e9)
for t in (1024,8192,32768,131072,262144,1048576):
    idx, attn = cost(t)
    print(t, "idx GF", round(idx/1e9,4), "attn GF", round(attn/1e9,4),
          "total GF", round((fixed+idx+attn)/1e9,4),
          "BF16 GiB", round(cache(t)/2**30,4),
          "NVFP4+FP8 GiB", round(cache(t,0.5625,1)/2**30,4))
```

실행: python cost.py /path/to/Qwen4-35B-A3B/config.json. FP4 bytes는 illustrative scale-inclusive 가정. cache 계산에 실제 vLLM block spec 및 allocator overhead를 추가하라.

---

## 16. 실습 B: checkpoint를 읽어 정확한 행렬 inventory 만들기

모델 전체를 GPU에 load할 필요 없이 safetensors header만 읽는다. 파일 내용은 수정하지 않는다. index에 없는 별도 PLE/vision/MTP 파일도 탐지하기 위해 전체 safetensors를 열거한다. 어떤 tensor가 어떤 layer에 속하고 token당 몇 번 호출되는지는 소스와 대응해야 한다. 단순 전체 parameter 합은 FLOPs가 아니다. FP8 scale tensors는 parameter/weight count에서 별도 분류.

```python
import json, pathlib, struct, math, sys
root = pathlib.Path(sys.argv[1])
seen = set()
for p in sorted(root.rglob("*.safetensors")):
    with p.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        if size > 100_000_000:
            raise ValueError(f"Unexpected header length: {p}")
        hdr = json.loads(f.read(size))
    for name, item in hdr.items():
        if name == "__metadata__":
            continue
        dims = item["shape"]
        start, end = item["data_offsets"]
        key = (str(p.relative_to(root)), name)
        if key in seen:
            raise ValueError(key)
        seen.add(key)
        print(p.name, name, item["dtype"], dims,
              math.prod(dims), end-start, sep="\t")
```

출력 TSV에서 layer별 matrix 분류: attention q/k/v/o 및 gate, GDN in_proj/out_proj, router, expert gate_up/down, shared expert, gated residual read/write lowrank, PLE projection/conv, indexer projection, head, vision, MTP. 2×prod(shape)는 dense matrix가 한 번 활성될 때만 적용; expert 3D tensor는 selected expert slice만, embedding은 lookup row만, packed quant tensor는 원래 logical shape 사용. head와 embedding 508,559,360 elements 각각을 찾아 tie 설정과 일치 확인. 전체 weight bytes와 GPU residency 구분. merge 전후 동일 key inventory 및 target tensor만 changed 검증.

---

## 19. 자가 평가 및 풀이

1. 왜 35B model에 110GB 이상의 BF16 checkpoint가 가능한가? → 35B 외 PLE 20B 및 MTP 등을 더한 전체 checkpoint이기 때문. 저장량과 active GEMM 분리.
2. KV heads 2에서 TP4가 KV를 1/4로 나누는가? → 최소 head replication 및 layout 제약으로 무조건 성립하지 않는다.
3. QSA top2048인데 1M KV가 필요한가? → 다음 query의 선택 대상이 바뀌므로 과거 전체를 유지한다.
4. GDN의 60MiB는 token당인가? → sequence당 FP32 recurrent state main 30층의 합. conv 및 rollback 별도.
5. Qwen4에서 128Ki context BF16 cache는? → main KV 2.5 GiB + index 0.078125 GiB + state/conv ~0.05997 GiB = 약2.638 GiB.
6. LM head merge는 W'=BA인가? → W'=W+(alpha/r)BA. BF16 rounding 및 quantization 차이 확인.
7. 2×A3B가 FLOPs 확정값인가? → 아니다. attention, gate, state, head 위치 수, indexer, embedding lookup, MTP, vision 등의 비용이 다르다.
8. 왜 QSA index 비용이 1M에서 커지는가? → 압축했지만 전체 block score scan을 수행하는 모델에서는 query당 block count가 길이에 비례.
9. PDD를 언제 선택? → 동일 GPU 비용과 SLO에서 colocated/chunked baseline을 이기는 goodput 및 tail 개선이 transfer/duplicate model 비용보다 클 때.
10. MTP draft 3개면 3배 빨라지는가? → acceptance, verify cost, rollback, draft overhead로 결정된다.

---

## 20. 원천 논문 및 자료 읽기 순서

- Transformer [10] → FlashAttention [11] → GQA [12] → RoPE [13]: 기본 attention·메모리·position.
- Linear attention [14] → DeltaNet 및 Gated DeltaNet [5] → Qwen3.8-Next 설계 [3]: 압축 상태 및 chunkwise.
- Switch Transformer [15] → Qwen 설계 [3]: sparse expert routing 및 balance.
- LoRA [16] 및 adapter [6]: rank decomposition, ridge 기반 logit correction.
- PagedAttention [17] → DistServe [18] → vLLM docs [7][9]: memory paging 및 P/D disaggregation.
- Speculative decoding [19] → MTP [20]: draft/verify 원리.
- Qwen4 config [1] + 공식 vLLM [2] + HF blog [21]: 위 기술이 실제로 어떻게 조합되는지 검증.

### 참고 문헌 및 원본 링크

[1] Qwen4 official config: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json (조회 당시 a356675), model card https://huggingface.co/Qwen/Qwen4-35B-A3B  
[2] vLLM Day-0 support, 2026-12-04: https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b  
[3] Qwen3.8-Next technical report, architecture lineage: https://arxiv.org/abs/2608.30320 ; https://www.alibabacloud.com/blog/qwen3-8-flash-next-a-new-architecture-towardsultimate-cost-efficiency_603501  
[4] Transformers generated Qwen4 code: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py  
[4b] Architecture predecessor modular source: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modular_qwen4_exp.py  
[5] Gated Delta Networks: https://arxiv.org/abs/2412.06464  
[6] LPFchan multilingual LoRA: https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA ; https://lost.plus/qwen4-lora?lang=en  
[7] NIXL compatibility: https://docs.vllm.ai/en/latest/features/nixl_connector_compatibility/  
[8] vLLM supported models: https://github.com/vllm-project/vllm/blob/main/docs/models/supported_models.md  
[9] vLLM disaggregated prefill: https://docs.vllm.ai/en/stable/features/disagg_prefill/  
[10] Attention Is All You Need: https://arxiv.org/abs/1706.03762  
[11] FlashAttention: https://arxiv.org/abs/2205.14135  
[12] GQA: https://arxiv.org/abs/2305.13245  
[13] RoFormer: https://arxiv.org/abs/2104.09864  
[14] Transformers are RNNs / linear attention: https://arxiv.org/abs/2006.16236  
[15] Switch Transformers: https://arxiv.org/abs/2101.03961  
[16] LoRA: https://arxiv.org/abs/2106.09685  
[17] PagedAttention: https://arxiv.org/abs/2309.06180  
[18] DistServe: https://arxiv.org/abs/2401.09670  
[19] Fast Inference from Transformers via Speculative Decoding: https://arxiv.org/abs/2211.17192  
[20] Better & Faster Large Language Models via Multi-token Prediction: https://arxiv.org/abs/2404.19737  
[21] HF Qwen4 launch: https://huggingface.co/blog/qwen4

---

## 21. 검증 상태와 남은 불확실성

공식 config, release 자료, GDN/MLP reference implementation, NIXL generic compatibility 및 LoRA 설명에 근거하여 작성했다. 실제 checkpoint 전체 tensor header를 읽지 않았다. gated residual, index projections, PLE projections는 실제 Qwen4 Transformers 공개 구현의 shape를 직접 대조했지만 실제 checkpoint inventory 일치 및 vLLM QSA cache packing은 미검증이다. 운영 GPU에 접근하지 않았으므로 throughput/latency 및 Qwen4-specific PDD 지원 여부는 실험이 필요하다. 계산기는 교육용 논리 모델로 제공하며, 실측값을 대신하지 않는다. 실제 adapter revision 및 merge 스크립트는 확인되지 않았으므로 merge가 성공했다고 단정하지 않는다. 문서에서 명시적으로 선택한 기본 비교 기준은 text-only, MTP off, main cache, BF16 state 및 illustrative NVFP4 scale이다.

---

## 실행 가능한 실습 파일

- [cost.py](../scripts/cost.py): 표준 라이브러리만 사용하며 기본 config, 사용자 config, context, cache dtype, concurrency 및 approximate prefill 옵션을 제공한다.
- [inventory.py](../scripts/inventory.py): 로컬 checkpoint header를 읽어 TSV를 출력한다.

```bash
cd models/qwen4-35b-a3b
python scripts/cost.py --context 8192 131072 1048576 --sequences 32 --kv nvfp4 --index fp8 --prefill
python scripts/cost.py /path/to/config.json
python scripts/inventory.py /path/to/checkpoint > inventory.tsv
```

## 교재 읽기 원칙

원문 링크는 근거 확인용이지 필수 선수 학습이 아니다. 먼저 00단원에서 공통 표기와 수학을 읽고, 01~05의 작은 예제를 종이 위에서 계산한 뒤 실제 config 차원을 대입한다. 검증할 때만 공식 원문 및 source line을 연다. 논문과 코드가 표현하는 행렬의 방향이 다를 수 있으므로 transpose와 shape를 우선 확인한다.

## 근거의 수준

| 표기 | 의미 |
|---|---|
| Config | 공식 공개 config에서 직접 확인한 차원 및 설정 |
| Reference | 공개 구현이나 계열 설계에서 읽은 연산; 실제 weight inventory 대조 필요 |
| Derived | 명시한 가정 및 수식으로 계산 |
| Reported | 외부 발표의 측정치; 자체 재현하지 않음 |
| Measured | 운영 환경에서 직접 검증한 값 — 본 교재에는 없음 |

FLOPs 및 cache 표는 Derived. Gated residual 및 PLE의 세부 projection shape는 실제 Qwen4 Transformers reference에서 재확인했다. 공식 8 GiB/1M 및 B300 속도는 Reported. Config의 ple_layer_ids=[2]는 실제 DecoderLayer의 layer_idx+1 조건으로 1-based 두 번째 layer임을 확인했다.

## 명확한 미검증 범위

- 실제 GPU checkpoint의 safetensors tensor inventory, tensor precision 및 shape.
- 운영 vLLM의 QSA/indexer/PDD/MTP/PLE state layout 및 cache allocator.
- 사용자가 병합한 adapter revision, target tensor, merge script, 실제 출력 품질.
- 운영 GPU의 kernel별 HBM traffic, 실효 RDMA bandwidth 및 TTFT/ITL.

교재는 공개 자료를 통해 직접 계산하는 법을 가르친다. 위 내용을 실측한 것처럼 제시하지 않는다.
