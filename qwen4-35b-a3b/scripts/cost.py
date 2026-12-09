#!/usr/bin/env python3
"""Qwen4 main-only logical FLOPs and cache model (not measured GPU cost).
Run without config for the published reference dimensions, or pass config.json.
"""
import argparse
import json
import math

REFERENCE = dict(hidden_size=2048,vocab_size=248320,num_hidden_layers=40,
    layer_types=["linear_attention"]*30+["full_attention"]*10,
    num_attention_heads=16,num_key_value_heads=2,head_dim=256,
    linear_num_key_heads=16,linear_num_value_heads=32,
    linear_key_head_dim=128,linear_value_head_dim=128,linear_conv_kernel_dim=4,
    num_experts=256,num_experts_per_tok=8,moe_intermediate_size=512,
    shared_expert_intermediate_size=512,indexer_n_heads=4,indexer_kv_heads=1,
    indexer_head_dim=128,indexer_compress_ratio=4,indexer_budget=2048,
    hc_count=4,hc_lowrank=256,ple_embed_dim=2048,ple_layer_ids=[2],
    ple_conv_kernel_size=4)

def model(c):
    d,v=c["hidden_size"],c["vocab_size"]
    L=c["num_hidden_layers"]
    Ls=c["layer_types"].count("full_attention")
    Lg=L-Ls
    assert len(c["layer_types"])==L and Ls>0
    hq,hkv,dh=(c[k] for k in ("num_attention_heads","num_key_value_heads","head_dim"))
    gk,gv,dk,dv=(c[k] for k in ("linear_num_key_heads","linear_num_value_heads","linear_key_head_dim","linear_value_head_dim"))
    E,K,ff,sh=(c[k] for k in ("num_experts","num_experts_per_tok","moe_intermediate_size","shared_expert_intermediate_size"))
    ih,ik,idim,r,budget=(c[k] for k in ("indexer_n_heads","indexer_kv_heads","indexer_head_dim","indexer_compress_ratio","indexer_budget"))
    assert budget%r==0 and K<=E
    conv=c["linear_conv_kernel_dim"]
    hc,rank=c["hc_count"],c["hc_lowrank"]
    wide=hc*d
    ple=c["ple_embed_dim"]
    qkv=2*gk*dk+gv*dv
    parts={
        "MoE experts":2*L*3*d*(K*ff+sh),
        "router":2*L*d*E,
        "GDN projection":2*Lg*d*(qkv+2*gv*dv+2*gv),
        "QSA projection":2*Ls*d*(3*hq*dh+2*hkv*dh),
        "LM head":2*v*d,
        "GDN recurrence (approx)":7*Lg*gv*dk*dv,
        "GDN conv":2*Lg*qkv*conv,
        "gated residual (reference)":2*(2*L*(2*wide*rank+wide*hc)+2*wide*rank),
        "index QK projection":2*Ls*d*(ih+ik)*idim,
        "PLE (reference)":len(c["ple_layer_ids"])*(2*ple*(wide+d)+2*wide*c["ple_conv_kernel_size"]),
        "shared expert gate":2*L*d,
    }
    fixed=sum(parts.values())
    state=Lg*gv*dk*dv*4
    conv_state=Lg*qkv*(conv-1)*2
    def cost(t):
        blocks,rem=divmod(t,r)
        selected=min(blocks,budget//r)*r+rem
        return 2*Ls*ih*idim*blocks,4*Ls*hq*dh*selected
    def cache(t,kv_bytes=2,idx_bytes=2):
        return Ls*2*hkv*dh*t*kv_bytes+Ls*(t//r)*ik*idim*idx_bytes+state+conv_state
    def prefill(t,hit=0,logits_positions=1):
        if not 0<=hit<=t or not 0<=logits_positions<=t:
            raise ValueError("Invalid prefix hit/logits positions")
        return (fixed-parts["LM head"])*(t-hit)+parts["LM head"]*logits_positions+sum(sum(cost(i)) for i in range(hit+1,t+1))
    return parts,fixed,cost,cache,prefill

def self_test():
    _,fixed,cost,cache,prefill=model(REFERENCE)
    assert fixed==6755549184
    assert cost(131072)==(335544320,335544320)
    assert cache(1048576,2,2)==22210314240 or math.isclose(cache(1048576,2,2)/2**30,20.684967041015625)
    assert math.isclose(cache(131072,.5625,1)/2**30,.802154541015625)
    assert prefill(1)==fixed+sum(cost(1))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",nargs="?",help="Qwen4 config.json")
    p.add_argument("--context",type=int,nargs="+",default=[1024,8192,32768,131072,262144,1048576])
    p.add_argument("--sequences",type=int,default=1)
    p.add_argument("--kv",choices=["bf16","fp8","nvfp4"],default="nvfp4")
    p.add_argument("--index",choices=["bf16","fp8"],default="fp8")
    p.add_argument("--prefill",action="store_true",help="reference recurrence approximation, not executed prefill FLOPs")
    args=p.parse_args()
    self_test()
    c=REFERENCE
    if args.config:
        with open(args.config,encoding="utf-8") as f:
            raw=json.load(f)
        c=raw.get("text_config",raw)
    if args.sequences<1 or any(t<1 for t in args.context):
        p.error("positive context and sequences required")
    parts,fixed,cost,cache,prefill=model(c)
    print("Logical main-only model; excludes PLE history, partial index, MTP, allocator, hardware effects.")
    for k,v in parts.items(): print(f"{k:30s} {v/1e9:10.6f} GFLOPs/position")
    print(f"Fixed subtotal {fixed/1e9:.9f} GFLOPs")
    print("context  decode_GF  BF16_GiB  NVFP4_GiB  selected_total_GiB"+("  prefill_TF_approx" if args.prefill else ""))
    for t in args.context:
        b=cache(t,{"bf16":2,"fp8":1,"nvfp4":.5625}[args.kv],{"bf16":2,"fp8":1}[args.index])
        row=f"{t:7d} {(fixed+sum(cost(t)))/1e9:10.4f} {cache(t)/2**30:10.4f} {cache(t,.5625,1)/2**30:10.4f} {b*args.sequences/2**30:18.4f}"
        if args.prefill: row+=f" {prefill(t)/1e12:18.4f}"
        print(row)
if __name__=="__main__":
    main()
