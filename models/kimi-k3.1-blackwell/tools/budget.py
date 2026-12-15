#!/usr/bin/env python3
"""Analytical estimates; not a benchmark. All hardware capacities use decimal GB/TB."""
import argparse

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", type=int, default=48)
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--dcp", type=int, default=1)
    p.add_argument("--vram-gb", type=float, default=270)
    p.add_argument("--weight-tb", type=float, default=1.56)
    p.add_argument("--util", type=float, default=.90)
    p.add_argument("--runtime-gb", type=float, default=12)
    p.add_argument("--latent", choices=["fp8", "nvfp4"], default="fp8")
    p.add_argument("--index", choices=["fp8", "mxfp4"], default="fp8")
    p.add_argument("--context", type=int, default=32768)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--fp4-pf", type=float, default=13.5)
    p.add_argument("--bf16-pf", type=float, default=2.25)
    a = p.parse_args()
    if (min(a.gpus,a.tp,a.dcp,a.context,a.batch) <= 0 or
        a.gpus % a.tp or a.tp % a.dcp or not 0 < a.util <= 1 or
        min(a.vram_gb,a.weight_tb,a.fp4_pf,a.bf16_pf) <= 0 or a.runtime_gb < 0):
        p.error("invalid sizes; require GPUs divisible by TP and TP divisible by DCP")
    expert = 3 * 3584 * 3072
    routed = 2 * expert * 16 * 92
    other = 208e9 - routed
    demand = routed / (a.gpus*a.fp4_pf*1e15) + other / (a.gpus*a.bf16_pf*1e15)
    c = {"fp8":576,"nvfp4":352}[a.latent]
    i = {"fp8":132,"mxfp4":68}[a.index]
    cache = 24*(c+i)
    traffic = 24*(a.context*i+min(a.context,2048)*c)
    budget = a.vram_gb*a.util - a.weight_tb*1000/a.tp - a.runtime_gb
    unique = 896*(1-(1-16/896)**a.batch)
    print(f"Routed expert parameters: {expert:,}")
    print(f"Routed linear FLOP/token: {routed:,}")
    print(f"Illustrative mixed-precision compute-only demand: {demand*1e6:.3f} us/token")
    print(f"Illustrative aggregate compute-only rate: {1/demand:,.0f} token/s")
    print(f"Distinct experts/layer expected (uniform independent routing): {unique:.1f}")
    print(f"Rank free budget before cache/state: {budget:.2f} decimal GB")
    if budget < 0:
        print("WARNING: assumed weight + runtime exceeds rank budget")
    print(f"Token cache bytes, unsharded: {cache:,}")
    print(f"Ideal logical token capacity per replica (excludes KDA state/padding): {int(max(budget,0)*1e9*a.dcp/cache):,}")
    print(f"Algorithmic DSA read bytes/query (unsharded): {traffic:,}")
    print("CAUTION: assumes equal weight split, perfect context sharding, dense theoretical peaks;")
    print("         no history compute, communication, launch, KDA state or quality constraint in rate.")
if __name__ == "__main__":
    main()
