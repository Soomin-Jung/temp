"""CPU-only numerical VLM exercises. Requires PyTorch.
Run: python labs.py --height 1120 --width 1120
No model weights, network, GPU or credentials required.
"""
import argparse
import math
import torch
import torch.nn.functional as F


def edge():
    x = torch.tensor([0., 0., 1., 1., 1.]).repeat(5, 1)[None, None]
    k = torch.tensor([[-1., 0., 1.]]).repeat(3, 1)[None, None]
    y = F.conv2d(x, k)
    expected = torch.tensor([3., 3., 0.]).repeat(3, 1)[None, None]
    torch.testing.assert_close(y, expected)
    print("Edge response:", y.squeeze())


def patch_embedding():
    x = torch.randn(1, 3, 32, 32)
    p, d = 8, 64
    w = torch.randn(d, 3, p, p)
    b = torch.randn(d)
    patches = F.unfold(x, kernel_size=p, stride=p).transpose(1, 2)
    a = patches @ w.flatten(1).T + b
    c = F.conv2d(x, w, b, stride=p).flatten(2).transpose(1, 2)
    torch.testing.assert_close(a, c, rtol=1e-4, atol=1e-4)
    print("Patch shape:", tuple(patches.shape), "embedding:", tuple(a.shape))
    print("Max linear/conv difference:", (a-c).abs().max().item())


def attention(q, k, v):
    return (q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])).softmax(-1) @ v


def attention_examples():
    q = torch.tensor([[1., 0.]])
    k = torch.tensor([[1., 0.], [0., 1.]])
    v = torch.tensor([[2., 0.], [0., 4.]])
    print("Attention example:", attention(q, k, v))
    z = torch.randn(5, 8)
    perm = torch.tensor([3, 0, 2, 4, 1])
    y = attention(z, z, z)
    zp = z[perm]
    torch.testing.assert_close(attention(zp, zp, zp), y[perm])
    pos = torch.randn_like(z)
    y_pos = attention(z+pos, z+pos, z+pos)
    a = zp+pos
    print("Position-free permutation test: PASS")
    print("Fixed-position permutation difference:",
          (attention(a, a, a)-y_pos[perm]).abs().max().item())


def clip_loss(logits):
    target = torch.arange(logits.shape[0], device=logits.device)
    return (F.cross_entropy(logits, target) +
            F.cross_entropy(logits.T, target)) / 2


def contrastive():
    scores = torch.tensor([[2., 0.], [0., 2.]], requires_grad=True)
    loss = clip_loss(scores)
    loss.backward()
    print("Aligned loss:", loss.item(), "gradient:", scores.grad)
    print("Misaligned loss:", clip_loss(scores.detach().flip(1)).item())
    a = torch.nn.Parameter(torch.randn(2, 4))
    b = torch.nn.Parameter(torch.randn(2, 4))
    opt = torch.optim.SGD([a, b], lr=0.1)

    def logits():
        return 5 * F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T

    before = clip_loss(logits()).item()
    for _ in range(100):
        opt.zero_grad()
        l = clip_loss(logits())
        l.backward()
        opt.step()
    print("Toy alignment loss:", before, "->", clip_loss(logits()).item())
    print("Final cosine similarity:", logits().detach()/5)


def cost(height=1120, width=1120, patch=14, merge=2,
         vision_dim=1024, vision_layers=24, expansion=4,
         llm_layers=64, kv_heads=8, head_dim=128, kv_bytes=2):
    vals = (height, width, patch, merge, vision_dim, vision_layers,
            expansion, llm_layers, kv_heads, head_dim, kv_bytes)
    if any(x <= 0 for x in vals):
        raise ValueError("All dimensions must be positive")
    if height % (patch*merge) or width % (patch*merge):
        raise ValueError("H/W must be divisible by patch * merge")
    n = (height//patch)*(width//patch)
    m = n//merge**2
    d = vision_dim
    linear = vision_layers*(8+4*expansion)*n*d*d
    attention_flops = vision_layers*4*n*n*d
    kv = 2*llm_layers*m*kv_heads*head_dim*kv_bytes
    return {"patches": n, "visual_tokens": m,
            "linear_TFLOPs": linear/1e12,
            "attention_TFLOPs": attention_flops/1e12,
            "total_TFLOPs": (linear+attention_flops)/1e12,
            "visual_KV_MiB": kv/2**20}


def levenshtein(reference, prediction):
    """Unicode code-point edit distance, no implicit normalization."""
    prev = list(range(len(prediction)+1))
    for i, a in enumerate(reference, 1):
        cur = [i]
        for j, b in enumerate(prediction, 1):
            cur.append(min(cur[-1]+1, prev[j]+1, prev[j-1]+(a != b)))
        prev = cur
    return prev[-1]


def cer(reference, prediction):
    if not reference:
        raise ValueError("CER undefined for an empty reference")
    return levenshtein(reference, prediction)/len(reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--height", type=int, default=1120)
    parser.add_argument("--width", type=int, default=1120)
    args = parser.parse_args()
    torch.manual_seed(42)
    edge()
    patch_embedding()
    attention_examples()
    contrastive()
    base = cost()
    assert base["patches"] == 6400 and base["visual_tokens"] == 1600
    assert base["visual_KV_MiB"] == 400
    print("Cost assumptions: dense full-attention ViT, 2-layer MLP, GQA LLM")
    print(cost(args.height, args.width))
    assert cer("ABCD", "ABXD") == 0.25
    assert levenshtein("A", "AAA") == 2
    print("CER example:", cer("ABCD", "ABXD"))
