"""Small reproducible LLM experiments. Requires torch, CPU sufficient."""
import math
from collections import Counter
import torch
import torch.nn as nn
import torch.nn.functional as F

def bigram():
    corpus = [0, 1, 0, 1, 0, 2, 0, 1]
    counts = Counter(zip(corpus, corpus[1:]))
    c = torch.tensor([counts[(0, j)] for j in range(3)], dtype=torch.float)
    assert torch.allclose(c/c.sum(), torch.tensor([0., .75, .25]))
    print("Bigram:", c/c.sum(), "add-one:", (c+1)/(c.sum()+3))

def causal(q,k,v):
    t=q.shape[-2]
    score=q@k.transpose(-1,-2)/math.sqrt(q.shape[-1])
    mask=torch.ones(t,t,dtype=torch.bool).triu(1)
    return score.masked_fill(mask,float("-inf")).softmax(-1)@v

def mask_test():
    z=torch.randn(5,8)
    modified=z.clone()
    modified[-1]+=10
    torch.testing.assert_close(causal(z,z,z)[:-1],causal(modified,modified,modified)[:-1])
    print("Causal invariance PASS")

def state_test():
    # Positive feature map, NOT exact softmax attention.
    q,k,v=torch.rand(7,4),torch.rand(7,4),torch.randn(7,3)
    weights=(q@k.T).tril()
    batch=(weights@v)/weights.sum(-1,keepdim=True)
    state=torch.zeros(4,3)
    normalizer=torch.zeros(4)
    output=[]
    for qt,kt,vt in zip(q,k,v):
        state=state+torch.outer(kt,vt)
        normalizer=normalizer+kt
        output.append((qt@state)/(qt@normalizer))
    torch.testing.assert_close(batch,torch.stack(output))
    print("Kernelized attention recurrence PASS")

class TinyLM(nn.Module):
    def __init__(self,vocab=8,d=32,maxlen=32):
        super().__init__()
        self.emb=nn.Embedding(vocab,d)
        self.pos=nn.Embedding(maxlen,d)
        self.norm1=nn.LayerNorm(d)
        self.attn=nn.MultiheadAttention(d,4,batch_first=True)
        self.norm2=nn.LayerNorm(d)
        self.gate=nn.Linear(d,64,bias=False)
        self.up=nn.Linear(d,64,bias=False)
        self.down=nn.Linear(64,d,bias=False)
        self.final=nn.LayerNorm(d)
    def forward(self,ids):
        t=ids.shape[1]
        x=self.emb(ids)+self.pos(torch.arange(t,device=ids.device))
        h=self.norm1(x)
        mask=torch.ones(t,t,dtype=torch.bool,device=ids.device).triu(1)
        x=x+self.attn(h,h,h,attn_mask=mask,need_weights=False)[0]
        h=self.norm2(x)
        x=x+self.down(F.silu(self.gate(h))*self.up(h))
        return self.final(x)@self.emb.weight.T

def train():
    model=TinyLM()
    opt=torch.optim.AdamW(model.parameters(),lr=.01)
    # Predict a periodic synthetic sequence. No language quality claim.
    starts=torch.arange(8)[:,None]
    seq=(starts+torch.arange(17)[None,:])%8
    x,y=seq[:,:-1],seq[:,1:]
    def loss():
        return F.cross_entropy(model(x).reshape(-1,8),y.reshape(-1))
    before=loss().item()
    for _ in range(40):
        opt.zero_grad()
        l=loss()
        l.backward()
        opt.step()
    after=loss().item()
    assert after<before
    model.eval()
    with torch.no_grad():
        logits=model(x[:1])
        changed=x[:1].clone()
        changed[0,-1]=(changed[0,-1]+1)%8
        torch.testing.assert_close(logits[:,:-1],model(changed)[:,:-1],atol=1e-5,rtol=1e-5)
    print("Toy training CE:",before,"->",after)

def cost(t,l=24,hq=16,hkv=4,d=64,b=2):
    return dict(kv_mib=2*l*t*hkv*d*b/2**20,
                decode_attention_flops=4*l*hq*d*t,
                prefill_attention_flops=4*l*hq*d*(t*(t+1)//2))

if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    bigram()
    mask_test()
    state_test()
    train()
    for t in [1024,8192,65536]:
        print(t,cost(t))
