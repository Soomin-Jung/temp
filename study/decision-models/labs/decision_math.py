"""Synthetic educational lab; Python 3 standard library only."""
from math import exp, log

def softmax(z, temperature=1.0):
    if not z or temperature <= 0:
        raise ValueError("non-empty logits and positive temperature required")
    scaled = [v / temperature for v in z]
    m = max(scaled)
    e = [exp(v - m) for v in scaled]
    return [v / sum(e) for v in e]

def risks(p):
    return {"allow": 100*p, "block": 5*(1-p), "review": 2.0}

def metrics(rows, bins=5):
    n = len(rows)
    brier = sum((p-y)**2 for p,y in rows)/n
    nll = -sum(log(max(1e-15, p if y else 1-p)) for p,y in rows)/n
    groups = [[] for _ in range(bins)]
    for p,y in rows:
        conf = max(p,1-p)
        correct = int((p >= .5) == bool(y))
        groups[min(bins-1,int(conf*bins))].append((conf,correct))
    ece = sum(abs(sum(c for c,_ in g)-sum(a for _,a in g)) for g in groups)/n
    return brier,nll,ece

def selective(rows,tau):
    chosen = [(p,y) for p,y in rows if max(p,1-p)>=tau]
    risk = (sum((p>=.5)!=bool(y) for p,y in chosen)/len(chosen)) if chosen else None
    return len(chosen)/len(rows),risk

if __name__=="__main__":
    p=softmax([2,1,0])
    print("softmax",p,"gradient",[p[0]-1,p[1],p[2]])
    for t in (1,2,4):
        print("temperature",t,softmax([4,0],t))
    print("binary threshold",5/105)
    for p in (0,.01,.1,.6,.9,1):
        r=risks(p)
        print(p,r,min(r,key=r.get))
    rows=[(.99,1),(.95,0),(.8,1),(.7,1),(.6,0),(.4,0),(.2,0),(.05,0)]
    print("Brier, NLL, ECE",metrics(rows))
    for tau in (.5,.7,.9,.99,1.0):
        print("threshold, coverage, selective risk",tau,*selective(rows,tau))
    assert abs(sum(softmax([1000,1001]))-1)<1e-12
    assert min(risks(.1),key=risks(.1).get)=="review"
