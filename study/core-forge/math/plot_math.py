"""Generate equivalent mathematical figures (Matplotlib layout).
Run: python plot_math.py
Requires: numpy, matplotlib. No network or model weights.
"""
from pathlib import Path
from math import erf
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "assets" / "reproduced"
OUT.mkdir(parents=True, exist_ok=True)
x = np.linspace(-5, 5, 601)
sig = 1 / (1 + np.exp(-x))
cdf = (1 + np.vectorize(erf)(x / np.sqrt(2))) / 2
phi = np.exp(-x*x/2) / np.sqrt(2*np.pi)
curves = [
    ("Sigmoid", sig, sig*(1-sig)),
    ("Tanh", np.tanh(x), 1-np.tanh(x)**2),
    ("ReLU", np.maximum(x, 0), np.where(x == 0, np.nan, x > 0)),
    ("Leaky ReLU", np.maximum(.1*x, x), np.where(x == 0, np.nan, np.where(x > 0, 1, .1))),
    ("GELU", x*cdf, cdf+x*phi),
    ("SiLU", x*sig, sig+x*sig*(1-sig)),
]

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)

fig, ax = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
for name, y, dy in curves:
    ax[0].plot(x, y, label=name)
    ax[1].plot(x, dy, label=name)
for a, label in zip(ax, ["f(x)", "f'(x)"]):
    a.axhline(0, linewidth=.7)
    a.axvline(0, linewidth=.7)
    a.grid(alpha=.2)
    a.set_ylabel(label)
    a.legend(ncol=3)
ax[1].set_xlabel("x")
save(fig, "activations.svg")

x = np.linspace(-3, 3, 601)
fig, ax = plt.subplots(2, 1, figsize=(8, 7))
ax[0].plot(x, x*x, label="x²")
ax[0].plot(x, 4*x-4, "--", label="tangent at 2")
ax[0].plot(x, x, label="x")
ax[0].set_ylim(-4, 10)
ax[1].plot(x, 2*x, label="derivative of x²")
ax[1].plot(x, np.ones_like(x), label="derivative of x")
for a in ax:
    a.grid(alpha=.2)
    a.legend()
save(fig, "calculus.svg")

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
a, b = np.array([3, 1]), np.array([2, 2])
p = (a @ b)/(b @ b)*b
for v, label in [(a, "a"), (b, "b = projection")]:
    ax[0].quiver(0, 0, *v, angles="xy", scale_units="xy", scale=1, label=label)
ax[0].plot([p[0], a[0]], [p[1], a[1]], "--", label="residual")
square = np.array([[0,0],[1,0],[1,1],[0,1],[0,0]])
A = np.array([[2,1],[0,1]])
for s, label in [(square, "unit square"), (square @ A.T, "transformed")]:
    ax[1].plot(*s.T, label=label)
for a in ax:
    a.set(xlim=(-.3, 3.5), ylim=(-.3, 3.5), aspect="equal")
    a.grid(alpha=.2)
    a.legend()
save(fig, "geometry.svg")

fig, ax = plt.subplots(2, 1, figsize=(9, 7))
z = np.array([2.,1.,0.])
v = np.array([1.,2.,3.])
temps = [.25,1,4]
probs = []
for t in temps:
    p = np.exp((z-z.max())/t)
    probs.append(p/p.sum())
norms = [v, (v-v.mean())/v.std(), v/np.sqrt(np.mean(v*v))]
for i in range(3):
    ax[0].bar(np.arange(3)+(i-1)*.23, np.array(probs)[:,i], .23, label=f"Component {i+1}")
    ax[1].bar(np.arange(3)+(i-1)*.23, np.array(norms)[:,i], .23)
ax[0].set_xticks(range(3), [f"T={t}" for t in temps])
ax[0].legend()
ax[1].set_xticks(range(3), ["Input","LayerNorm","RMSNorm"])
ax[1].axhline(0, linewidth=.7)
save(fig, "probability.svg")
print(OUT)
