"""Tensor engine demo: classify 3 interleaved spirals (no dataset download needed).

Run from the repo root:  python examples/02_spiral.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from mygrad.tensor import Tensor
from mygrad.tnn import MLP, Adam

rng = np.random.default_rng(0)
N, C = 100, 3                       # points per class, classes
X, y = [], []
for c in range(C):
    r = np.linspace(0.0, 1, N)
    t = np.linspace(c * 4, (c + 1) * 4, N) + rng.standard_normal(N) * 0.2
    X.append(np.c_[r * np.sin(t), r * np.cos(t)]); y += [c] * N
X, y = np.concatenate(X), np.array(y)

model = MLP([2, 64, 64, C], rng=rng)
opt = Adam(model.parameters(), lr=1e-2)

for step in range(300):
    logits = model(Tensor(X, requires_grad=False))
    loss = logits.cross_entropy(y)
    model.zero_grad()
    loss.backward()
    opt.step()
    if step % 50 == 0 or step == 299:
        acc = (logits.data.argmax(1) == y).mean()
        print(f"step {step:3d}  loss {loss.data:.4f}  acc {acc:.1%}")
