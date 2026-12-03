"""Step 4a: classify scikit-learn's 8x8 handwritten digits with mygrad.

Run from the repo root:  python examples/03_digits.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from mygrad.data import load_digits
from mygrad.tnn import MLP, Adam
from mygrad.tensor import Tensor
from mygrad.train import fit, show

Xtr, ytr, Xte, yte = load_digits()
print(f"train {Xtr.shape}, test {Xte.shape}")

rng = np.random.default_rng(0)
model = MLP([64, 64, 10], rng=rng)
opt = Adam(model.parameters(), lr=3e-3)
fit(model, opt, Xtr, ytr, Xte, yte, epochs=20, batch_size=32, l2=1e-4)

# look at a few test predictions
preds = model(Tensor(Xte[:3], requires_grad=False)).data.argmax(1)
for img, p, t in zip(Xte[:3], preds, yte[:3]):
    show(img, 8)
    print(f"predicted {p}, true {t}\n")
