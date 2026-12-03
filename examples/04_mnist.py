"""Step 4b: full MNIST (60k 28x28 images) with mygrad. Downloads ~11 MB to data/ once.

Run from the repo root:  python examples/04_mnist.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from mygrad.data import load_mnist
from mygrad.tnn import MLP, Adam
from mygrad.tensor import Tensor
from mygrad.train import fit, show

Xtr, ytr, Xte, yte = load_mnist()
print(f"train {Xtr.shape}, test {Xte.shape}")

rng = np.random.default_rng(0)
model = MLP([784, 256, 128, 10], rng=rng)
opt = Adam(model.parameters(), lr=1e-3)
fit(model, opt, Xtr, ytr, Xte, yte, epochs=5, batch_size=128)

# show the test images the model gets wrong
logits = model(Tensor(Xte, requires_grad=False)).data
wrong = np.where(logits.argmax(1) != yte)[0]
print(f"{len(wrong)} of {len(yte)} test images misclassified. A few of them:")
for i in wrong[:3]:
    show(Xte[i], 28)
    print(f"predicted {logits[i].argmax()}, true {yte[i]}\n")
