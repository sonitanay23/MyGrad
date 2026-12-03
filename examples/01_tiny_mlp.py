"""Train an MLP on the 4-example dataset from the micrograd video.

Run from the repo root:  python examples/01_tiny_mlp.py
"""
import random, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from mygrad.nn import MLP

random.seed(1337)
xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
ys = [1.0, -1.0, -1.0, 1.0]

model = MLP(3, [4, 4, 1])
print(model)
print("parameters:", len(model.parameters()))

for step in range(100):
    # forward: mean squared error over the 4 examples
    preds = [model(x) for x in xs]
    loss = sum((p - y) ** 2 for p, y in zip(preds, ys)) / len(ys)

    # backward
    model.zero_grad()      # grads accumulate with +=, so reset them first
    loss.backward()

    # update: plain gradient descent
    for p in model.parameters():
        p.data -= 0.1 * p.grad

    if step % 10 == 0 or step == 99:
        print(f"step {step:3d}  loss {loss.data:.6f}")

print("predictions:", [round(model(x).data, 3) for x in xs], "targets:", ys)
