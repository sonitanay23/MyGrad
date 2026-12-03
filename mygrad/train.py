"""A small, reusable minibatch training loop for the Tensor engine."""
import time
import numpy as np
from mygrad.tensor import Tensor


def accuracy(model, X, y, batch=1000):
    correct = 0
    for i in range(0, len(y), batch):
        logits = model(Tensor(X[i:i + batch], requires_grad=False))
        correct += (logits.data.argmax(1) == y[i:i + batch]).sum()
    return correct / len(y)


def fit(model, opt, Xtr, ytr, Xte, yte, epochs=10, batch_size=64, seed=0, l2=0.0):
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        t0, losses = time.time(), []
        perm = rng.permutation(len(ytr))            # reshuffle every epoch
        for i in range(0, len(ytr), batch_size):
            idx = perm[i:i + batch_size]
            loss = model(Tensor(Xtr[idx], requires_grad=False)).cross_entropy(ytr[idx])
            if l2:                                    # weight decay on the weight matrices
                for p in model.parameters():
                    if p.data.ndim == 2:
                        loss = loss + l2 * (p ** 2).sum()
            model.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.data.item())
        print(f"epoch {epoch:2d}  loss {np.mean(losses):.4f}  "
              f"train acc {accuracy(model, Xtr, ytr):.2%}  test acc {accuracy(model, Xte, yte):.2%}  "
              f"({time.time() - t0:.1f}s)")
    return model


def show(img, side):
    """Print a grayscale image in the terminal."""
    chars = " .:-=+*#%@"
    for row in img.reshape(side, side):
        print("".join(chars[min(int(v * 9.99), 9)] * 2 for v in row))
