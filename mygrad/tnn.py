"""Step 3b: layers and optimizers for the Tensor engine.

Linear is a whole Layer from nn.py in one matmul: (N, nin) @ (nin, nout) + (nout,).
"""
import numpy as np
from mygrad.tensor import Tensor


class Module:
    def parameters(self):
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.grad = np.zeros_like(p.data)


class Linear(Module):
    def __init__(self, nin, nout, rng=None):
        rng = rng or np.random.default_rng()
        # He init: keeps activation variance steady through ReLU layers
        self.W = Tensor(rng.standard_normal((nin, nout)) * np.sqrt(2.0 / nin))
        self.b = Tensor(np.zeros(nout))

    def __call__(self, x):
        return x @ self.W + self.b

    def parameters(self):
        return [self.W, self.b]


class MLP(Module):
    """ReLU between layers, raw logits out of the last one."""
    def __init__(self, sizes, rng=None):
        self.layers = [Linear(a, b, rng) for a, b in zip(sizes[:-1], sizes[1:])]

    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = x.relu()
        return x

    def parameters(self):
        return [p for l in self.layers for p in l.parameters()]


class SGD:
    def __init__(self, params, lr=0.1, momentum=0.9):
        self.params, self.lr, self.momentum = params, lr, momentum
        self.v = [np.zeros_like(p.data) for p in params]

    def step(self):
        for p, v in zip(self.params, self.v):
            v *= self.momentum
            v += p.grad            # velocity: a running sum of recent gradients
            p.data -= self.lr * v


class Adam:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, self.eps = params, lr, eps
        self.b1, self.b2 = betas
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            m[:] = self.b1 * m + (1 - self.b1) * p.grad          # mean of grads
            v[:] = self.b2 * v + (1 - self.b2) * p.grad ** 2     # mean of squared grads
            m_hat = m / (1 - self.b1 ** self.t)                  # bias correction
            v_hat = v / (1 - self.b2 ** self.t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
