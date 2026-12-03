"""Step 3: the same autograd idea as Value, but each node holds a whole NumPy array.

What changes compared with Value:
  * grad is an array with the same shape as data.
  * Broadcasting: if a (3,) bias was stretched to (32, 3) in the forward pass,
    its gradient has to be summed back down to (3,). See _unbroadcast.
  * matmul: for C = A @ B,  dA = dC @ B.T  and  dB = A.T @ dC.
  * Softmax cross-entropy is one fused op, because its gradient is
    simply (softmax(logits) - one_hot(y)) / N, and fusing keeps it numerically stable.
"""
import numpy as np


def _unbroadcast(grad, shape):
    """Sum grad down to `shape`, undoing NumPy broadcasting."""
    # extra leading dims were added: sum them away
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # dims that were size 1 got stretched: sum them, keep the dim
    for i, s in enumerate(shape):
        if s == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    def __init__(self, data, _children=(), _op="", requires_grad=True):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.requires_grad = requires_grad

    @property
    def shape(self):
        return self.data.shape

    @staticmethod
    def _wrap(x):
        return x if isinstance(x, Tensor) else Tensor(x, requires_grad=False)

    # ---- elementwise ops --------------------------------------------------
    def __add__(self, other):
        other = Tensor._wrap(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += _unbroadcast(out.grad, self.shape)
            other.grad += _unbroadcast(out.grad, other.shape)
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = Tensor._wrap(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += _unbroadcast(other.data * out.grad, self.shape)
            other.grad += _unbroadcast(self.data * out.grad, other.shape)
        out._backward = _backward
        return out

    def __pow__(self, k):
        assert isinstance(k, (int, float))
        out = Tensor(self.data ** k, (self,), f"**{k}")

        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Tensor(np.maximum(self.data, 0), (self,), "relu")

        def _backward():
            self.grad += (self.data > 0) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = np.exp(self.data)
        out = Tensor(e, (self,), "exp")

        def _backward():
            self.grad += e * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data), (self,), "log")

        def _backward():
            self.grad += out.grad / self.data
        out._backward = _backward
        return out

    # ---- matrix and reduction ops -----------------------------------------
    def __matmul__(self, other):
        other = Tensor._wrap(other)
        out = Tensor(self.data @ other.data, (self, other), "@")

        def _backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad
        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            # every input element contributed with derivative 1
            self.grad += np.broadcast_to(g, self.shape)
        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / n)

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(*shape), (self,), "reshape")

        def _backward():
            self.grad += out.grad.reshape(self.shape)
        out._backward = _backward
        return out

    def cross_entropy(self, targets):
        """Mean softmax cross-entropy. self: (N, C) logits, targets: (N,) int labels."""
        targets = np.asarray(targets)
        N = self.data.shape[0]
        shifted = self.data - self.data.max(axis=1, keepdims=True)   # for stability
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        loss = -log_probs[np.arange(N), targets].mean()
        out = Tensor(loss, (self,), "cross_entropy")

        def _backward():
            probs = np.exp(log_probs)
            probs[np.arange(N), targets] -= 1      # softmax - one_hot
            self.grad += probs / N * out.grad
        out._backward = _backward
        return out

    # ---- backprop (identical to Value.backward) -----------------------------
    def backward(self):
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)

        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()

    # ---- free ops ------------------------------------------------------------
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-Tensor._wrap(other))
    def __rsub__(self, other): return Tensor._wrap(other) + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * Tensor._wrap(other) ** -1
    def __rtruediv__(self, other): return Tensor._wrap(other) * self ** -1

    def __repr__(self):
        return f"Tensor(shape={self.shape}, op={self._op!r})"
