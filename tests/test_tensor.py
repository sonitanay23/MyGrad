"""Check every Tensor op against a finite-difference gradient (no PyTorch needed)."""
import numpy as np
from mygrad.tensor import Tensor

rng = np.random.default_rng(0)


def numerical_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps; fp = f(x)
        x[i] = old - eps; fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def check(build, *shapes, positive=False):
    """build(*tensors) -> scalar Tensor. Compare autograd vs numerical for each input."""
    arrays = [rng.standard_normal(s) for s in shapes]
    if positive:
        arrays = [np.abs(a) + 0.5 for a in arrays]
    ts = [Tensor(a.copy()) for a in arrays]
    build(*ts).backward()
    for k, a in enumerate(arrays):
        def f(x):
            args = [Tensor(x) if j == k else Tensor(arrays[j]) for j in range(len(arrays))]
            return build(*args).data.item()
        assert np.allclose(ts[k].grad, numerical_grad(f, a), atol=1e-5), f"input {k}"


def test_add_mul_broadcast():
    check(lambda a, b: ((a * b + a) ** 2).sum(), (4, 3), (3,))


def test_matmul_bias():
    check(lambda x, W, b: ((x @ W + b).tanh()).sum(), (5, 4), (4, 3), (3,))


def test_relu_exp_log_div():
    check(lambda a, b: (a.exp() / b + b.log()).mean(), (3, 3), (3, 3), positive=True)
    check(lambda a: (a.relu() * a).sum(), (6,))


def test_sum_axis_reshape():
    check(lambda a: (a.sum(axis=0) ** 2).sum() + (a.reshape(6, 2).mean(axis=1) ** 2).sum(), (3, 4))


def test_cross_entropy():
    y = np.array([0, 2, 1, 2])
    check(lambda logits: logits.cross_entropy(y), (4, 3))
    # equals log(C) for all-zero logits
    assert np.isclose(Tensor(np.zeros((4, 3))).cross_entropy(y).data, np.log(3))
