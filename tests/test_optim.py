import numpy as np
from mygrad.tensor import Tensor
from mygrad.tnn import SGD, Adam


def _minimize(opt_cls, **kw):
    x = Tensor(np.array([3.0, -2.0]))
    opt = opt_cls([x], **kw)
    for _ in range(500):
        loss = ((x - 1.0) ** 2).sum()
        x.grad = np.zeros_like(x.data)
        loss.backward()
        opt.step()
    return x.data


def test_sgd_and_adam_find_minimum():
    assert np.allclose(_minimize(SGD, lr=0.05), 1.0, atol=1e-3)
    assert np.allclose(_minimize(Adam, lr=0.05), 1.0, atol=1e-2)
