import torch
from mygrad.engine import Value

TOL = 1e-6


def test_add_mul():
    a, b, c = Value(2.0), Value(-3.0), Value(10.0)
    L = a * b + c
    L.backward()
    assert L.data == 4.0
    assert (a.grad, b.grad, c.grad) == (-3.0, 2.0, 1.0)


def test_reused_node_accumulates():
    a = Value(3.0)
    b = a + a
    b.backward()
    assert a.grad == 2.0


def test_against_pytorch():
    # Adapted from micrograd's own test.
    x = Value(-4.0)
    z = 2 * x + 2 + x
    q = z.relu() + z * x
    h = (z * z).relu()
    y = h + q + q * x + (x ** 2).tanh() + (x * 0.1).exp()
    y.backward()

    xt = torch.tensor([-4.0], dtype=torch.double, requires_grad=True)
    zt = 2 * xt + 2 + xt
    qt = zt.relu() + zt * xt
    ht = (zt * zt).relu()
    yt = ht + qt + qt * xt + (xt ** 2).tanh() + (xt * 0.1).exp()
    yt.backward()

    assert abs(y.data - yt.data.item()) < TOL
    assert abs(x.grad - xt.grad.item()) < TOL
