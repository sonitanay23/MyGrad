# mygrad

My own autograd engine and neural-net library, built from scratch while learning
Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd), then extended
into a NumPy tensor library that trains on handwritten digits.

## What's inside

| File | What it is |
|---|---|
| `mygrad/engine.py` | `Value`: scalar autograd (micrograd). `+ * ** tanh relu exp log`, topological-sort `backward()` |
| `mygrad/nn.py` | `Neuron`, `Layer`, `MLP` built from `Value`s |
| `mygrad/tensor.py` | `Tensor`: the same idea on NumPy arrays. Broadcasting-aware grads, `@`, `sum/mean`, `reshape`, fused softmax `cross_entropy` |
| `mygrad/tnn.py` | `Linear`, `MLP` (ReLU), `SGD` with momentum, `Adam` |
| `mygrad/data.py` | Loaders for scikit-learn's 8x8 digits and full MNIST (IDX parser, cached download) |
| `mygrad/train.py` | Minibatch training loop, accuracy, terminal image preview |

## Examples

```bash
python examples/01_tiny_mlp.py   # scalar engine, 4-example dataset from the video
python examples/02_spiral.py     # Tensor engine, 3-class spiral, ~99% acc
python examples/03_digits.py     # 8x8 digits (1,797 images), a few seconds
python examples/04_mnist.py      # full MNIST 28x28, downloads ~11 MB to data/ once
```

## Setup and tests

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```
`test_engine.py` checks `Value` against PyTorch; `test_tensor.py` checks every
`Tensor` op against finite-difference gradients.

## Key ideas

- **Chain rule, locally.** Each op stores a `_backward` closure that does
  `input.grad += local_derivative * out.grad`. `+=` makes reused nodes accumulate.
- **Broadcasting backward.** If a value was stretched in the forward pass, its
  gradient is summed back to the original shape (`_unbroadcast`).
- **matmul.** `C = A @ B` gives `dA = dC @ B.T`, `dB = A.T @ dC`.
- **Softmax cross-entropy.** Fused for stability; gradient is `(softmax - one_hot) / N`.
