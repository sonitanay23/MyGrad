"""Step 4: dataset loaders. Both return float pixels scaled to [0, 1] and int labels."""
import gzip, pathlib, struct, urllib.request
import numpy as np

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "data"


def load_digits(test_frac=0.2, seed=0):
    """scikit-learn's bundled 8x8 digits: 1,797 images, no download needed."""
    from sklearn.datasets import load_digits as _load
    d = _load()
    X = d.data / 16.0                      # pixels are 0..16
    y = d.target
    idx = np.random.default_rng(seed).permutation(len(y))
    n_test = int(len(y) * test_frac)
    te, tr = idx[:n_test], idx[n_test:]
    return X[tr], y[tr], X[te], y[te]


MNIST_MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]
MNIST_FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}


def _download(name):
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / name
    if path.exists():
        return path
    for base in MNIST_MIRRORS:
        try:
            print(f"downloading {base}{name}")
            urllib.request.urlretrieve(base + name, path)
            return path
        except Exception as e:
            print(f"  failed: {e}")
            path.unlink(missing_ok=True)
    raise RuntimeError(f"could not download {name}; put it in {DATA_DIR} by hand")


def _read_idx(path):
    """IDX format: magic number, dimension sizes (big-endian uint32), then raw uint8 bytes."""
    with gzip.open(path, "rb") as f:
        _zero, _dtype, ndim = struct.unpack(">HBB", f.read(4))
        shape = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)


def load_mnist():
    """Full MNIST: 60k train / 10k test 28x28 images, flattened to 784. ~11 MB, cached in data/."""
    p = {k: _download(v) for k, v in MNIST_FILES.items()}
    Xtr = _read_idx(p["train_x"]).reshape(-1, 784) / 255.0
    Xte = _read_idx(p["test_x"]).reshape(-1, 784) / 255.0
    return Xtr, _read_idx(p["train_y"]).astype(int), Xte, _read_idx(p["test_y"]).astype(int)
