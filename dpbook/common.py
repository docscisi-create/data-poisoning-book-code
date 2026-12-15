"""Shared helpers for every chapter: seeds, data loading, a small CNN, training,
evaluation, triggers and figure saving.  Runs on CPU (Colab or a laptop)."""
from __future__ import annotations

import gzip
import json
import os
import random
import urllib.request
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("DPBOOK_OUT", "out"))
FIG = OUT / "figures"
RES = OUT / "results"
DATA = Path(os.environ.get("DPBOOK_DATA", "data"))
for _p in (FIG, RES, DATA):
    _p.mkdir(parents=True, exist_ok=True)

# Public mirrors for the IDX files (MNIST and Fashion-MNIST).
MIRRORS = {
    "mnist": ["https://ossci-datasets.s3.amazonaws.com/mnist/",
              "https://storage.googleapis.com/cvdf-datasets/mnist/"],
    "fashion": ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"],
}
FILES = {"train_x": "train-images-idx3-ubyte.gz", "train_y": "train-labels-idx1-ubyte.gz",
         "test_x": "t10k-images-idx3-ubyte.gz", "test_y": "t10k-labels-idx1-ubyte.gz"}
FASHION_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                   "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def set_seed(seed: int = 0) -> None:
    """Fix every random generator we use, so results can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def _download(name: str, fname: str) -> Path:
    dest = DATA / name / fname
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for base in MIRRORS[name]:
        try:
            urllib.request.urlretrieve(base + fname, dest)
            return dest
        except Exception as e:  # try the next mirror
            last = e
    raise RuntimeError(f"could not download {fname}: {last}")


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_images(name: str = "mnist"):
    """Return (x_train, y_train, x_test, y_test) as uint8 arrays, images 28x28."""
    arr = {k: _read_idx(_download(name, v)) for k, v in FILES.items()}
    return arr["train_x"], arr["train_y"].astype(np.int64), arr["test_x"], arr["test_y"].astype(np.int64)


# ---------------------------------------------------------------- triggers
def add_patch(x: np.ndarray, size: int = 3, value: int = 255, margin: int = 1) -> np.ndarray:
    """BadNets-style trigger: a white square in the bottom-right corner."""
    x = x.copy()
    x[..., -margin - size:-margin, -margin - size:-margin] = value
    return x


def blend_pattern(shape=(28, 28), seed: int = 123) -> np.ndarray:
    """A fixed random-noise pattern used as a blended trigger."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=shape).astype(np.uint8)


def add_blend(x: np.ndarray, pattern: np.ndarray, alpha: float = 0.15) -> np.ndarray:
    return ((1 - alpha) * x.astype(np.float32) + alpha * pattern.astype(np.float32)).round().astype(np.uint8)


def poison_backdoor(x, y, rate, target, trigger, seed=0, exclude_target=True):
    """Dirty-label backdoor: stamp `trigger` on a fraction `rate` of the training set
    and relabel those images as `target`.  Returns new arrays and the poison indices."""
    rng = np.random.default_rng(seed)
    cand = np.where(y != target)[0] if exclude_target else np.arange(len(y))
    n = int(round(rate * len(y)))
    idx = rng.choice(cand, size=n, replace=False) if n > 0 else np.array([], dtype=int)
    xp, yp = x.copy(), y.copy()
    if n > 0:
        xp[idx] = trigger(x[idx])
        yp[idx] = target
    return xp, yp, idx


# ---------------------------------------------------------------- torch model
def _torch():
    import torch
    torch.set_num_threads(int(os.environ.get("DPBOOK_THREADS", "4")))
    return torch


def make_cnn(n_classes: int = 10):
    torch = _torch()
    nn = torch.nn

    class SmallCNN(nn.Module):
        """Two conv blocks and two dense layers (about 0.1 M parameters)."""

        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(1, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 5), nn.ReLU(), nn.MaxPool2d(2))
            self.fc1 = nn.Linear(32 * 4 * 4, 128)
            self.fc2 = nn.Linear(128, n_classes)

        def features(self, x):
            h = self.conv(x).flatten(1)
            return torch.relu(self.fc1(h))

        def forward(self, x):
            return self.fc2(self.features(x))

    return SmallCNN()


def to_tensor(x):
    torch = _torch()
    return torch.from_numpy(x.astype(np.float32) / 255.0).unsqueeze(1)


def train_model(model, x, y, epochs=2, batch=128, lr=1e-3, seed=0, verbose=False):
    torch = _torch()
    g = torch.Generator().manual_seed(seed)
    X, Y = to_tensor(x), torch.from_numpy(y)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = torch.nn.CrossEntropyLoss()
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(Y), generator=g)
        tot = 0.0
        for i in range(0, len(Y), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = lossf(model(X[b]), Y[b])
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        if verbose:
            print(f"  epoch {ep + 1}: loss {tot / len(Y):.4f}")
    model.eval()
    return model


def predict(model, x, batch=1000):
    torch = _torch()
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(model(to_tensor(x[i:i + batch])).argmax(1).numpy())
    return np.concatenate(out)


def features(model, x, batch=1000):
    torch = _torch()
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(model.features(to_tensor(x[i:i + batch])).numpy())
    return np.concatenate(out)


def backdoor_metrics(model, x_test, y_test, trigger, target):
    """Clean accuracy, and attack success rate (ASR) on triggered test images
    whose true class is not the target class."""
    clean = float((predict(model, x_test) == y_test).mean())
    m = y_test != target
    asr = float((predict(model, trigger(x_test[m])) == target).mean())
    return clean, asr


# ---------------------------------------------------------------- output helpers
def save_json(obj, name: str) -> Path:
    p = RES / name
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    return p


def savefig(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")


def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 100})
    return plt
