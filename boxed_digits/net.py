"""The digit reader in plain NumPy: 3x3 convs 32, 32 -> pool -> 64, 64 -> pool -> fc 256 -> fc 10.

Trained with PyTorch (train/train_mnist.py); batch norm is folded into the convolutions at export, so this
file needs nothing but NumPy and reads a 28x28 digit the way the torch model does (max difference ~1e-6).
"""
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

WEIGHTS = Path(__file__).resolve().parent / "weights" / "mnist_wide.npz"


def conv(x, W, b, k):
    """Valid k x k convolution as one matrix product. x: (B, C, H, W); W: (C*k*k, out)."""
    B, C, H, Wd = x.shape
    Ho, Wo = H - k + 1, Wd - k + 1
    cols = sliding_window_view(x, (k, k), axis=(2, 3)).transpose(0, 2, 3, 1, 4, 5).reshape(B * Ho * Wo, C * k * k)
    return (cols @ W + b).reshape(B, Ho, Wo, -1).transpose(0, 3, 1, 2)


def pool(x):
    """2x2 max pooling."""
    B, C, H, W = x.shape
    return x[:, :, :H // 2 * 2, :W // 2 * 2].reshape(B, C, H // 2, 2, W // 2, 2).max(axis=(3, 5))


class Reader:
    def __init__(self, params):
        self.p = params

    @classmethod
    def load(cls, path=WEIGHTS):
        with np.load(path) as z:
            return cls({k: z[k] for k in z.files})

    def proba(self, cells, batch=64):
        """(N, 28, 28) uint8, white digit on black (MNIST style) -> (N, 10) probabilities."""
        p = self.p
        x = np.asarray(cells, np.float32).reshape(-1, 1, 28, 28) / 255.0
        out = []
        for s in range(0, len(x), batch):
            h = x[s:s + batch]
            for i in range(1, 5):
                h = np.pad(h, ((0, 0), (0, 0), (1, 1), (1, 1)))
                h = np.maximum(conv(h, p[f"k{i}W"], p[f"k{i}b"], 3), 0)
                if i % 2 == 0:
                    h = pool(h)
            z = np.maximum(h.reshape(len(h), -1) @ p["f1W"] + p["f1b"], 0) @ p["f2W"] + p["f2b"]
            e = np.exp(z - z.max(1, keepdims=True))
            out.append(e / e.sum(1, keepdims=True))
        return np.concatenate(out) if out else np.zeros((0, 10), np.float32)
