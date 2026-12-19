"""Train the reader on MNIST with PyTorch and export it for the NumPy reader.

    pip install torch numpy opencv-python-headless
    python train/train_mnist.py --data data --epochs 12

data/ must hold the four MNIST idx files (.gz is fine), e.g. from
https://ossci-datasets.s3.amazonaws.com/mnist/ . Each epoch trains on the originals plus one freshly jittered
copy (rotation, scale, shear, shift, thicker or thinner strokes): handwriting in form boxes is messier than MNIST.
The export folds batch norm into the convolutions and refuses to write weights that the NumPy reader would not
reproduce within 1e-4.
"""
import argparse
import gzip
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boxed_digits.net import WEIGHTS, Reader  # noqa: E402


def idx(path):
    """Read an MNIST idx file (gzipped or not) into a uint8 array."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        data = f.read()
    dims = data[3]
    shape = [int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(dims)]
    return np.frombuffer(data, np.uint8, offset=4 + 4 * dims).reshape(shape)


def load(data_dir, name):
    def find(stem):
        for p in (data_dir / stem, data_dir / (stem + ".gz")):
            if p.exists():
                return p
        sys.exit(f"missing {stem}(.gz) in {data_dir}")
    return idx(find(f"{name}-images-idx3-ubyte")), idx(find(f"{name}-labels-idx1-ubyte")).astype(np.int64)


def augment(cells, rng):
    """One jittered copy of every cell."""
    out = np.empty_like(cells)
    for i, c in enumerate(cells):
        shear = rng.uniform(-0.25, 0.25)
        m = cv2.getRotationMatrix2D((14, 14), rng.uniform(-12, 12), rng.uniform(0.85, 1.12))
        m[0, 1] += shear
        m[0, 2] += rng.uniform(-2, 2) - shear * 14
        m[1, 2] += rng.uniform(-2, 2)
        w = cv2.warpAffine(c, m, (28, 28))
        r = rng.random()
        if r < 0.25:
            w = cv2.dilate(w, np.ones((2, 2), np.uint8))
        elif r < 0.4:
            w = cv2.erode(w, np.ones((2, 2), np.uint8))
        out[i] = w
    return out


def wide_net(w=32):
    def blk(i, o):
        return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
    return nn.Sequential(*blk(1, w), *blk(w, w), nn.MaxPool2d(2), *blk(w, 2 * w), *blk(2 * w, 2 * w),
                         nn.MaxPool2d(2), nn.Flatten(), nn.Dropout(0.3), nn.Linear(2 * w * 49, 256),
                         nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 10))


def tensor(cells):
    return torch.tensor(cells, dtype=torch.float32).view(-1, 1, 28, 28) / 255


def accuracy(net, x, y):
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(tensor(x[s:s + 1000])).argmax(1) for s in range(0, len(x), 1000)])
    return float((pred.numpy() == y).mean())


def export(net):
    """torch layers -> Reader parameters, batch norm folded into each conv."""
    m = list(net)
    p = {}
    for k, i in enumerate((0, 3, 7, 10), 1):
        conv, bn = m[i], m[i + 1]
        scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
        w = conv.weight.detach() * scale[:, None, None, None]
        p[f"k{k}W"] = w.reshape(len(w), -1).T.numpy().astype(np.float32)
        p[f"k{k}b"] = (bn.bias.detach() - bn.running_mean * scale).numpy().astype(np.float32)
    p["f1W"], p["f1b"] = m[16].weight.detach().T.numpy().copy(), m[16].bias.detach().numpy().copy()
    p["f2W"], p["f2b"] = m[19].weight.detach().T.numpy().copy(), m[19].bias.detach().numpy().copy()
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", type=Path, default=WEIGHTS)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    x, y = load(a.data, "train")
    tx, ty = load(a.data, "t10k")
    print(f"train {len(y)}, test {len(ty)}", flush=True)
    net = wide_net()
    opt = torch.optim.Adam(net.parameters(), a.lr, weight_decay=5e-4)
    t0 = time.time()
    for e in range(a.epochs):
        X = tensor(np.concatenate([x, augment(x, rng)]))
        L = torch.tensor(np.concatenate([y, y]))
        for g in opt.param_groups:
            g["lr"] = a.lr * 0.5 * (1 + math.cos(math.pi * e / a.epochs))
        net.train()
        for b in torch.randperm(len(X)).split(128):
            opt.zero_grad()
            F.cross_entropy(net(X[b]), L[b]).backward()
            opt.step()
        print(f"epoch {e + 1}/{a.epochs}: test {accuracy(net, tx, ty):.2%}, {time.time() - t0:.0f} s", flush=True)
    net.eval()
    params = export(net)
    with torch.no_grad():
        want = F.softmax(net(tensor(tx[:1000])), 1).numpy()
    got = Reader(params).proba(tx[:1000])
    diff = float(np.abs(got - want).max())
    if diff > 1e-4:
        sys.exit(f"NumPy reader differs from torch by {diff:.2g}: not saved")
    acc = float((Reader(params).proba(tx).argmax(1) == ty).mean())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **params)
    print(f"saved {a.out}: MNIST test accuracy (NumPy reader) {acc:.2%}, NumPy vs torch max diff {diff:.1g}")


if __name__ == "__main__":
    main()
