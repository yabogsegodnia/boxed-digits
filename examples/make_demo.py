"""Draws the README images from the MNIST test set (needs data/ with the idx files and Pillow):

  docs/demo.png   MNIST digits written into a printed box row, and what boxed_digits read
  docs/grid.png   40 test digits with the reader's answer and confidence

    python examples/make_demo.py --data data
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
import boxed_digits  # noqa: E402
from train_mnist import load  # noqa: E402

ACCENT = (230, 110, 20)
INK = (34, 36, 40)


def font(size):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def box_row(digits, rng, pitch=64, height=76):
    """A light 'paper' strip with a printed box row and MNIST digits as dark ink (None = empty box)."""
    n = len(digits)
    w, h = pitch * n + 40, height + 60
    paper = np.full((h, w), 246, np.uint8)
    paper += rng.integers(0, 6, paper.shape, dtype=np.uint8)
    y0, x0 = 30, 20
    for i in range(n + 1):
        cv2.line(paper, (x0 + i * pitch, y0), (x0 + i * pitch, y0 + height), 70, 2)
    cv2.line(paper, (x0, y0), (x0 + n * pitch, y0), 70, 2)
    cv2.line(paper, (x0, y0 + height), (x0 + n * pitch, y0 + height), 70, 2)
    for i, cell in enumerate(digits):
        if cell is None:
            continue
        size = int(rng.integers(48, 60))
        glyph = cv2.resize(cell, (size, size), interpolation=cv2.INTER_LINEAR)
        gx = x0 + i * pitch + (pitch - size) // 2 + int(rng.integers(-4, 5))
        gy = y0 + (height - size) // 2 + int(rng.integers(-6, 7))
        region = paper[gy:gy + size, gx:gx + size]
        paper[gy:gy + size, gx:gx + size] = np.minimum(region, 255 - (glyph.astype(np.float32) * 0.82).astype(np.uint8))
    return paper


def demo(tx, ty, out):
    rng = np.random.default_rng(7)
    want = "4081729_35"
    cells = [None if c == "_" else tx[rng.choice(np.nonzero(ty == int(c))[0])] for c in want]
    paper = box_row(cells, rng)
    got = boxed_digits.read(paper)
    img = Image.fromarray(paper).convert("RGB")
    canvas = Image.new("RGB", (img.width, img.height + 70), (255, 255, 255))
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas)
    f, small = font(30), font(14)
    for g in got:
        x0, _, x1, _ = g.box
        cx = (x0 + x1) // 2
        text = g.digit or "·"
        tw = d.textlength(text, font=f)
        d.text((cx - tw / 2, img.height + 2), text, fill=ACCENT if g.digit else (170, 170, 170), font=f)
        if g.digit:
            c = f"{g.confidence:.2f}"
            d.text((cx - d.textlength(c, font=small) / 2, img.height + 40), c, fill=(120, 120, 120), font=small)
    canvas.save(out, optimize=True)
    print("demo read:", "".join(g.digit or "_" for g in got), "expected:", want)


def grid(tx, ty, out, n=40, cols=10):
    rng = np.random.default_rng(3)
    idx = rng.choice(len(ty), n, replace=False)
    got = boxed_digits.read_cells(tx[idx])
    s, pad = 84, 10
    canvas = Image.new("RGB", (cols * (s + pad) + pad, (n // cols) * (s + 34 + pad) + pad), (22, 24, 28))
    d = ImageDraw.Draw(canvas)
    f = font(15)
    for k, (i, (digit, conf)) in enumerate(zip(idx, got)):
        r, c = divmod(k, cols)
        x, y = pad + c * (s + pad), pad + r * (s + 34 + pad)
        canvas.paste(Image.fromarray(tx[i]).resize((s, s), Image.NEAREST).convert("RGB"), (x, y))
        ok = digit == str(ty[i])
        d.text((x + 2, y + s + 6), f"{digit}  {conf:.2f}", fill=ACCENT if ok else (240, 80, 70), font=f)
    canvas.save(out, optimize=True)
    wrong = sum(d != str(ty[i]) for i, (d, _) in zip(idx, got))
    print(f"grid: {n - wrong}/{n} right")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    a = ap.parse_args()
    tx, ty = load(a.data, "t10k")
    demo(tx, ty, ROOT / "docs" / "demo.png")
    grid(tx, ty, ROOT / "docs" / "grid.png")
