"""Read handwritten digits written in printed boxes on forms. NumPy-only inference."""
from dataclasses import dataclass

import numpy as np

from .cells import split
from .net import Reader

__version__ = "0.1.0"
_reader = None


@dataclass
class Digit:
    box: tuple          # (x0, y0, x1, y1) in the image
    digit: str          # "0".."9", or "" for an empty box
    confidence: float   # probability of that digit; 0 for an empty box


def reader():
    global _reader
    if _reader is None:
        _reader = Reader.load()
    return _reader


def read_cells(cells):
    """(N, 28, 28) MNIST-style cells -> list of (digit, confidence)."""
    p = reader().proba(np.asarray(cells))
    return [(str(int(i)), float(row[i])) for row, i in zip(p, p.argmax(1))]


def read(gray, min_boxes=2):
    """Find the box row in a grayscale image and read every box."""
    boxes = split(gray, min_boxes)
    filled = [b for b in boxes if b.ink]
    got = iter(read_cells([b.cell for b in filled])) if filled else iter(())
    out = []
    for b in boxes:
        d, c = next(got) if b.ink else ("", 0.0)
        out.append(Digit((b.x0, b.y0, b.x1, b.y1), d, c))
    return out
