"""Find a row of printed boxes ("comb field") in an image and cut every box into an MNIST-style 28x28 cell.

Box lines are long vertical strokes, so the column profile of vertical ink has a peak at every line. The longest
chain of almost evenly spaced peaks is the box row; handwriting and other text add stray peaks that do not fit
the spacing. Inside each box, leftover border rows are dropped and only ink that reaches into the box is kept:
handwriting often spills over a box edge, while strokes from neighbouring rows only touch it.
"""
from dataclasses import dataclass

import cv2
import numpy as np

CELL = 28


@dataclass
class Box:
    x0: int
    y0: int
    x1: int
    y1: int
    cell: np.ndarray  # 28x28 uint8, white ink on black
    ink: int          # ink pixels inside the box; 0 = empty box


def peaks(profile, min_gap, thresh):
    """Centres of runs where `profile` exceeds `thresh`, merged when closer than `min_gap`."""
    on = np.append(profile > thresh, False)
    centres, start = [], None
    for x, v in enumerate(on):
        if v and start is None:
            start = x
        elif not v and start is not None:
            c = (start + x - 1) // 2
            if centres and c - centres[-1] < min_gap:
                centres[-1] = (centres[-1] + c) // 2
            else:
                centres.append(c)
            start = None
    return centres


def best_grid(xs, min_lines=3, tol=0.2):
    """Longest chain of near-evenly spaced positions: for each starting pair, walk right and accept the next
    line whose distance matches the pitch within `tol`."""
    best = None
    for i in range(len(xs)):
        for j in range(i + 1, min(i + 4, len(xs))):
            pitch = xs[j] - xs[i]
            if pitch < 8:
                continue
            chain, k = [xs[i], xs[j]], j + 1
            while k < len(xs):
                gap = xs[k] - chain[-1]
                if abs(gap - pitch) <= tol * pitch:
                    chain.append(xs[k])
                    pitch = (chain[-1] - chain[0]) / (len(chain) - 1)
                elif gap > (1 + tol) * pitch:
                    break
                k += 1
            if len(chain) >= min_lines and (best is None or len(chain) > len(best)):
                best = chain
    return best


def to_mnist(ink):
    """Crop the ink, fit it into 20x20 and centre it by mass in 28x28, like MNIST."""
    out = np.zeros((CELL, CELL), np.uint8)
    ys, xs = np.nonzero(ink)
    if not len(ys):
        return out
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    ch, cw = crop.shape
    s = 20.0 / max(ch, cw)
    crop = cv2.resize(crop, (max(1, round(cw * s)), max(1, round(ch * s))), interpolation=cv2.INTER_AREA)
    ch, cw = crop.shape
    y0, x0 = (CELL - ch) // 2, (CELL - cw) // 2
    out[y0:y0 + ch, x0:x0 + cw] = crop
    m = cv2.moments(out)
    if m["m00"]:
        dx, dy = CELL / 2 - m["m10"] / m["m00"], CELL / 2 - m["m01"] / m["m00"]
        out = cv2.warpAffine(out, np.float32([[1, 0, dx], [0, 1, dy]]), (CELL, CELL))
    return out


def keep_inside(ink, inner):
    """Ink components that reach into the box interior `inner` = (x0, y0, x1, y1); returns (ink, count)."""
    ix0, iy0, ix1, iy1 = inner
    ink = ink.copy()
    ink[(ink > 0).mean(axis=1) > 0.8] = 0  # leftover horizontal box border; a digit stroke spans far less
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    keep = np.zeros_like(ink)
    min_area = max(8, (ix1 - ix0) * (iy1 - iy0) // 300)
    for k in range(1, n):
        area = stats[k, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        if (lab[iy0:iy1, ix0:ix1] == k).sum() < max(4, 0.25 * area):
            continue
        keep[lab == k] = 255
    count = int((keep[iy0:iy1, ix0:ix1] > 0).sum())
    return (keep, count) if count >= min_area else (np.zeros_like(ink), 0)


def binarize(gray):
    """Dark ink on light paper -> 255 where ink."""
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]


def split(gray, min_boxes=2):
    """Boxes of the longest evenly spaced box row in a grayscale image (dark lines on light paper).

    Works best on a crop around the field. Returns [] if no row of at least `min_boxes` boxes is found."""
    gray = np.asarray(gray)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    bw = binarize(gray)
    h, w = bw.shape
    # vertical lines: keep only vertical runs at least 40 % of the image height (or of the row if the crop is tall)
    run = max(10, int(0.4 * min(h, 4 * w // max(min_boxes, 1))))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, run)))
    rows = np.nonzero(vert.any(axis=1))[0]
    if not len(rows):
        return []
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    xs = peaks(vert[y0:y1].sum(axis=0) / 255, min_gap=6, thresh=0.5 * (y1 - y0))
    grid = best_grid(xs, min_lines=min_boxes + 1)
    if not grid:
        return []
    pitch = (grid[-1] - grid[0]) / (len(grid) - 1)
    m = max(2, int(0.08 * pitch))  # margin that skips the line itself
    spill = int(0.25 * (y1 - y0))   # handwriting may poke out above and below
    boxes = []
    for a, b in zip(grid, grid[1:]):
        px0, px1 = a + m, b - m + 1
        py0, py1 = max(0, y0 - spill), min(h, y1 + spill)
        patch = bw[py0:py1, px0:px1]
        inner = (0, y0 + m - py0, px1 - px0, y1 - m - py0)
        ink, count = keep_inside(patch, inner)
        boxes.append(Box(a, y0, b, y1, to_mnist(ink) if count else np.zeros((CELL, CELL), np.uint8), count))
    return boxes
